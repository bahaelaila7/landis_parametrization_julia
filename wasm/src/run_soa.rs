//! The SoA engines' run (Biomass Succession, PnET): src/scenario.jl `run_scenario` for the plugins biomass and pnet. The run is shared; a plugin is
//! what implements [`SoaPlugin`] (biomass.rs, pnet.rs). Starts from map stands (src/scenario_generative.jl `gen_units`) or inventory plots
//! (`load_scenario_units` on the loaded plot tables, data.rs `plots/<part>`); management, both harvest generators, replicates, metrics.
//!
//! # The plugin interface
//! The run owns the plots, the plan, the management, the metrics and the harvest generators; a plugin owns its sites (Julia's `SiteSoA` of one
//! plugin: per site scalars and per cohort arrays) and their yearly step. Conventions, as in the Julia:
//! - sites `i` are 0-based, in the order of [`SiteInit`]s given to `new` (Julia's `plot_id` order); one site per scenario plot;
//! - cohorts `k` are 0-based (Julia `1:site.live`), their order is the plugin's and must be Julia's: removal is Julia's swap-remove
//!   (`_remove_cohort!`: the last cohort moves into slot k), adding appends;
//! - `esp` is the cohort's eco-local species index, 1-based as Julia's `c_species` (`ps.params.ECO_SPECIES_IDS[eco][esp]` = global species);
//! - numbers cross the trait as f64; a plugin that keeps Float32 (Julia `FloatType`) rounds on the way in (`as f32`) exactly where Julia converts.
pub use crate::data::State;
use crate::bau::{self, BauRun, BauState};
use crate::climate::l3_of_l4;
use crate::data::Prior;
use crate::params::{ParamSet, SoaSet};
use crate::plan::{geto, getf, gets, plan_events, sel_species};
use crate::rng::Rng;
use crate::rx::{self, RxRun, RxState};
use crate::types::*;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// One site at the start (Julia `make_sites`' rows of one plot id, plus the plot's meta that plugins read).
#[derive(Clone, Debug)]
pub struct SiteInit {
    /// eco cell, 1-based (Julia `eco_id`)
    pub eco: usize,
    /// the scenario plot's id (Julia `plot_id` = `mapcode`), 1-based
    pub plot_id: usize,
    /// the request's cn (map stand "stand:<id>", or the FIA PLOT.CN)
    pub cn: String,
    /// natural key STATE_UNIT_COUNTY_PLOT of an inventory plot ("" for a map stand)
    pub key: String,
    pub l4: String, pub l3: String,
    /// published coordinates (NaN where unknown)
    pub lat: f64, pub lon: f64,
    /// the year of the start (Julia `Dates.year(measdate)`); elapsed year t of `step` is calendar year `year0 + t`
    pub year0: i64,
    /// FIA site class 1..7 (0 unknown)
    pub siteclcd: i64,
    /// soil [porosity, field capacity, wilting point, rooting depth mm] where known: Julia `_pnet_site_attrs`' choice, the soil at the location (the
    /// request's `soil` of a located plot, lon finite) if valid, else the plot table's (by key; a donor plot's own), else None
    pub soil: Option<[f64; 4]>,
    /// `soil` is the location's (Julia: `lsoil` had the plot)
    pub soil_loc: bool,
    /// initial cohorts (esp, age, agb g/m²) in the order `add_cohort!` takes them in `_make_sites` (sorted by age descending, then esp, then agb,
    /// as the run gives them), values already as Julia's `FloatType` columns hold them (f32 widened)
    pub cohorts: Vec<(usize, f64, f64)>,
}

/// What a plugin may read to build its run (Julia: `PluginConfig(pc)`, `generate_eco_params(pc, p)`, `make_ctx`, the site attributes).
pub struct RunCtx<'a> {
    pub st: &'a State,
    pub ps: &'a ParamSet,
    /// the request's `climate` (None: the default, src/scenario.jl DEFAULT_CLIMATE)
    pub climate: Option<&'a Value>,
    /// cycles × period years
    pub horizon: i64,
    pub seed: i64,
    pub establishment: bool,
}

/// A succession plugin's sites and step. Every site's random draws come from its own generator `Rng::keyed(&[seed, plot_id, "site"])`
/// (Julia: the sites reseeded by that key right after `make_sites` in `run_scenario`); `Rng::f32` is `rand(rng, FloatType)`, `Rng::range` is `rand(rng, a:b)`. (Julia: the plugin's `process_plugin!` over a `SiteSoA`, plus `add_cohort!` / `set_cohort_bio!`).
pub trait SoaPlugin: Sized {
    /// Julia `make_sites(...; spinup=false)` with the plugin's own init (BS: `BSTables`; PnET: `_pnet_context` + `_pnet_site_attrs`).
    /// Warnings word for word as the Julia pushes them.
    fn new(cx: &RunCtx, sites: &[SiteInit], warnings: &mut Vec<String>) -> Result<Self, String>;
    /// Julia `step!(SP, soa, t, ctx)`: every site one year, in site order; `t` = elapsed years 1..=horizon.
    fn step(&mut self, t: i64) -> Result<(), String>;
    fn n_sites(&self) -> usize;
    /// eco cell of site i (1-based)
    fn eco(&self, i: usize) -> usize;
    /// Julia `site.live`
    fn live(&self, i: usize) -> usize;
    /// cohort k of site i: (esp 1-based, age, biomass g/m²) (Julia `c_species`, `c_age`, `c_bio`)
    fn cohort(&self, i: usize, k: usize) -> (usize, f64, f64);
    /// Julia `_remove_cohort!` (swap-remove; `site.old = min(site.old, site.live)` where the plugin has it)
    fn remove(&mut self, i: usize, k: usize);
    /// Julia `set_cohort_bio!(pc, site, k, FloatType(bio))`
    fn set_bio(&mut self, i: usize, k: usize, bio: f64);
    /// Julia `add_cohort!(pc, site, UIntType(esp), FloatType(age), FloatType(bio))`
    fn add(&mut self, i: usize, esp: usize, age: f64, bio: f64);
    /// after a removal (Julia `_apply_removal!`'s last loop): the site's totals again (BS: `site.B = sum(c_bio)`)
    fn refresh(&mut self, i: usize);
}


// ---------------------------------------------------------------- units (Julia `load_scenario_units`, `gen_units`)
const GEN_YEAR: i64 = 2025;
const HB_ACRE2HA: f64 = 2.47105;
const HB_LB: f64 = 453.592 / 4046.86;
const HB_MIN_TPA_HA: f64 = 6.01805 * HB_ACRE2HA;
const HB_DQ_MIN: f64 = 0.25;
const HB_DQ_MAX: f64 = 170.0;

/// One scenario plot record (Julia: a row of `load_scenario_units`)
struct Unit {
    cn: String, key: String, status: String, year: i64, l3: String, l4: String, siteclcd: i64, lat: f64, lon: f64,
    cohorts: Vec<(String, f64, f64)>, gen: bool, rec: Option<UnitRecord>, soil_plot: Option<[f64; 4]>,
}

/// Julia `gen_units`
fn gen_units(st: &State, plots: &[Plot], warnings: &mut Vec<String>) -> Vec<Unit> {
    let mut out = Vec::with_capacity(plots.len()); let mut nsc = 0;
    for (i, x) in plots.iter().enumerate() {
        let l3 = if x.l4.is_empty() { String::new() } else { l3_of_l4(&x.l4) };
        let key = format!("0_0_0_{}", i + 1);
        if l3.is_empty() {
            out.push(Unit { cn: x.cn.clone(), key, status: "no_data".into(), year: GEN_YEAR, l3, l4: String::new(), siteclcd: 0, lat: f64::NAN, lon: f64::NAN,
                cohorts: vec![], gen: true, rec: None, soil_plot: None });
            continue;
        }
        let sc = x.site_class.unwrap_or(0); if sc > 0 { nsc += 1; }
        // agb g/m2 = trees/ha x lb/tree x g/lb / (m2/ha); rows of one (symbol, age) summed, in their first order
        let mut co: Vec<(String, f64, f64)> = Vec::new();
        for r in x.cohorts.iter().flatten().filter(|r| r.tph > 0.0 && r.qmd_cm > 0.0) {
            let agb = r.tph * st.mass_lb(&r.sym, r.qmd_cm) * 453.592 / 10000.0; let age = r.age.max(1.0).round_ties_even();
            match co.iter_mut().find(|c| c.0 == r.sym && c.1 == age) { Some(c) => c.2 += agb, None => co.push((r.sym.clone(), age, agb)) }
        }
        out.push(Unit { cn: x.cn.clone(), key, status: "ok".into(), year: GEN_YEAR, l3, l4: x.l4.clone(), siteclcd: sc, lat: x.lat, lon: x.lon, cohorts: co, gen: true,
            rec: None, soil_plot: None });
    }
    let nnl = out.iter().filter(|r| r.status == "no_data").count();
    if nnl > 0 { warnings.push(format!("{nnl} generative stand(s) have no L4 ecoregion location; they were not simulated")); }
    warnings.push(format!("initial vegetation: generative stand cohorts (TreeMap-independent), state of {GEN_YEAR}; site class from the location for {nsc} of {} stands", out.len()));
    out
}

/// Julia `load_scenario_plots` of one CN, from the loaded plot tables (a CN not in them: not in PLOT)
fn plot_unit(st: &State, cn: &str) -> Unit {
    match st.plots.get(cn) {
        Some(r) => Unit { cn: cn.to_string(), key: r.key.clone(), status: r.status.clone(), year: r.year, l3: r.l3.clone(), l4: r.l4.clone(), siteclcd: r.siteclcd, lat: r.lat,
            lon: f64::NAN, cohorts: r.cohorts.iter().map(|c| (c.0.clone(), c.1 as f64, c.2)).collect(), gen: false, rec: r.record.clone(), soil_plot: r.soil },
        None => Unit { cn: cn.to_string(), key: String::new(), status: "no_data".into(), year: 2000, l3: String::new(), l4: String::new(), siteclcd: 0, lat: f64::NAN,
            lon: f64::NAN, cohorts: vec![], gen: false, rec: None, soil_plot: None },
    }
}

/// Julia `load_scenario_units`
fn units_of(st: &State, plots: &[Plot], warnings: &mut Vec<String>) -> Result<Vec<Unit>, String> {
    if plots.iter().any(|x| x.cohorts.is_some()) {
        if !plots.iter().all(|x| x.cohorts.is_some()) { return Err("a scenario request cannot mix generative stands (with cohorts) and FIA / TreeMap plots".into()); }
        return Ok(gen_units(st, plots, warnings));
    }
    let mut cns: Vec<&str> = Vec::new(); for x in plots { if !cns.contains(&x.cn.as_str()) { cns.push(&x.cn); } }
    // PLOT rows ORDER BY CN, then the CNs not in PLOT in the request's order
    let mut found: Vec<&str> = cns.iter().copied().filter(|c| st.plots.contains_key(*c)).collect(); found.sort();
    let info: Vec<Unit> = found.iter().chain(cns.iter().filter(|c| !st.plots.contains_key(**c))).map(|c| plot_unit(st, c)).collect();
    let mut loc: HashMap<&str, &Plot> = HashMap::new();
    for x in plots { if !x.l4.is_empty() && !l3_of_l4(&x.l4).is_empty() { loc.insert(&x.cn, x); } }
    let mut acres: HashMap<&str, f64> = HashMap::new(); for x in plots { acres.insert(&x.cn, x.acres); }
    let (mut out, mut ndon, mut adon, mut nloc) = (Vec::with_capacity(info.len()), 0, 0.0, 0);
    for mut r in info {
        if r.status == "no_data" {
            if let Some(d) = st.donors.get(&r.cn) {
                let du = plot_unit(st, d);
                if du.status == "ok" { r = Unit { cn: r.cn, ..du }; ndon += 1; adon += acres.get(r.cn.as_str()).copied().unwrap_or(0.0); }
            }
        }
        if r.status == "ok" {
            if let Some(x) = loc.get(r.cn.as_str()) {
                let sc = x.site_class.unwrap_or(0);
                r.l3 = l3_of_l4(&x.l4); r.l4 = x.l4.clone(); r.lat = x.lat; if sc > 0 { r.siteclcd = sc; } r.lon = x.lon; nloc += 1;
            }
        }
        out.push(r);
    }
    let tot: f64 = acres.values().sum();
    if ndon > 0 { warnings.push(format!("{ndon} plots ({} % of the area) have no curated FIA cohorts (mostly pre-2008 visits); their vegetation comes from a TreeMap donor plot of the same forest type", jl_float(jl_round(100.0 * adon / tot.max(1e-9), 1)))); }
    let nok = out.iter().filter(|r| r.status == "ok").count();
    if nok > 0 && nloc < nok { warnings.push(format!("{} of {nok} plots have no AOI location; their ecoregion, site class and soils come from the FIA plot's own location", nok - nloc)); }
    Ok(out)
}

/// the (cn, L4) of the units with data and an L4 (Julia `climate_preview`'s use of `load_scenario_units`)
pub fn unit_l4s(st: &State, plots: &[Plot]) -> Result<Vec<(String, String)>, String> {
    let mut w = Vec::new();
    Ok(units_of(st, plots, &mut w)?.into_iter().filter(|r| r.status == "ok" && !r.l4.is_empty()).map(|r| (r.cn, r.l4)).collect())
}

/// Julia `scenario_eco`: (eco 1-based or 0, message)
fn scenario_eco(ps: &ParamSet, set: &SoaSet, l3: &str, siteclcd: i64) -> (usize, String) {
    let em = &set.eco_mapping; let txt = |k: &str, d: &str| em.get(k).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string())).unwrap_or_else(|| d.to_string());
    let in_l3s = em.get("cell_l3s").and_then(|v| v.as_array()).is_some_and(|a| a.iter().any(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string()) == l3));
    let cell = if in_l3s {
        if siteclcd == 0 { txt("missing_cell", "NA") } else {
            let has = |v: &Value| v.as_array().is_some_and(|a| a.iter().any(|x| x.as_f64() == Some(siteclcd as f64)));
            match em.get("site_class_cells").and_then(|v| v.as_object()) {
                Some(m) => m.iter().find(|(_, v)| has(v)).map(|(k, _)| k.clone()).unwrap_or_else(|| txt("missing_cell", "NA")),
                None => (match siteclcd { 1..=3 => "A", 4 => "B", 5 => "C", 6 | 7 => "D", _ => "" }).to_string(),
            }
        }
    } else { txt("other_cell", "X") };
    let cell = if cell.is_empty() { txt("missing_cell", "NA") } else { cell };
    if let Some(&e) = set.eco_index.get(&format!("{l3}|lu={cell}")) { return (e, String::new()); }
    if let Some(&e) = set.eco_index.get(&format!("{l3}|lu=NA")) { return (e, format!("eco cell {l3}|lu={cell} not in the parameter set; used {l3}|lu=NA")); }
    for (k, name) in ps.ecos.iter().enumerate() { if name.starts_with(&format!("{l3}|")) { return (k + 1, format!("eco cell {l3}|lu={cell} not in the parameter set; used {name}")); } }
    (0, format!("EPA L3 {l3} is outside the parameter set's region"))
}

/// Julia `scenario_species`: the eco-local species (1-based) of a FIA symbol, 0 if none
fn scenario_species(ps: &ParamSet, set: &SoaSet, eco: usize, sym: &str) -> usize {
    let u = sym.to_uppercase(); let loc = &set.local[eco - 1];
    if let Some(t) = set.species_map.get(&u) { if let Some(&g) = ps.sp_index.get(t) { if let Some(&j) = loc.get(&(g + 1)) { return j; } } }
    let alts: [&str; 8] = if u.starts_with("_S") { ["_S_LST", "_S_HST", "_S_NA", "_S", "_H_HST", "_H_LST", "_H_NA", "_H"] } else { ["_H_HST", "_H_LST", "_H_NA", "_H", "_S_LST", "_S_HST", "_S_NA", "_S"] };
    for a in alts { if let Some(&g) = ps.sp_index.get(a) { if let Some(&j) = loc.get(&(g + 1)) { return j; } } }
    0
}

// ---------------------------------------------------------------- the cohorts' trees (Julia HBADPlugin `translate`, `agb_of`)
#[inline] fn mean_tree_lb(p: &Prior, dq: f64) -> f64 { (p.mq_a + p.mq_b * (dq / 2.54).ln()).exp() }
/// Julia `HBADPlugin.translate(p, age, agb)` -> (trees/ha, QMD cm, height m)
fn translate(p: &Prior, age: f64, agb: f64) -> (f64, f64, f64) {
    let x1 = agb.max(1e-6).ln() - 6.0; let x2 = age.max(1.0).ln() - 3.3; let t = &p.t;
    let mut tph = (t[0] + t[1] * x1 + t[2] * x2 + t[3] * x1 * x1 + t[4] * x1 * x2 + t[5] * x2 * x2).exp().max(HB_MIN_TPA_HA);
    let mlb = agb / (tph / HB_ACRE2HA * HB_LB);
    let mut dq = ((mlb.ln() - p.mq_a) / p.mq_b).exp() * 2.54;
    if !(dq >= HB_DQ_MIN && dq <= HB_DQ_MAX) {
        dq = (if dq.is_finite() { dq } else { HB_DQ_MIN }).clamp(HB_DQ_MIN, HB_DQ_MAX);
        tph = agb * HB_ACRE2HA / (mean_tree_lb(p, dq) * HB_LB);
    }
    (tph, dq, 1.3 + p.hc_a * (1.0 - (-p.hc_b * dq).exp()).powf(p.hc_c))
}

/// Julia `_cohort_struct` (BS / PnET: the translation of the cohort's AGB and age)
#[inline]
fn cohort_struct<P: SoaPlugin>(set: &SoaSet, pl: &P, i: usize, k: usize) -> (f64, f64, f64) {
    let (esp, age, bio) = pl.cohort(i, k);
    if !(bio > 0.0) { return (0.0, 0.0, 0.0); }
    translate(&set.prior[set.gsp(pl.eco(i), esp) - 1], age.max(1.0), bio)
}

struct Summary { ba: f64, tpa: f64, qmd: f64, tcuft: f64, bdft: f64, agb: f64, c_ag: f64, dist: Dist }

/// Julia `_site_summary`
fn site_summary<P: SoaPlugin>(ps: &ParamSet, set: &SoaSet, pl: &P, i: usize) -> Result<Summary, String> {
    let (mut ba, mut tph, mut vol, mut bd, mut agb) = (0.0, 0.0, 0.0, 0.0, 0.0); let mut dist = Dist::new();
    for k in 0..pl.live(i) {
        let (t, dq, h) = cohort_struct(set, pl, i, k); agb += pl.cohort(i, k).2;
        if !(t > 0.0) { continue; }
        let g = set.gsp(pl.eco(i), pl.cohort(i, k).0);
        let bak = std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * t;
        let (v, bf) = crate::volume::cohort_volume(&ps.voleq[g - 1], t, dq, h)?;
        ba += bak; tph += t; vol += v; bd += bf;
        let key = (ps.spcd(&ps.species[g - 1]) as i16 as i64, (2 * (dq / 2.54 / 2.0).floor() as i64).min(40));
        let e = dist.entry(key).or_insert((0.0, 0.0)); *e = (e.0 + t * HA_PER_AC, e.1 + bak * M2HA_TO_FT2AC);
    }
    let tpa = tph * HA_PER_AC; let baf = ba * M2HA_TO_FT2AC;
    Ok(Summary { ba: baf, tpa, qmd: if tpa > 0.0 { (baf / (0.005454154 * tpa)).sqrt() } else { 0.0 }, tcuft: vol, bdft: bd, agb, c_ag: agb * CARBON * 0.01, dist })
}

// ---------------------------------------------------------------- the engine the harvest generators see
struct Eng<'a, P: SoaPlugin> { st: &'a State, ps: &'a ParamSet, set: &'a SoaSet, pl: P, rem: Vec<[f64; 3]> }

/// Julia `_bau_soft`
fn bau_soft(st: &State, sym: &str) -> bool {
    if sym.starts_with("_GRP_") { return sym.split('_').nth(2).and_then(|x| x.parse::<i64>().ok()).unwrap_or(99) <= 24; }
    st.is_softwood(sym)
}

impl<'a, P: SoaPlugin> Eng<'a, P> {
    fn sym(&self, i: usize, k: usize) -> &str { &self.ps.species[self.set.gsp(self.pl.eco(i), self.pl.cohort(i, k).0) - 1] }

    /// Julia `_apply_removal!` (one site a unit) -> removed (AGB g/m2, ft3/ac, board feet/ac)
    fn removal(&mut self, i: usize, act: &Obj, sym_ok: &dyn Fn(&str) -> bool) -> Result<[f64; 3], String> {
        let n = self.pl.live(i); if n == 0 { return Ok([0.0; 3]); }
        let stc: Vec<(f64, f64, f64)> = (0..n).map(|k| cohort_struct(self.set, &self.pl, i, k)).collect();
        let sl = geto(act, "selection");
        let alo = getf(&sl, "age_lo", 0.0)?; let ahi = getf(&sl, "age_hi", 9999.0)?;
        let dlo = match sl.get("dbh_lo") { Some(_) => getf(&sl, "dbh_lo", 0.0)?, None => getf(act, "dbh_lo", 0.0)? };
        let dhi = match sl.get("dbh_hi") { Some(_) => getf(&sl, "dbh_hi", 999.0)?, None => getf(act, "dbh_hi", 999.0)? };
        let sel: Vec<usize> = (0..n).filter(|&k| { let a = self.pl.cohort(i, k).1; let d = stc[k].1 / 2.54; sym_ok(self.sym(i, k)) && alo <= a && a <= ahi && dlo <= d && d <= dhi }).collect();
        if sel.is_empty() { return Ok([0.0; 3]); }
        let rm = geto(act, "removal");
        let typ = gets(&rm, "type", "percent_biomass")?; let val = getf(&rm, "value", 0.0)?; let dir = gets(&rm, "direction", "below")?;
        let metric = |k: usize| -> f64 { let (t, dq, _) = stc[k]; match typ.as_str() {
            "residual_ba" => std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * t * M2HA_TO_FT2AC,
            "residual_tpa" => t * HA_PER_AC, _ => t * HA_PER_AC * (dq / 25.4).powf(1.605) } };
        let mut f = vec![0.0; n];
        if typ == "clearcut" { for &k in &sel { f[k] = 1.0; } }
        else if typ == "percent_biomass" { for &k in &sel { f[k] = (val / 100.0).clamp(0.0, 1.0); } }
        else {
            let mut excess = (0..n).fold(0.0, |s, k| s + metric(k)) - val;
            if excess > 0.0 {
                if dir == "proportional" {
                    let s = sel.iter().fold(0.0, |s, &k| s + metric(k)); let x = if s > 0.0 { (excess / s).clamp(0.0, 1.0) } else { 0.0 };
                    for &k in &sel { f[k] = x; }
                } else if dir == "table" {
                    let (edges, take) = rx::removal_table(&rm)?.ok_or("a removal by a table (direction \"table\") gives no table (edges, take)")?;
                    let mt: Vec<f64> = sel.iter().map(|&k| metric(k)).collect(); let names: Vec<String> = sel.iter().map(|&k| self.sym(i, k).to_string()).collect();
                    let soft: Vec<bool> = names.iter().map(|x| bau_soft(self.st, x)).collect(); let dbh: Vec<f64> = sel.iter().map(|&k| stc[k].1 / 2.54).collect();
                    let wt = rx::rx_table_weights(&names, &soft, &dbh, &mt, &edges, &take)?;
                    let ff = rx::rx_fill(&mt, &wt, excess)?;
                    for (a, &k) in sel.iter().enumerate() { f[k] = ff[a]; }
                } else {
                    let mut order = sel.clone();
                    if dir == "above" { order.sort_by(|&p, &q| bau::jl_isless_cmp(stc[q].1, stc[p].1)); } else { order.sort_by(|&p, &q| bau::jl_isless_cmp(stc[p].1, stc[q].1)); }
                    for k in order {
                        if excess <= 1e-9 { break; }
                        let c = metric(k); if !(c > 0.0) { continue; }
                        f[k] = (excess / c).min(1.0); excess -= f[k] * c;
                    }
                }
            }
        }
        let (mut rb, mut rv, mut rs) = (0.0, 0.0, 0.0);
        for k in (0..n).rev() {
            if !(f[k] > 0.0) { continue; }
            let b = self.pl.cohort(i, k).2; let (t, dq, h) = stc[k];
            let g = self.set.gsp(self.pl.eco(i), self.pl.cohort(i, k).0);
            let (v, bf) = crate::volume::cohort_volume(&self.ps.voleq[g - 1], t, dq, h)?;
            rb += b * f[k]; rv += v * f[k]; rs += bf * f[k];
            if f[k] >= 0.999 || b * (1.0 - f[k]) < 1.0 { self.pl.remove(i, k); } else { self.pl.set_bio(i, k, (b * (1.0 - f[k])) as f32 as f64); }
        }
        self.pl.refresh(i);
        Ok([rb, rv, rs])
    }

    /// Julia `_plant!` -> false if the species cannot be represented in the site's eco cell
    fn plant_one(&mut self, i: usize, sym: &str, tpa: f64, surv: f64) -> bool {
        let esp = scenario_species(self.ps, self.set, self.pl.eco(i), sym); if esp == 0 { return false; }
        let tph = tpa / HA_PER_AC * surv.clamp(0.0, 100.0) / 100.0;
        if !(tph > 0.0) { return true; }
        let pr = &self.set.prior[self.set.gsp(self.pl.eco(i), esp) - 1];
        let agb = (tph / HB_ACRE2HA * mean_tree_lb(pr, 1.0) * HB_LB) as f32 as f64;
        self.pl.add(i, esp, 1.0, agb);
        let k = self.pl.live(i) - 1; self.pl.set_bio(i, k, agb);
        true
    }

    /// Julia `_plant_all!`
    fn plant_all(&mut self, sites: &[usize], act: &Obj, warnings: &mut Vec<String>) -> Result<(), String> {
        let spec = match act.get("species") { None | Some(Value::Null) => String::new(), Some(Value::String(s)) => s.clone(), Some(v) => return Err(format!("MethodError: no method matching String({v})")) };
        let syms: Vec<String> = spec.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().to_uppercase()).collect();
        if syms.is_empty() { return Ok(()); }
        let tpa = match act.get("tpa") { None | Some(Value::Null) => 0.0, Some(v) => crate::plan::as_f64(v, "tpa")? };
        let surv = match act.get("survival") { None | Some(Value::Null) => 100.0, Some(v) => crate::plan::as_f64(v, "survival")? };
        for &i in sites {
            for sym in &syms {
                if !self.plant_one(i, sym, tpa, surv) { warnings.push(format!("planting: species {sym} cannot be represented in eco cell {} (skipped)", self.ps.ecos[self.pl.eco(i) - 1])); }
            }
        }
        Ok(())
    }

    /// the cohorts of a site with their trees: (tph, dq, h, age, symbol)
    fn trees(&self, i: usize) -> Vec<(f64, f64, f64, f64, &str)> {
        (0..self.pl.live(i)).filter_map(|k| { let (t, dq, h) = cohort_struct(self.set, &self.pl, i, k); if t > 0.0 { Some((t, dq, h, self.pl.cohort(i, k).1, self.sym(i, k))) } else { None } }).collect()
    }
}

impl<'a, P: SoaPlugin> Stands for Eng<'a, P> {
    /// Julia `_rx_state`
    fn rx_state(&self, u: usize) -> RxState {
        let (mut ba, mut aw, mut tt, mut w, mut wh, mut ws, mut big) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (t, dq, h, age, sym) in self.trees(u) {
            let b = std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * t; ba += b; aw += b * age;
            if dq >= 12.7 { let x = t * (dq * dq); tt += t; w += x; wh += x * h; big += b; if bau_soft(self.st, sym) { ws += x; } }
        }
        RxState { ba: ba * M2HA_TO_FT2AC, qmd: if tt > 0.0 { (w / tt).sqrt() / 2.54 } else { 0.0 }, height: if w > 0.0 { wh / w * 3.280839895 } else { 0.0 },
            softwood_share: if w > 0.0 { ws / w } else { 0.0 }, big_ba: big * M2HA_TO_FT2AC, mean_age: if ba > 0.0 { aw / ba } else { f64::NAN } }
    }
    /// Julia `_bau_state`
    fn bau_state(&self, u: usize) -> BauState {
        let (mut ba, mut aw) = (0.0, 0.0); let (mut tt, mut d, mut hh, mut s, mut g, mut a) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        for (t, dq, h, age, sym) in self.trees(u) {
            let b = std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * t; ba += b; aw += b * age;
            let soft = bau_soft(self.st, sym);
            if dq >= 12.7 { tt.push(t); d.push(dq); hh.push(h); s.push(soft); g.push(bau::bau_group_sym(self.ps.spcd(sym), soft, sym)); }
            if dq >= 2.54 { a.push((t, dq, h, soft)); }
        }
        let mean_age = if ba > 0.0 { aw / ba } else { f64::NAN }; let baf = ba * M2HA_TO_FT2AC;
        let (all_dia, all_height, all_soft) = bau::bau_all_trees(&a);
        if tt.is_empty() {
            let l = bau::bau_leading(&g, &tt, &hh, 0.0);
            return BauState { ba: baf, tree_dia: f64::NAN, tree_height: f64::NAN, softwood_share: f64::NAN, big_ba: 0.0, mean_age, all_dia, all_height, all_soft,
                leading: l.leading, leading_share: l.leading_share, leading_ba: l.leading_ba, leading_height: l.leading_height };
        }
        let w: Vec<f64> = tt.iter().zip(&d).map(|(t, d)| t * (d * d)).collect();
        let mut order: Vec<usize> = (0..hh.len()).collect(); order.sort_by(|&p, &q| bau::jl_isless_cmp(hh[p], hh[q]));
        let st: f64 = tt.iter().sum(); let mut cum = 0.0; let mut pick = order[order.len() - 1];
        for &k in &order { cum += tt[k]; if cum / st >= 0.8 - 1e-12 { pick = k; break; } }
        let sw: f64 = w.iter().sum();
        let big = d.iter().zip(&tt).map(|(d, t)| std::f64::consts::PI / 4.0 * ((d / 100.0) * (d / 100.0)) * t).sum::<f64>() * M2HA_TO_FT2AC;
        let hft: Vec<f64> = hh.iter().map(|h| h * 3.280839895).collect();
        let l = bau::bau_leading(&g, &w, &hft, baf);
        BauState { ba: baf, tree_dia: (sw / st).sqrt() / 2.54, tree_height: hh[pick] * 3.280839895, softwood_share: w.iter().zip(&s).filter(|(_, s)| **s).map(|(w, _)| *w).sum::<f64>() / sw,
            big_ba: big, mean_age, all_dia, all_height, all_soft, leading: l.leading, leading_share: l.leading_share, leading_ba: l.leading_ba, leading_height: l.leading_height }
    }
    fn cut(&mut self, u: usize, action: &Obj) -> Result<(), String> {
        let r3 = self.removal(u, action, &|_| true)?; for i in 0..3 { self.rem[u][i] += r3[i]; } Ok(())
    }
    fn plant(&mut self, u: usize, action: &Obj, warnings: &mut Vec<String>) -> Result<(), String> { self.plant_all(&[u], action, warnings) }
}

// ---------------------------------------------------------------- the run
/// `simulate` with a biomass or pnet set (Julia `run_scenario`, its replicates branch included)
pub fn run(st: &State, ps: &ParamSet, req: &Value) -> Result<RunOut, String> {
    let plots = crate::run_hbad4p::plots_of(req)?;
    let plan = req.get("plan").ok_or("KeyError: key \"plan\" not found")?;
    let climate = req.get("climate").filter(|v| !v.is_null());
    let seed = match req.get("seed") { None => 1, Some(v) => crate::plan::as_int(v, "seed")? };
    let establishment = match req.get("establishment") { None => true, Some(Value::Bool(b)) => *b, Some(v) => return Err(format!("TypeError: establishment is {v}, not a Bool")) };
    let once = |plan: &Value, seed: i64| -> Result<RunOut, String> {
        match ps.plugin.as_str() {
            "biomass" => run_once::<crate::biomass::Biomass>(st, ps, &plots, plan, climate, seed, establishment),
            "pnet" => run_once::<crate::pnet::Pnet>(st, ps, &plots, plan, climate, seed, establishment),
            p => Err(format!("the plugin '{p}' is not translated yet")),
        }
    };
    if let Some(b) = bau::action_of(plan)? {
        let r = match b.get("replicates") { None => 1, Some(v) => crate::plan::as_int(v, "replicates")? };
        if r > 1 {
            let mut plan1 = plan.clone();
            if let Some(a) = plan1.get_mut("actions").and_then(|a| a.as_array_mut()) {
                for x in a.iter_mut() { if let Some(o) = x.as_object_mut() { if matches!(o.get("kind").and_then(|k| k.as_str()), Some("bau_harvest") | Some("rx_harvest")) { o.insert("replicates".into(), Value::from(1)); } } }
            }
            let mut runs = Vec::new();
            for i in 1..=r { runs.push(once(&plan1, seed + i - 1)?); }
            return Ok(bau::mean_runs(runs));
        }
    }
    once(plan, seed)
}

fn unique(w: Vec<String>) -> Vec<String> { let mut out: Vec<String> = Vec::new(); for x in w { if !out.contains(&x) { out.push(x); } } out }

/// Julia `run_scenario` for the SoA plugins
fn run_once<P: SoaPlugin>(st: &State, ps: &ParamSet, plots: &[Plot], plan: &Value, climate: Option<&Value>, seed: i64, establishment: bool) -> Result<RunOut, String> {
    let set = ps.soa.as_ref().ok_or("not a Biomass Succession or PnET parameter set")?;
    let po = plan.as_object().cloned().unwrap_or_default();
    let cycles = crate::plan::geti(&po, "cycles", 10)?; let period = crate::plan::geti(&po, "period", 10)?; let horizon = cycles * period;
    let mut warnings: Vec<String> = Vec::new();
    let info = units_of(st, plots, &mut warnings)?;
    let mut acres: HashMap<&str, f64> = HashMap::new(); for x in plots { acres.insert(&x.cn, x.acres); }
    let mut results: BTreeMap<String, PlotResult> = BTreeMap::new();
    let none = |status: &str, msg: &str| PlotResult { status: status.into(), message: msg.into(), metrics: vec![], dist: vec![] };
    let (mut ndrop, mut ntot) = (0.0, 0.0);
    let mut sites: Vec<SiteInit> = Vec::new(); let mut metas: Vec<&Unit> = Vec::new();
    for r in &info {
        if r.status != "ok" { results.insert(r.cn.clone(), none(&r.status, "no FIA cohort data for this plot visit")); continue; }
        let (e, msg) = scenario_eco(ps, set, &r.l3, r.siteclcd);
        if e == 0 { results.insert(r.cn.clone(), none("out_of_region", &msg)); continue; }
        if !msg.is_empty() { warnings.push(msg); }
        let mut rows: Vec<(usize, f64, f64)> = Vec::new();
        for (sym, age, agb) in &r.cohorts {
            ntot += agb;
            let j = scenario_species(ps, set, e, sym);
            if j == 0 { ndrop += agb; continue; }
            rows.push((j, *age as f32 as f64, *agb as f32 as f64));
        }
        // a plot with no representable cohort still runs: one placeholder row (species 1, age 1, 1 g/m2)
        if rows.is_empty() { rows.push((1, 1.0, 1.0)); }
        rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)).then(a.2.total_cmp(&b.2)));
        let loc_soil = if r.lon.is_finite() { plots.iter().rev().find(|x| x.cn == r.cn).and_then(|x| x.soil).filter(|v| v.iter().all(|y| y.is_finite() && *y > 0.0)) } else { None };
        sites.push(SiteInit { eco: e, plot_id: sites.len() + 1, cn: r.cn.clone(), key: r.key.clone(), l4: r.l4.clone(), l3: r.l3.clone(), lat: r.lat, lon: r.lon, year0: r.year,
            siteclcd: r.siteclcd, soil: loc_soil.or(r.soil_plot), soil_loc: loc_soil.is_some(), cohorts: rows });
        metas.push(r);
    }
    if ndrop > 0.0 { warnings.push(format!("{} % of initial AGB is in species the parameter set cannot represent in those eco cells (dropped)", jl_float(jl_round(100.0 * ndrop / ntot.max(1e-9), 2)))); }
    let spsym: Vec<(i64, String)> = ps.spcd.iter().map(|(k, v)| (*v as i16 as i64, k.clone())).collect();
    if sites.is_empty() { return Ok(RunOut { plots: results.into_iter().collect(), spsym: vec![], warnings, bau: None }); }   // (Julia: no `unique` here)
    let cx = RunCtx { st, ps, climate, horizon, seed, establishment };
    let pl = P::new(&cx, &sites, &mut warnings)?;
    let nu = sites.len();
    let acr: Vec<f64> = sites.iter().map(|s| acres[s.cn.as_str()]).collect();
    let events = plan_events(&po, cycles)?;
    if events.iter().any(|e| e.1 == "disturb" || e.1 == "land_use_change") {
        warnings.push("the actions 'disturb' (a mortality that is no cutting) and 'land_use_change' (forest land lost) act with HBAD4P only; this engine left them out".into());
    }
    let filt = ["min_host_ba", "host_species", "host_dbh_lo", "host_dbh_hi", "area_pct_of"];
    if po.get("actions").and_then(|a| a.as_array()).is_some_and(|a| a.iter().any(|x| x.get("stands").and_then(|s| s.as_object()).is_some_and(|s| filt.iter().any(|k| s.contains_key(*k))))) {
        warnings.push("the stand filters min_host_ba, host_species, host_dbh_lo / host_dbh_hi and area_pct_of act with HBAD4P only; this engine chose its stands without them".into());
    }
    let y0: Vec<i64> = sites.iter().map(|s| s.year0).collect();
    let mut mets: Vec<Vec<Metrics>> = vec![Vec::new(); nu]; let mut dists: Vec<Vec<(i64, Dist)>> = vec![Vec::new(); nu];
    let umeta: Vec<UnitMeta> = metas.iter().map(|m| UnitMeta { cn: m.cn.clone(), key: m.key.clone(), l3: m.l3.clone(), l4: m.l4.clone(), lon: m.lon, lat: m.lat,
        site_class: m.siteclcd, map_stand: m.gen, rec: if m.gen { None } else { m.rec.clone() } }).collect();
    let mut e = Eng { st, ps, set, pl, rem: vec![[0.0; 3]; nu] };
    let pnet = ps.plugin == "pnet";
    let bact = bau::action_of(plan)?;
    let mut rxr: Option<RxRun> = None; let mut baur: Option<BauRun> = None;
    if let Some(b) = &bact {
        if b.get("kind").and_then(|k| k.as_str()) == Some("rx_harvest") {
            rxr = Some(RxRun::new(st, ps, b, &umeta, plots, &e, &mut warnings, seed, "; the fitted rules cut about 0.89 of the volume FIA's records give as cut in Florida and 0.93 in Georgia")?);
            if pnet { warnings.push("harvest prescriptions with PnET-Succession: this engine has no establishment, so a clearcut stand that is not planted stays empty".into()); }
        } else {
            baur = Some(BauRun::new(st, ps, b, &umeta, plots, &e, &mut warnings, seed, "")?);
            if period > 6 { warnings.push(format!("business-as-usual harvest: a stand is cut once a cycle at most, and the model was fitted on intervals of about five years; cycles of {period} years cut fewer stands than five-year cycles")); }
            if pnet { warnings.push("business-as-usual harvest with PnET-Succession: this engine has no establishment, so a clearcut stand that is not planted stays empty".into()); }
        }
    }
    let all: Vec<usize> = (0..nu).collect();
    for c in 0..=cycles {
        if c > 0 { for t in ((c - 1) * period + 1)..=(c * period) { e.pl.step(t)?; } }
        let sms: Vec<Summary> = (0..nu).map(|u| site_summary(ps, set, &e.pl, u)).collect::<Result<_, _>>()?;
        // manage!
        for (ec, kind, act) in &events {
            if *ec != c { continue; }
            match kind.as_str() {
                "plant" => e.plant_all(&all, act, &mut warnings)?,
                "harvest" => {
                    let us = select_stands(&e, act, &acr, seed, c)?;
                    let spf = sel_species(geto(act, "selection").get("species"))?;
                    let ok = |sp: &str| spf.as_ref().is_none_or(|s| s.contains(&sp.to_uppercase()) || s.iter().any(|x| set.species_map.get(x).is_some_and(|t| t == sp)));
                    for &u in &us { let r3 = e.removal(u, act, &ok)?; for i in 0..3 { e.rem[u][i] += r3[i]; } }
                    if let Some(pa) = act.get("plant_after").filter(|v| !v.is_null()) { let pa = pa.as_object().cloned().unwrap_or_default(); e.plant_all(&us, &pa, &mut warnings)?; }
                }
                "bau_harvest" => { if c < cycles { if let Some(r) = baur.as_mut() { r.cycle(&mut e, act, c, period, seed, &acr, &y0, &mut warnings)?; } } }
                "rx_harvest" => { if c < cycles { if let Some(r) = rxr.as_mut() { r.cycle(&mut e, act, c, period, seed, &acr, &mut warnings)?; } } }
                _ => {}
            }
        }
        for u in 0..nu {
            let sm = &sms[u]; let r_ = e.rem[u]; let t = c * period;
            mets[u].push(Metrics { year: y0[u] + t, ba: sm.ba, tpa: sm.tpa, qmd: sm.qmd, tcuft: sm.tcuft, bdft: sm.bdft, rem_tcuft: r_[1], rem_bdft: r_[2],
                carbon_total: sm.c_ag * (1.0 + ROOT_FRAC), carbon_live_ag: sm.c_ag, carbon_removed: r_[0] * CARBON * 0.01, agb: sm.agb });
            dists[u].push((y0[u] + t, sm.dist.clone())); e.rem[u] = [0.0; 3];
        }
    }
    let cns: Vec<String> = sites.iter().map(|s| s.cn.clone()).collect();
    let mut bau_out: Option<Value> = None;
    if let Some(r) = &baur { bau_out = Some(r.log(&cns, &acr, period)); }
    if let Some(r) = &rxr { bau_out = Some(r.log(&cns, &acr, period)); }
    for u in 0..nu { results.insert(cns[u].clone(), PlotResult { status: "ok".into(), message: String::new(), metrics: std::mem::take(&mut mets[u]), dist: std::mem::take(&mut dists[u]) }); }
    Ok(RunOut { plots: results.into_iter().collect(), spsym, warnings: unique(warnings), bau: bau_out })
}

/// Julia `_select_stands` (scenario.jl; a unit = a site)
fn select_stands<P: SoaPlugin>(e: &Eng<P>, act: &Obj, acr: &[f64], seed: i64, c: i64) -> Result<Vec<usize>, String> {
    let sd = geto(act, "stands");
    let rank = gets(&sd, "rank", "all")?; let pct = getf(&sd, "area_pct", 100.0)?;
    let nu = e.pl.n_sites(); let ids: Vec<usize> = (0..nu).collect();
    if rank == "all" && pct >= 100.0 { return Ok(ids); }
    let score = |u: usize| -> f64 { match rank.as_str() {
        "max_biomass" => (0..e.pl.live(u)).fold(0.0, |s, k| s + e.pl.cohort(u, k).2),
        "oldest" => (0..e.pl.live(u)).fold(0.0f64, |m, k| crate::climate::jmax(m, e.pl.cohort(u, k).1)),
        _ => Rng::keyed(&[&seed.to_string(), &c.to_string(), &(u + 1).to_string(), "stands"]).f64() } };
    let sc: Vec<f64> = ids.iter().map(|&u| score(u)).collect();
    let mut order = ids; order.sort_by(|&p, &q| bau::jl_isless_cmp(sc[q], sc[p]));
    let target = pct / 100.0 * acr.iter().sum::<f64>(); let mut out = Vec::new(); let mut got = 0.0;
    for u in order { if got >= target { break; } out.push(u); got += acr[u]; }
    Ok(out)
}
