//! HBAD4P in the scenario engine: src/scenario_hbad4p.jl `run_scenario_hbad4p` (and its helpers), the replicates branch of src/scenario.jl
//! `run_scenario`, the request's plots (tools/pan_worker.jl `_plots`) and the generative stands (src/scenario_generative.jl `gen_units`).
use crate::bau::{self, BauRun, BauState};
use crate::climate::{l3_of_l4, scenario_climate};
use crate::data::State;
use crate::hbad4p::{self as h4, Site, SpP4, Tabs, NCLS, NL};
use crate::params::{H4Set, ParamSet};
use crate::plan::{geto, getf, gets, plan_events, sel_species};
use crate::rng::Rng;
use crate::rx::{self, RxRun, RxState};
use crate::types::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const H4_PLANT_LAG: i64 = 4;
const GEN_YEAR: i64 = 2025;
type Atoms = BTreeMap<usize, Vec<(f64, f64)>>;
type Cells = BTreeMap<(usize, usize), [f64; 4]>;

/// Julia `H4Stand`
#[derive(Clone)]
struct H4Stand { atoms: Atoms, h: Vec<f64>, a: Vec<f64>, planted: bool }

// ---------------------------------------------------------------- the request
fn jstr(v: &Value) -> String { match v { Value::String(s) => s.clone(), Value::Number(n) => n.as_f64().map(jl_float_or_int(n)).unwrap_or_default(), _ => v.to_string() } }
fn jl_float_or_int(n: &serde_json::Number) -> impl Fn(f64) -> String + '_ { move |x| if n.is_i64() || n.is_u64() { n.to_string() } else { jl_float(x) } }
fn fnum(v: Option<&Value>, def: f64) -> Result<f64, String> {
    match v { None | Some(Value::Null) => Ok(def), Some(Value::Number(n)) => Ok(n.as_f64().unwrap_or(def)), Some(x) => Err(format!("MethodError: {x} is no number")) }
}

/// Julia `_plots(req)` (with `site_class` and `soil` as the golden cases and the page give them: resolved per plot)
pub fn plots_of(req: &Value) -> Result<Vec<Plot>, String> {
    let ps = req.get("plots").and_then(|v| v.as_array()).ok_or("KeyError: key \"plots\" not found")?;
    let mut out = Vec::with_capacity(ps.len());
    for p in ps {
        let o = p.as_object().ok_or("a plot is no object")?;
        let cn = match o.get("cn") { Some(Value::String(s)) => s.clone(), Some(v) => return Err(format!("MethodError: no method matching String({v})")), None => return Err("KeyError: key \"cn\" not found".into()) };
        let opt = |k: &str| o.get(k).filter(|v| !v.is_null()).cloned();
        let cohorts = match o.get("cohorts").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::Array(a)) => {
                let mut rows = Vec::with_capacity(a.len());
                for c in a {
                    let g = |k: &str| c.get(k);
                    let sym = match g("sym") { Some(Value::String(s)) => s.to_uppercase(), v => return Err(format!("MethodError: no method matching String({})", v.map(|x| x.to_string()).unwrap_or("missing".into()))) };
                    let need = |k: &str| -> Result<f64, String> { match g(k) { Some(Value::Number(n)) => Ok(n.as_f64().unwrap_or(f64::NAN)), v => Err(format!("MethodError: no method matching Float64({})", v.map(|x| x.to_string()).unwrap_or("missing".into()))) } };
                    rows.push(CohortIn { sym, tph: need("tph")?, qmd_cm: need("qmd_cm")?, ht_m: fnum(g("ht_m"), f64::NAN)?, cr: fnum(g("cr"), 0.4)?, age: need("age")? });
                }
                Some(rows)
            }
            Some(v) => return Err(format!("a plot's cohorts are {v}, not a list")),
        };
        let soil = match o.get("soil").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::Array(a)) if a.len() == 4 => { let v: Vec<f64> = a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect(); Some([v[0], v[1], v[2], v[3]]) }
            Some(Value::Object(s)) => { let f = |k: &str| s.get(k).and_then(|x| x.as_f64()).unwrap_or(f64::NAN); Some([f("soil_por"), f("soil_fc"), f("soil_wp"), f("soil_rd")]) }
            Some(v) => return Err(format!("a plot's soil is {v}: [saturation, 33 kPa, 1500 kPa, rooting depth mm] or null")),
        };
        out.push(Plot {
            cn, acres: fnum(o.get("acres"), 1.0)?, l4: match o.get("l4") { None | Some(Value::Null) => String::new(), Some(v) => jstr(v) },
            lon: fnum(o.get("lon"), f64::NAN)?, lat: fnum(o.get("lat"), f64::NAN)?,
            site_class: o.get("site_class").and_then(|v| v.as_f64()).filter(|x| x.is_finite() && (1.0..=7.0).contains(&x.round_ties_even())).map(|x| x.round_ties_even() as i64),
            soil, cohorts, stand: opt("stand").map(|v| jstr(&v)), owner: opt("owner").map(|v| jstr(&v)), reserved: opt("reserved"), state: opt("state").map(|v| jstr(&v)),
            planted: opt("planted"), planted_chance: match opt("planted_chance") { None => None, Some(v) => Some(v.as_f64().ok_or(format!("MethodError: planted_chance {v} is no number"))?) },
            forest_type: opt("forest_type"), stand_age: match opt("stand_age") { None => None, Some(v) => v.as_f64() },
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------- the stand
#[inline] fn cell(k: usize, j: usize, v: usize) -> usize { h4::cell(k, j - 1, v) }

/// Julia `_h4_key`: a FIA symbol's key (its own, else the softwood / hardwood group key)
fn h4_key(st: &State, ps: &ParamSet, sym: &str) -> usize {
    let s = sym.trim().to_uppercase();
    if let Some(&k) = ps.sp_index.get(&s) { return k; }
    ps.sp_index[if st.is_softwood(&s) { "_S" } else { "_H" }]
}
/// Julia `_h4_soft`
fn h4_soft(st: &State, key: &str) -> bool { if key == "_S" { true } else if key == "_H" { false } else { st.is_softwood(key) } }

/// Julia `_h4_stand`: a stand from its cohort table; returns it and the trees / ha below 1 inch left out
fn h4_stand(st: &State, ps: &ParamSet, set: &H4Set, rows: &[CohortIn], lw: &[f64; 3]) -> (H4Stand, f64) {
    let nc = set.keys.len() * NCLS * NL;
    let mut s = H4Stand { atoms: Atoms::new(), h: vec![0.0; nc], a: vec![0.0; nc], planted: false };
    let mut trees: BTreeMap<(usize, usize), Vec<(f64, f64)>> = BTreeMap::new(); let mut acc: HashMap<(usize, usize), [f64; 4]> = HashMap::new(); let mut small = 0.0;
    for r in rows {
        let (n, d) = (r.tph, r.qmd_cm);
        if !(n > 0.0 && d > 0.0) { continue; }
        let j = h4::dclass(d); if j == 0 { small += n; continue; }
        let k = h4_key(st, ps, &r.sym); trees.entry((k, j)).or_default().push((n, d));
        let hok = r.ht_m.is_finite() && r.ht_m > 0.0; let a = acc.entry((k, j)).or_insert([0.0; 4]);
        *a = [a[0] + if hok { n * r.ht_m } else { 0.0 }, a[1] + if hok { n } else { 0.0 }, a[2] + n * r.age.max(1.0), a[3] + n];
    }
    for ((k, j), tr) in trees {
        let at = h4::merge_trees(&tr); let a = acc[&(k, j)];
        let n: f64 = at.iter().map(|x| x.0).sum(); let dq = (at.iter().map(|x| x.0 * (x.1 * x.1)).sum::<f64>() / n).sqrt();
        let h = if a[1] > 0.0 { a[0] / a[1] } else { h4::hstar(&set.p[k], &set.g, dq) };
        for v in 0..NL {
            let li = cell(k, j, v); s.atoms.insert(li, at.iter().map(|x| (x.0 * lw[v], x.1)).collect()); s.h[li] = h; s.a[li] = a[2] / a[3];
        }
    }
    (s, small)
}

/// Julia `_h4_cells`: (k, j) -> (trees / ha, QMD cm, height m, age yr), the lanes put together
fn h4_cells(s: &H4Stand) -> Cells {
    let mut acc: Cells = BTreeMap::new();
    for (&li, at) in &s.atoms {
        let k = li / (NCLS * NL); let j = (li / NL) % NCLS + 1;
        let (mut n, mut d2) = (0.0, 0.0); for &(x, d) in at { n += x; d2 += x * (d * d); }
        if !(n > 0.0) { continue; }
        let a = acc.entry((k, j)).or_insert([0.0; 4]); *a = [a[0] + n, a[1] + d2, a[2] + n * s.h[li], a[3] + n * s.a[li]];
    }
    for a in acc.values_mut() { *a = [a[0], (a[1] / a[0]).sqrt(), a[2] / a[0], a[3] / a[0]]; }
    acc
}

struct Summary { ba: f64, tpa: f64, qmd: f64, tcuft: f64, bdft: f64, agb: f64, c_ag: f64, dist: Dist, age: f64 }

/// Julia `_h4_agb`: g/m2
#[inline] fn h4_agb(st: &State, key: &str, n: f64, dq: f64) -> f64 { n * st.mass_lb(key, dq) * 453.592 / 10000.0 }

/// Julia `_h4_summary`
fn h4_summary(st: &State, ps: &ParamSet, set: &H4Set, s: &H4Stand) -> Result<Summary, String> {
    let (mut ba, mut tph, mut vol, mut bd, mut agb, mut amax) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64);
    let mut dist = Dist::new();
    for (&(k, _), &[n, dq, h, a]) in &h4_cells(s) {
        let bak = std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * n; let (v, bf) = crate::volume::cohort_volume(&ps.voleq[k], n, dq, h)?;
        ba += bak; tph += n; vol += v; bd += bf; agb += h4_agb(st, &set.keys[k], n, dq); amax = crate::climate::jmax(amax, a);
        let key = (ps.spcd(&set.keys[k]), (2 * (dq / 2.54 / 2.0).floor() as i64).min(40)); let e = dist.entry(key).or_insert((0.0, 0.0));
        *e = (e.0 + n * HA_PER_AC, e.1 + bak * M2HA_TO_FT2AC);
    }
    let tpa = tph * HA_PER_AC; let baf = ba * M2HA_TO_FT2AC;
    Ok(Summary { ba: baf, tpa, qmd: if tpa > 0.0 { (baf / (0.005454154 * tpa)).sqrt() } else { 0.0 }, tcuft: vol, bdft: bd, agb, c_ag: agb * CARBON * 0.01, dist, age: amax })
}

/// Julia `_h4_plant!`
fn h4_plant(st: &State, ps: &ParamSet, set: &H4Set, s: &mut H4Stand, sym: &str, tpa: f64, survival: f64, lw: &[f64; 3]) {
    let n = tpa / HA_PER_AC * survival.clamp(0.0, 100.0) / 100.0; if !(n > 0.0) { return; }
    let k = h4_key(st, ps, sym); let h0 = h4::hstar(&set.p[k], &set.g, h4::D_REC);
    for v in 0..NL {
        let li = cell(k, 1, v); let old = s.atoms.get(&li).cloned().unwrap_or_default(); let n0: f64 = old.iter().map(|x| x.0).sum(); let nv = n * lw[v];
        s.h[li] = (n0 * s.h[li] + nv * h0) / (n0 + nv); s.a[li] = (n0 * s.a[li] + nv * h4::A_REC) / (n0 + nv);
        let mut all = old; all.push((nv, h4::D_REC)); s.atoms.insert(li, h4::merge_trees(&all));
    }
    s.planted = true;
}

// ---------------------------------------------------------------- the run
struct Meta { cn: String, plot_id: usize, l4: String, l3: String, lat: f64, lon: f64, key: String, siteclcd: i64, soil: Option<[f64; 4]> }

struct Eng<'a> {
    st: &'a State, ps: &'a ParamSet, set: &'a H4Set, lw: [f64; 3],
    stands: Vec<H4Stand>, gone: Vec<i64>, rem: Vec<[f64; 3]>, pending: Vec<Vec<(i64, String, f64)>>, meta: Vec<Meta>, symof: HashMap<i64, String>,
    site: Site,
}

impl<'a> Eng<'a> {
    /// Julia `_h4_remove!`: one removal (a cohort = a cell); returns the removed (AGB g/m2, ft3/ac, board feet/ac)
    fn remove(&mut self, u: usize, act: &Obj, sym_ok: &dyn Fn(&str) -> bool) -> Result<[f64; 3], String> {
        let (st, ps, set) = (self.st, self.ps, self.set);
        let cells = h4_cells(&self.stands[u]); if cells.is_empty() { return Ok([0.0; 3]); }
        let ks: Vec<(usize, usize)> = cells.keys().copied().collect(); let cv: Vec<[f64; 4]> = cells.values().copied().collect(); let n = ks.len();
        let sl = geto(act, "selection");
        let alo = getf(&sl, "age_lo", 0.0)?; let ahi = getf(&sl, "age_hi", 9999.0)?;
        let dlo = match sl.get("dbh_lo") { Some(_) => getf(&sl, "dbh_lo", 0.0)?, None => getf(act, "dbh_lo", 0.0)? };
        let dhi = match sl.get("dbh_hi") { Some(_) => getf(&sl, "dbh_hi", 999.0)?, None => getf(act, "dbh_hi", 999.0)? };
        let sel: Vec<usize> = (0..n).filter(|&i| sym_ok(&set.keys[ks[i].0]) && alo <= cv[i][3] && cv[i][3] <= ahi && dlo <= cv[i][1] / 2.54 && cv[i][1] / 2.54 <= dhi).collect();
        if sel.is_empty() { return Ok([0.0; 3]); }
        let rm = geto(act, "removal");
        let typ = gets(&rm, "type", "percent_biomass")?; let val = getf(&rm, "value", 0.0)?; let dir = gets(&rm, "direction", "below")?;
        let mut f = vec![0.0; n];
        let metric = |i: usize| -> f64 { let c = cv[i]; match typ.as_str() {
            "residual_ba" => std::f64::consts::PI / 4.0 * ((c[1] / 100.0) * (c[1] / 100.0)) * c[0] * M2HA_TO_FT2AC,
            "residual_tpa" => c[0] * HA_PER_AC, _ => c[0] * HA_PER_AC * (c[1] / 25.4).powf(1.605) } };
        if typ == "clearcut" { for &i in &sel { f[i] = 1.0; } }
        else if typ == "percent_biomass" { for &i in &sel { f[i] = (val / 100.0).clamp(0.0, 1.0); } }
        else {
            let mut excess = (0..n).fold(0.0, |s, i| s + metric(i)) - val;
            if excess > 0.0 {
                if dir == "proportional" {
                    let s = sel.iter().fold(0.0, |s, &i| s + metric(i)); let x = if s > 0.0 { (excess / s).clamp(0.0, 1.0) } else { 0.0 };
                    for &i in &sel { f[i] = x; }
                } else if dir == "table" {
                    let (edges, take) = rx::removal_table(&rm)?.ok_or("a removal by a table (direction \"table\") gives no table (edges, take)")?;
                    let mt: Vec<f64> = sel.iter().map(|&i| metric(i)).collect(); let names: Vec<String> = sel.iter().map(|&i| set.keys[ks[i].0].clone()).collect();
                    let soft: Vec<bool> = names.iter().map(|x| h4_soft(st, x)).collect(); let dbh: Vec<f64> = sel.iter().map(|&i| cv[i][1] / 2.54).collect();
                    let wt = rx::rx_table_weights(&names, &soft, &dbh, &mt, &edges, &take)?;
                    let ff = rx::rx_fill(&mt, &wt, excess)?;
                    for (a, &i) in sel.iter().enumerate() { f[i] = ff[a]; }
                } else {
                    let mut order = sel.clone();
                    if dir == "above" { order.sort_by(|&p, &q| bau::jl_isless_cmp(cv[q][1], cv[p][1])); } else { order.sort_by(|&p, &q| bau::jl_isless_cmp(cv[p][1], cv[q][1])); }
                    for i in order {
                        if excess <= 1e-9 { break; }
                        let c = metric(i); if !(c > 0.0) { continue; }
                        f[i] = (excess / c).min(1.0); excess -= f[i] * c;
                    }
                }
            }
        }
        let (mut rb, mut rv, mut rs) = (0.0, 0.0, 0.0);
        let s = &mut self.stands[u];
        for i in 0..n {
            if !(f[i] > 0.0) { continue; }
            let (k, j) = ks[i]; let [nn, dq, h, _] = cv[i]; let (v, bf) = crate::volume::cohort_volume(&ps.voleq[k], nn, dq, h)?;
            rb += h4_agb(st, &set.keys[k], nn, dq) * f[i]; rv += v * f[i]; rs += bf * f[i];
            for vv in 0..NL {
                let li = cell(k, j, vv);
                if let Some(at) = s.atoms.get_mut(&li) { if f[i] >= 1.0 { s.atoms.remove(&li); } else { for x in at.iter_mut() { x.0 *= 1.0 - f[i]; } } }
            }
        }
        Ok([rb, rv, rs])
    }

    /// the run's `plant!(units, act)` (HBAD4P+S: the seeding event)
    fn plant(&mut self, units: &[usize], act: &Obj, warnings: &mut Vec<String>) -> Result<(), String> {
        let spec = match act.get("species") { None | Some(Value::Null) => String::new(), Some(Value::String(s)) => s.clone(), Some(v) => return Err(format!("MethodError: no method matching String({v})")) };
        let syms: Vec<String> = spec.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().to_uppercase()).collect();
        let tpa = act.get("tpa").filter(|v| !v.is_null()).map(|v| crate::plan::as_f64(v, "tpa")).transpose()?;
        let surv = match act.get("survival") { None | Some(Value::Null) => 100.0, Some(v) => crate::plan::as_f64(v, "survival")? };
        let lag = match act.get("lag") { None | Some(Value::Null) => H4_PLANT_LAG, Some(v) => crate::plan::as_int(v, "lag")? };
        if lag < 0 { return Err("HBAD4P: a planting's lag must be 0 or more years".into()); }
        for &u in units {
            if self.gone[u] > 0 { continue; }
            let mut us = syms.clone();
            if us.is_empty() {
                let code = if self.meta[u].l3 == "8.5.3" { 111 } else { 131 };
                match self.symof.get(&code) { Some(s) => us = vec![s.clone()], None => {
                    warnings.push(format!("HBAD4P: a planting without a species, and the default one (FIA {code}) is not in this parameter set; nothing planted")); continue; } }
            }
            for sym in us {
                let n = (match tpa { Some(t) => t, None => match self.ps.spcd(&sym) { 131 => 480.0, 111 => 395.0, 121 => 260.0, _ => 480.0 } }) * surv.clamp(0.0, 100.0) / 100.0;
                if !(n > 0.0) { continue; }
                if lag == 0 { h4_plant(self.st, self.ps, self.set, &mut self.stands[u], &sym, n, 100.0, &self.lw); }
                else { self.pending[u].push((lag, sym.clone(), n)); self.stands[u].planted = true; }
            }
        }
        Ok(())
    }

    /// the run's `cleared!`: a clearcut that took something and left no tree of 1 inch ends a planted stand and its seedings on their way
    fn cleared(&mut self, u: usize, act: &Obj, r3: &[f64; 3]) {
        let typ = act.get("removal").and_then(|r| r.get("type")).and_then(|t| t.as_str()).unwrap_or("");
        if typ == "clearcut" && r3.iter().any(|&x| x > 0.0) && h4_cells(&self.stands[u]).is_empty() { self.stands[u].planted = false; self.pending[u].clear(); }
    }

    /// Julia `_h4_grow!`: every stand `years` years with the kernel's annual step
    fn grow(&mut self, p: &[SpP4], tabs: &Tabs, years: i64, w: &[f64], wn: &[f64], t: &[f64], c: &[f64], q: &[f64]) -> Result<(), String> {
        let nk = self.set.keys.len(); let (lz, lw) = h4::lanes(&self.set.lanemode)?;
        for (u, s) in self.stands.iter_mut().enumerate() {
            let mut big = vec![0.0; nk];
            for (&li, at) in &s.atoms { let k = li / (NCLS * NL); for &(n, d) in at { if d >= h4::DSEED { big[k] += n; } } }
            let x = &mut self.site;
            for k in 0..nk { x.seed0[k] = big[k] >= h4::SEED_MIN; }
            x.planted = s.planted; x.w = w[u]; x.wn = wn[u]; x.t = t[u]; x.c = c[u]; x.q = q[u]; x.cap = self.set.ceiling; x.lz = lz; x.lw = lw;
            x.load(&s.atoms, &s.h, &s.a)?;
            for _ in 0..years { x.step(p, &self.set.g, 1.0, tabs); }
            x.store(&mut s.atoms); s.h.copy_from_slice(&x.h); s.a.copy_from_slice(&x.a);
        }
        Ok(())
    }

    /// Julia `_h4_harvest_state`: the cells as the harvest generators read them. Returns (rx form, bau form) parts.
    fn harvest_parts(&self, u: usize) -> HState {
        let (st, ps) = (self.st, self.ps);
        let mut ba = 0.0; let mut aw = 0.0; let mut hs = HState::default();
        for (&(k, _), &[n, dq, h, a]) in &h4_cells(&self.stands[u]) {
            let b = std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * n; ba += b; aw += b * a;
            let key = &self.set.keys[k]; let soft = h4_soft(st, key);
            if dq >= 2.54 { hs.all.push((n, dq, h, soft)); }
            if dq >= 12.7 { hs.t.push(n); hs.d.push(dq); hs.h.push(h); hs.s.push(soft); hs.g.push(bau::bau_group(ps.spcd(key), soft)); }
        }
        hs.mean_age = if ba > 0.0 { aw / ba } else { f64::NAN }; hs.baf = ba * M2HA_TO_FT2AC;
        hs
    }
}

#[derive(Default)]
struct HState { baf: f64, mean_age: f64, t: Vec<f64>, d: Vec<f64>, h: Vec<f64>, s: Vec<bool>, g: Vec<&'static str>, all: Vec<(f64, f64, f64, bool)> }
impl HState {
    fn w(&self) -> Vec<f64> { self.t.iter().zip(&self.d).map(|(t, d)| t * (d * d)).collect() }
    fn big_qmd_soft(&self) -> (Vec<f64>, f64, f64, f64) {
        let w = self.w(); let sw: f64 = w.iter().sum(); let st: f64 = self.t.iter().sum();
        let big = self.d.iter().zip(&self.t).map(|(d, t)| std::f64::consts::PI / 4.0 * ((d / 100.0) * (d / 100.0)) * t).sum::<f64>() * M2HA_TO_FT2AC;
        let qmd = (sw / st).sqrt() / 2.54; let soft = w.iter().zip(&self.s).filter(|(_, s)| **s).map(|(w, _)| *w).sum::<f64>() / sw;
        (w, big, qmd, soft)
    }
}

impl<'a> Stands for Eng<'a> {
    fn rx_state(&self, u: usize) -> RxState {
        let hs = self.harvest_parts(u);
        if hs.t.is_empty() { return RxState { ba: hs.baf, qmd: 0.0, height: 0.0, softwood_share: 0.0, big_ba: 0.0, mean_age: hs.mean_age }; }
        let (w, big, qmd, soft) = hs.big_qmd_soft();
        let sw: f64 = w.iter().sum(); let wh: f64 = w.iter().zip(&hs.h).map(|(w, h)| w * h).sum();
        RxState { ba: hs.baf, qmd, height: wh / sw * 3.280839895, softwood_share: soft, big_ba: big, mean_age: hs.mean_age }
    }
    fn bau_state(&self, u: usize) -> BauState {
        let hs = self.harvest_parts(u);
        let (all_dia, all_height, all_soft) = bau::bau_all_trees(&hs.all);
        if hs.t.is_empty() {
            let l = bau::bau_leading(&hs.g, &hs.t, &hs.h, 0.0);
            return BauState { ba: hs.baf, tree_dia: f64::NAN, tree_height: f64::NAN, softwood_share: f64::NAN, big_ba: 0.0, mean_age: hs.mean_age, all_dia, all_height, all_soft,
                leading: l.leading, leading_share: l.leading_share, leading_ba: l.leading_ba, leading_height: l.leading_height };
        }
        let (w, big, qmd, soft) = hs.big_qmd_soft();
        let mut order: Vec<usize> = (0..hs.h.len()).collect(); order.sort_by(|&p, &q| bau::jl_isless_cmp(hs.h[p], hs.h[q]));
        let st: f64 = hs.t.iter().sum(); let mut cum = 0.0; let mut pick = order[order.len() - 1];
        for &k in &order { cum += hs.t[k]; if cum / st >= 0.8 - 1e-12 { pick = k; break; } }
        let hft: Vec<f64> = hs.h.iter().map(|h| h * 3.280839895).collect();
        let l = bau::bau_leading(&hs.g, &w, &hft, hs.baf);
        BauState { ba: hs.baf, tree_dia: qmd, tree_height: hs.h[pick] * 3.280839895, softwood_share: soft, big_ba: big, mean_age: hs.mean_age, all_dia, all_height, all_soft,
            leading: l.leading, leading_share: l.leading_share, leading_ba: l.leading_ba, leading_height: l.leading_height }
    }
    fn cut(&mut self, u: usize, action: &Obj) -> Result<(), String> {
        if self.gone[u] > 0 { return Ok(()); }
        let r3 = self.remove(u, action, &|_| true)?;
        for i in 0..3 { self.rem[u][i] += r3[i]; }
        self.cleared(u, action, &r3);
        Ok(())
    }
    fn plant(&mut self, u: usize, action: &Obj, warnings: &mut Vec<String>) -> Result<(), String> { Eng::plant(self, &[u], action, warnings) }
}

/// `simulate` with an HBAD4P set: Julia `run_scenario` (its replicates branch) and `run_scenario_hbad4p`
pub fn run(st: &State, ps: &ParamSet, req: &Value) -> Result<RunOut, String> {
    let plots = plots_of(req)?;
    let plan = req.get("plan").ok_or("KeyError: key \"plan\" not found")?;
    let climate = req.get("climate").filter(|v| !v.is_null());
    let seed = match req.get("seed") { None => 1, Some(v) => crate::plan::as_int(v, "seed")? };
    let establishment = match req.get("establishment") { None => true, Some(Value::Bool(b)) => *b, Some(v) => return Err(format!("TypeError: establishment is {v}, not a Bool")) };
    let bact = bau::action_of(plan)?;
    if let Some(b) = &bact {
        let r = match b.get("replicates") { None => 1, Some(v) => crate::plan::as_int(v, "replicates")? };
        if r > 1 {
            let mut plan1 = plan.clone();
            if let Some(a) = plan1.get_mut("actions").and_then(|a| a.as_array_mut()) {
                for x in a.iter_mut() { if let Some(o) = x.as_object_mut() { if matches!(o.get("kind").and_then(|k| k.as_str()), Some("bau_harvest") | Some("rx_harvest")) { o.insert("replicates".into(), Value::from(1)); } } }
            }
            let mut runs = Vec::new();
            for i in 1..=r { runs.push(run_once(st, ps, &plots, &plan1, climate, seed + i - 1, establishment)?); }
            return Ok(bau::mean_runs(runs));
        }
    }
    run_once(st, ps, &plots, plan, climate, seed, establishment)
}

fn unique(w: Vec<String>) -> Vec<String> { let mut out: Vec<String> = Vec::new(); for x in w { if !out.contains(&x) { out.push(x); } } out }
fn none(status: &str, msg: &str) -> PlotResult { PlotResult { status: status.into(), message: msg.into(), metrics: vec![], dist: vec![] } }

/// Julia `run_scenario_hbad4p`
fn run_once(st: &State, ps: &ParamSet, plots: &[Plot], plan: &Value, climate: Option<&Value>, seed: i64, establishment: bool) -> Result<RunOut, String> {
    let set = ps.h4.as_ref().ok_or("not an HBAD4P parameter set")?;
    let po = plan.as_object().cloned().unwrap_or_default();
    let mut warnings: Vec<String> = Vec::new(); let mut results: BTreeMap<String, PlotResult> = BTreeMap::new();
    let cycles = crate::plan::geti(&po, "cycles", 10)?; let period = crate::plan::geti(&po, "period", 10)?;
    let spsym = || -> Vec<(i64, String)> { ps.spcd.iter().map(|(k, v)| (*v, k.clone())).collect() };
    let is_gen = !plots.is_empty() && plots.iter().all(|x| x.cohorts.is_some());
    if !is_gen {
        if plots.iter().any(|x| x.cohorts.is_some()) { return Err("a scenario request cannot mix generative stands (with cohorts) and FIA / TreeMap plots".into()); }
        for x in plots { results.insert(x.cn.clone(), none("no_data", "HBAD4P starts from stand cohort tables (the 'stands' vegetation sources); FIA plot visits are not wired yet")); }
        return Ok(RunOut { plots: results.into_iter().collect(), spsym: vec![], warnings: vec!["HBAD4P: this engine starts from stand cohort tables; the plots of this request are FIA plot visits and were not simulated".into()], bau: None });
    }
    warnings.extend(ps.warnings.iter().cloned());
    let (_, lw) = h4::lanes(&set.lanemode)?;
    // gen_units
    let mut nsc = 0; let mut nnl = 0;
    let mut acres: HashMap<String, f64> = HashMap::new(); for x in plots { acres.insert(x.cn.clone(), x.acres); }
    let mut meta: Vec<Meta> = Vec::new(); let mut stands: Vec<H4Stand> = Vec::new(); let mut small = 0.0; let mut ok_plots: Vec<usize> = Vec::new();
    let mut units: Vec<(usize, String)> = Vec::new();
    for (i, x) in plots.iter().enumerate() {
        let l3 = if x.l4.is_empty() { String::new() } else { l3_of_l4(&x.l4) };
        if l3.is_empty() { nnl += 1; units.push((i, String::new())); continue; }
        if x.site_class.unwrap_or(0) > 0 { nsc += 1; }
        units.push((i, l3));
    }
    if nnl > 0 { warnings.push(format!("{nnl} generative stand(s) have no L4 ecoregion location; they were not simulated")); }
    warnings.push(format!("initial vegetation: generative stand cohorts (TreeMap-independent), state of {GEN_YEAR}; site class from the location for {nsc} of {} stands", plots.len()));
    for (i, l3) in units {
        let x = &plots[i];
        if l3.is_empty() { results.insert(x.cn.clone(), none("no_data", "no location for this stand")); continue; }
        if !(set.l3.is_empty() || set.l3.contains(&l3)) { results.insert(x.cn.clone(), none("out_of_region", &format!("EPA L3 {l3} is outside the parameter set's region"))); continue; }
        let rows: Vec<CohortIn> = x.cohorts.as_ref().map(|c| c.iter().filter(|r| r.tph > 0.0 && r.qmd_cm > 0.0).cloned().collect()).unwrap_or_default();
        let (s, sm) = h4_stand(st, ps, set, &rows, &lw); small += sm;
        meta.push(Meta { cn: x.cn.clone(), plot_id: meta.len() + 1, l4: x.l4.clone(), l3, lat: x.lat, lon: x.lon, key: format!("0_0_0_{}", i + 1), siteclcd: x.site_class.unwrap_or(0),
            soil: if x.lon.is_finite() { x.soil.filter(|v| v.iter().all(|y| y.is_finite() && *y > 0.0)) } else { None } });
        stands.push(s); ok_plots.push(i);
    }
    if meta.is_empty() { return Ok(RunOut { plots: results.into_iter().collect(), spsym: spsym(), warnings: unique(warnings), bau: None }); }
    if small > 0.0 { warnings.push("HBAD4P: cohorts below 1 inch are not part of the stand table and were left out".into()); }
    let nu = stands.len();
    let (wser, wn, tser, cser) = h4_climate(st, set, &meta, cycles, period, climate, &mut warnings)?;
    let p: Vec<SpP4> = if establishment { set.p.clone() } else { set.p.iter().map(|q| SpP4 { ln_f: f64::NEG_INFINITY, ..*q }).collect() };
    let tabs = Tabs::new(&p, &set.g);
    let events = plan_events(&po, cycles)?;
    let acr: Vec<f64> = meta.iter().map(|m| acres[&m.cn]).collect();
    let mut mets: Vec<Vec<Metrics>> = vec![Vec::new(); nu]; let mut dists: Vec<Vec<(i64, Dist)>> = vec![Vec::new(); nu];
    let y0: Vec<i64> = vec![GEN_YEAR; nu];
    let qs: Vec<f64> = meta.iter().map(|m| h4_site_q(m.siteclcd)).collect();
    let symof: HashMap<i64, String> = ps.spcd.iter().map(|(k, v)| (*v, k.clone())).collect();
    let mut e = Eng { st, ps, set, lw, stands, gone: vec![0; nu], rem: vec![[0.0; 3]; nu], pending: vec![Vec::new(); nu], meta, symof, site: Site::new(set.keys.len()) };
    // the kernel grows a planted stand as one: the plot's own word or a draw from its chance
    let mut given: HashMap<&str, &Plot> = HashMap::new(); for x in plots { given.insert(&x.cn, x); }
    for u in 0..nu { e.stands[u].planted = bau::unit_planted(given[e.meta[u].cn.as_str()], seed)?; }
    let umeta: Vec<UnitMeta> = e.meta.iter().map(|m| UnitMeta { cn: m.cn.clone(), key: m.key.clone(), l3: m.l3.clone(), l4: m.l4.clone(), lon: m.lon, lat: m.lat, site_class: m.siteclcd, map_stand: true, rec: None }).collect();
    let bact = bau::action_of(plan)?;
    let mut rxr: Option<RxRun> = None; let mut baur: Option<BauRun> = None;
    if let Some(b) = &bact {
        if b.get("kind").and_then(|k| k.as_str()) == Some("rx_harvest") { rxr = Some(RxRun::new(st, ps, b, &umeta, plots, &e, &mut warnings, seed, &rx::H4_TAIL.replace("{}", &rx::H4_PLANT_LAG.to_string()))?); }
        else { baur = Some(BauRun::new(st, ps, b, &umeta, plots, &e, &mut warnings, seed, &rx::H4_TAIL.replace("{}", &rx::H4_PLANT_LAG.to_string()))?); }
    }
    for c in 0..=cycles {
        if c > 0 {
            // one cycle's growth; the trees of a seeding enter in the year they reach 1 in
            let w: Vec<f64> = (0..nu).map(|u| wser[u][(c - 1) as usize]).collect(); let t: Vec<f64> = (0..nu).map(|u| tser[u][(c - 1) as usize]).collect();
            let cc: Vec<f64> = (0..nu).map(|u| cser[u][(c - 1) as usize]).collect();
            let mut left = period;
            while left > 0 {
                let due = e.pending.iter().flatten().fold(left, |m, x| m.min(x.0));
                let step = left.min(due);
                e.grow(&p, &tabs, step, &w, &wn, &t, &cc, &qs)?; left -= step;
                for u in 0..nu { if e.gone[u] > 0 { e.stands[u].atoms.clear(); } }
                for u in 0..nu {
                    if e.pending[u].is_empty() { continue; }
                    let mut keep = Vec::new();
                    for (y, sym, n) in std::mem::take(&mut e.pending[u]) {
                        if y <= step { h4_plant(st, ps, set, &mut e.stands[u], &sym, n, 100.0, &lw); } else { keep.push((y - step, sym, n)); }
                    }
                    e.pending[u] = keep;
                }
            }
        }
        let sms: Vec<Summary> = (0..nu).map(|u| h4_summary(st, ps, set, &e.stands[u])).collect::<Result<_, _>>()?;
        // manage!
        for (ec, kind, act) in &events {
            if *ec != c { continue; }
            match kind.as_str() {
                "rx_harvest" => { if c < cycles { if let Some(r) = rxr.as_mut() { r.cycle(&mut e, act, c, period, seed, &acr, &mut warnings)?; } } }
                "bau_harvest" => { if c < cycles { if let Some(r) = baur.as_mut() { r.cycle(&mut e, act, c, period, seed, &acr, &y0, &mut warnings)?; } } }
                "plant" => { let all: Vec<usize> = (0..nu).collect(); e.plant(&all, act, &mut warnings)?; }
                "harvest" => {
                    let spf = sel_species(geto(act, "selection").get("species"))?;
                    let ok = key_filter(st, ps, set, &spf);
                    let us = selected(&e, act, &sms, c, seed, &acr)?;
                    for &u in &us { let r3 = e.remove(u, act, &ok)?; for i in 0..3 { e.rem[u][i] += r3[i]; } e.cleared(u, act, &r3); }
                    if let Some(pa) = act.get("plant_after").filter(|v| !v.is_null()) { let pa = pa.as_object().cloned().unwrap_or_default(); e.plant(&us, &pa, &mut warnings)?; }
                }
                "disturb" => {
                    let share = getf(act, "mortality_pct", f64::NAN)?;
                    if !(0.0 <= share && share <= 100.0) { return Err("disturb: mortality_pct must be between 0 and 100".into()); }
                    let spf = sel_species(geto(act, "selection").get("species"))?;
                    let hit = key_filter(st, ps, set, &spf);
                    let mut kill = act.clone(); kill.insert("removal".into(), serde_json::json!({"type": "percent_biomass", "value": share}));
                    for u in selected(&e, act, &sms, c, seed, &acr)? { e.remove(u, &kill, &hit)?; }
                }
                "land_use_change" => {
                    if c < cycles {
                        let rate = getf(act, "rate_pct_per_year", f64::NAN)?;
                        if !(0.0 <= rate && rate <= 100.0) { return Err("land_use_change: rate_pct_per_year must be between 0 and 100".into()); }
                        let chance = 1.0 - (1.0 - rate / 100.0).powf(period as f64);
                        for u in 0..nu {
                            if !(e.gone[u] == 0 && Rng::keyed(&[&seed.to_string(), &c.to_string(), &e.meta[u].plot_id.to_string(), "land_use_change"]).f64() < chance) { continue; }
                            e.gone[u] = y0[u] + c * period; e.stands[u].atoms.clear(); e.pending[u].clear(); e.stands[u].planted = false;
                            if let Some(r) = rxr.as_mut() { r.reserve(u); }
                            if let Some(r) = baur.as_mut() { r.reserve(u); }
                        }
                    }
                }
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
    let cns: Vec<String> = e.meta.iter().map(|m| m.cn.clone()).collect();
    let mut bau_out: Option<Value> = None;
    if let Some(r) = &baur { bau_out = Some(r.log(&cns, &acr, period)); }
    if let Some(r) = &rxr { bau_out = Some(r.log(&cns, &acr, period)); }
    for u in 0..nu {
        let msg = if e.gone[u] > 0 { format!("left forest after {} (land-use change)", e.gone[u]) } else { String::new() };
        results.insert(e.meta[u].cn.clone(), PlotResult { status: "ok".into(), message: msg, metrics: std::mem::take(&mut mets[u]), dist: std::mem::take(&mut dists[u]) });
    }
    let ng = e.gone.iter().filter(|&&g| g > 0).count();
    if ng > 0 {
        let lost: f64 = (0..nu).filter(|&u| e.gone[u] > 0).map(|u| acr[u]).sum(); let tot: f64 = acr.iter().sum();
        warnings.push(format!("land-use change: {ng} of {nu} stands, {} of {} acres, left forest in this run; their rows are empty from then on", jl_float(jl_round(lost, 1)), jl_float(jl_round(tot, 1))));
    }
    let _ = ok_plots;
    Ok(RunOut { plots: results.into_iter().collect(), spsym: spsym(), warnings: unique(warnings), bau: bau_out })
}

/// the selected species' keys (`ok(key)` / `hit(key)` of the run): every key, or the keys the symbols map to
fn key_filter<'a>(st: &'a State, ps: &'a ParamSet, set: &'a H4Set, spf: &Option<BTreeSet<String>>) -> impl Fn(&str) -> bool + 'a {
    let keys: Option<BTreeSet<String>> = spf.as_ref().map(|s| s.iter().map(|x| set.keys[h4_key(st, ps, x)].clone()).collect());
    move |key: &str| keys.as_ref().is_none_or(|k| k.contains(key))
}

/// the run's `host_ba(act, u)`: basal area (ft2/ac) the stand holds now of the trees an action selects (or its host)
fn host_ba(e: &Eng, act: &Obj, u: usize) -> Result<f64, String> {
    let sl = geto(act, "selection"); let mut spf = sel_species(sl.get("species"))?;
    let mut dlo = match sl.get("dbh_lo") { Some(_) => getf(&sl, "dbh_lo", 0.0)?, None => getf(act, "dbh_lo", 0.0)? };
    let mut dhi = match sl.get("dbh_hi") { Some(_) => getf(&sl, "dbh_hi", 999.0)?, None => getf(act, "dbh_hi", 999.0)? };
    let sd = geto(act, "stands");
    if let Some(hs) = sd.get("host_species").filter(|v| !v.is_null()) { spf = sel_species(Some(hs))?; }
    dlo = getf(&sd, "host_dbh_lo", dlo)?; dhi = getf(&sd, "host_dbh_hi", dhi)?;
    let hit = key_filter(e.st, e.ps, e.set, &spf);
    let mut s = 0.0;
    for (&(k, _), &[n, dq, _, _]) in &h4_cells(&e.stands[u]) {
        if hit(&e.set.keys[k]) && dlo <= dq / 2.54 && dq / 2.54 <= dhi { s += std::f64::consts::PI / 4.0 * ((dq / 100.0) * (dq / 100.0)) * n; }
    }
    Ok(s * M2HA_TO_FT2AC)
}

/// the run's `selected(act, sms, c)`: the stands an action applies to, of those still forest
fn selected(e: &Eng, act: &Obj, sms: &[Summary], c: i64, seed: i64, acr: &[f64]) -> Result<Vec<usize>, String> {
    let sd = geto(act, "stands");
    let rank = gets(&sd, "rank", "all")?; let pct = getf(&sd, "area_pct", 100.0)?; let floor = getf(&sd, "min_host_ba", 0.0)?;
    let of = gets(&sd, "area_pct_of", "all")?;
    if !(of == "all" || of == "eligible") { return Err(format!("stands.area_pct_of is \"{of}\": all or eligible")); }
    if !["all", "random", "max_biomass", "oldest"].contains(&rank.as_str()) { return Err(format!("stands.rank is \"{rank}\": all, random, max_biomass or oldest")); }
    let mut ids = Vec::new();
    for u in 0..e.stands.len() { if e.gone[u] == 0 && (floor <= 0.0 || host_ba(e, act, u)? >= floor) { ids.push(u); } }
    if rank == "all" && pct >= 100.0 { return Ok(ids); }
    let score = |u: usize| -> f64 { match rank.as_str() { "max_biomass" => sms[u].agb, "oldest" => sms[u].age,
        _ => Rng::keyed(&[&seed.to_string(), &c.to_string(), &e.meta[u].plot_id.to_string(), "stands"]).f64() } };
    let target = pct / 100.0 * if of == "eligible" { ids.iter().fold(0.0, |s, &u| s + acr[u]) } else { acr.iter().sum::<f64>() };
    let sc: Vec<f64> = (0..e.stands.len()).map(|u| if ids.contains(&u) { score(u) } else { 0.0 }).collect();
    let mut order = ids.clone(); order.sort_by(|&p, &q| bau::jl_isless_cmp(sc[q], sc[p]));
    let mut out = Vec::new(); let mut got = 0.0;
    for u in order { if got >= target { break; } out.push(u); got += acr[u]; }
    Ok(out)
}

/// Julia `h4_site_q`: the site term's covariate of FIA's site productivity class (0: class 5 or not known)
fn h4_site_q(class: i64) -> f64 {
    const MID: [f64; 7] = [250.0, 195.0, 142.0, 102.0, 67.0, 35.0, 10.0];
    if (1..=7).contains(&class) { (MID[(class - 1) as usize] / 67.0).ln() } else { 0.0 }
}

type Ser = Vec<Vec<f64>>;
/// Julia `_h4_climate`: per stand and cycle the water index W, its normal Wn, the temperature T and CO2 C
fn h4_climate(st: &State, set: &H4Set, meta: &[Meta], cycles: i64, period: i64, climate: Option<&Value>, warnings: &mut Vec<String>) -> Result<(Ser, Vec<f64>, Ser, Ser), String> {
    let np = meta.len(); let nc = cycles.max(0) as usize;
    let mut w = vec![vec![set.wn_median; nc]; np]; let mut wn = vec![set.wn_median; np]; let mut t = vec![vec![set.t_median; nc]; np]; let mut c = vec![vec![h4::CREF; nc]; np];
    if st.climate.is_empty() {
        warnings.push("HBAD4P: the climate tables not found; water, temperature and CO2 stay at the fit's typical values (no climate response)".into());
        return Ok((w, wn, t, c));
    }
    let mut w3 = Vec::new();
    let wu: Vec<crate::water::WaterUnit> = meta.iter().map(|m| crate::water::WaterUnit { l4: &m.l4, lat: m.lat, lon: m.lon, soil: m.soil, year0: GEN_YEAR }).collect();
    let water = crate::water::hbad3p_water(st, &wu, cycles * period, climate, &mut w3)?;
    warnings.extend(w3.into_iter().map(|x| x.replace("HBAD3P", "HBAD4P")));
    let y1 = GEN_YEAR; let y2 = GEN_YEAR + cycles * period;
    let mut l4s: Vec<String> = meta.iter().map(|m| m.l4.clone()).collect(); l4s.sort(); l4s.dedup();
    let (_, cs, co2) = scenario_climate(st, &l4s, y1, y2, climate)?;
    let ta: HashMap<&String, Vec<f64>> = cs.iter().map(|(l, d)| (l, d.v[0].chunks(12).zip(d.v[1].chunks(12)).map(|(a, b)| a.iter().zip(b).map(|(x, y)| 0.5 * (x + y)).sum::<f64>() / 12.0).collect())).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    for (i, m) in meta.iter().enumerate() {
        if let Some((_, ws, wns)) = &water { wn[i] = wns[i]; let _ = ws; }
        for cc in 1..=cycles {
            let ya = GEN_YEAR + (cc - 1) * period; let a = (ya - y1) as usize; let b = (ya - y1 + period) as usize;
            c[i][(cc - 1) as usize] = mean(&co2[a..b]); t[i][(cc - 1) as usize] = mean(&ta[&m.l4][a..b]);
            if let Some((fy, ws, _)) = &water {
                let s = &ws[i]; let len = s.len() as i64;
                w[i][(cc - 1) as usize] = (0..period).map(|tt| s[((ya + tt - fy + 1).clamp(1, len) - 1) as usize]).fold(0.0, |acc, x| acc + x) / period as f64;
            }
        }
    }
    Ok((w, wn, t, c))
}
