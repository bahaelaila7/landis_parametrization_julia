//! The engine's tables, given once by the page (`pan_load(name, bytes)`); the engine reads no file. Names (docs/WASM_ENGINES.md):
//!   volume_eqs.csv   data/volume_eqs_r4.csv (Julia `_voleq_table`)
//!   co2.csv          observed annual CO2, `year,co2_ppm` (Julia `_co2_observed`)
//!   species.json     {"codes": {symbol: SPCD}, "softwood": [symbols], "mass": {symbol: [mq_a, mq_b]}, "spgrp": {SPCD: E_SPGRPCD}}
//!                    = FIADB REF_SPECIES (`_species_codes`, `_gen_grp`, `_spgrp_codes`) and the HBAD v1 mass allometry (`_gen_mass_lb`)
//!   climate/<L4>     f64 little endian [tmin, tmax, ppt][year 1895..2150][month 1..12], NaN where none (observed to 2024, forecast after)
//!   params/<file>    a parameter set's YAML (the worker's defaults, `PARAMS_DIR`)
//!   hbad_translation.json  the HBAD v1 translation (AGB, age) -> (trees/ha, QMD, height) of every parameter species (results/hbad: `load_priors`)
//!   plots/<part>     inventory plots (FIA PLOT.CN -> the start of a scenario plot), in parts; every part loaded adds to the others (tools/wasm_plot_tables.jl)
//!   anything else    kept as bytes in `tables` (the harvest generators read theirs from there)
use crate::params::ParamSet;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

pub const CLIM_Y0: i64 = 1895;
pub const CLIM_Y1: i64 = 2150;
pub const CLIM_NY: usize = (CLIM_Y1 - CLIM_Y0 + 1) as usize;

/// One volume equation (Julia `VolEq`): v = cf exp(b0) ba^b1 H^b2.
#[derive(Clone, Copy, Debug)]
pub struct VolEq { pub b0: f64, pub b1: f64, pub b2: f64, pub cf: f64, pub min_dbh: f64, pub sq_a: f64, pub sq_c: f64 }

#[derive(Default, Debug)]
pub struct Species {
    pub codes: HashMap<String, i64>,
    pub softwood: HashSet<String>,
    pub mass: HashMap<String, (f64, f64)>,
    pub spgrp: HashMap<i64, i64>,
}

#[derive(Default)]
pub struct State {
    /// every table as given, by name
    pub tables: HashMap<String, Vec<u8>>,
    pub species: Species,
    pub voleq: HashMap<(String, String, String), VolEq>,
    pub co2: BTreeMap<i64, f64>,
    /// L4 -> [var][year][month]
    pub climate: HashMap<String, Vec<f64>>,
    /// loaded parameter sets by id (the worker's CACHE)
    pub params: HashMap<String, Rc<ParamSet>>,
    pub trans: Option<Translation>,
    /// inventory plots by PLOT.CN, and the TreeMap donors (CN -> donor CN)
    pub plots: HashMap<String, PlotRec>,
    pub donors: HashMap<String, String>,
}

/// The HBAD v1 translation of one species (Julia `SpPrior`, the fields the translation reads)
#[derive(Clone, Copy, Debug)]
pub struct Prior { pub t: [f64; 6], pub mq_a: f64, pub mq_b: f64, pub hc_a: f64, pub hc_b: f64, pub hc_c: f64 }

/// results/hbad translation_coefs.csv (models tpa_<v_tpa>, mq, hcr) and species_group.csv
#[derive(Debug, Default)]
pub struct Translation { pub tpa_model: String, pub coefs: HashMap<String, HashMap<String, HashMap<String, f64>>>, pub group: HashMap<String, String> }

const TPA_TERMS: [&str; 6] = ["1", "x1", "x2", "x1sq", "x1x2", "x2sq"];
impl Translation {
    /// Julia `load_priors([name])` (its translation part): the species' own row, else its group's (`_S` / `_H`), else `_ALL`
    pub fn prior(&self, name: &str) -> Result<Prior, String> {
        let grp = if let Some(r) = name.strip_prefix('_') {
            if r.starts_with('S') { "S".to_string() } else if r.starts_with('H') { "H".to_string() } else if let Some(n) = r.strip_prefix("GRP_") {
                let d: String = n.chars().take_while(|c| c.is_ascii_digit()).collect();
                match d.parse::<i64>() { Ok(g) => (if g <= 24 { "S" } else { "H" }).to_string(), Err(_) => "ALL".to_string() }
            } else { "ALL".to_string() }
        } else { self.group.get(name).cloned().unwrap_or_else(|| "H".into()) };
        let ck = if self.coefs.contains_key(name) { name.to_string() } else if self.coefs.contains_key(&format!("_{grp}")) { format!("_{grp}") } else { "_ALL".to_string() };
        let c = self.coefs.get(&ck).ok_or(format!("KeyError: key \"{ck}\" not found"))?;
        let m = |k: &str| c.get(k).ok_or(format!("KeyError: key \"{k}\" not found"));
        let (tm, mq, hc) = (m(&self.tpa_model)?, m("mq")?, m("hcr")?);
        for t in tm.keys() {
            if !(TPA_TERMS.contains(&t.as_str()) || t == "n" || t == "sigma") { return Err(format!("HBAD: unsupported TPA regression term '{t}' in {} (no SI/planted in the plugin)", self.tpa_model)); }
        }
        let v = |d: &HashMap<String, f64>, k: &str| d.get(k).copied().ok_or(format!("KeyError: key \"{k}\" not found"));
        let mut t = [0.0; 6]; for (i, k) in TPA_TERMS.iter().enumerate() { t[i] = tm.get(*k).copied().unwrap_or(0.0); }
        Ok(Prior { t, mq_a: v(mq, "a")?, mq_b: v(mq, "b")?, hc_a: v(hc, "a")?, hc_b: v(hc, "b")?, hc_c: v(hc, "c")? })
    }
}

/// One inventory plot (Julia `load_scenario_plots` of one CN, plus what `bau_records` and the PnET plot soils give for it)
#[derive(Clone, Debug)]
pub struct PlotRec {
    pub key: String, pub status: String, pub measdate: String, pub year: i64, pub l3: String, pub l4: String, pub siteclcd: i64, pub lat: f64, pub lon: f64,
    pub soil: Option<[f64; 4]>, pub cohorts: Vec<(String, i64, f64)>, pub record: Option<crate::types::UnitRecord>,
}

impl State {
    pub fn load(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        match name {
            "volume_eqs.csv" => self.voleq = parse_voleq(bytes)?,
            "co2.csv" => self.co2 = parse_co2(bytes)?,
            "species.json" => self.species = parse_species(bytes)?,
            "hbad_translation.json" => self.trans = Some(parse_translation(bytes)?),
            _ if name.starts_with("plots/") => parse_plots(self, name, bytes)?,
            _ if name.starts_with("climate/") => {
                if bytes.len() != 3 * CLIM_NY * 12 * 8 { return Err(format!("{name}: {} bytes, not 3 x {CLIM_NY} x 12 numbers", bytes.len())); }
                let v = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect();
                self.climate.insert(name["climate/".len()..].to_string(), v);
            }
            _ => {}
        }
        self.tables.insert(name.to_string(), bytes.to_vec());
        Ok(())
    }
    /// Julia `_species_codes(scen)[uppercase(s)]`, 0 when unknown
    pub fn code_of(&self, sym: &str) -> i64 { self.species.codes.get(&sym.to_uppercase()).copied().unwrap_or(0) }
    /// Julia `_gen_grp(scen, sym) == "S"`
    pub fn is_softwood(&self, sym: &str) -> bool {
        if sym.starts_with("_S") { return true; }
        if sym.starts_with('_') { return false; }
        self.species.softwood.contains(&sym.to_uppercase())
    }
    /// Julia `_gen_mass_lb(sym, dq)`: mean tree dry mass (lb) at QMD dq (cm), HBAD v1 allometry (`load_priors` key resolution for a symbol not in the table)
    pub fn mass_lb(&self, sym: &str, dq: f64) -> f64 {
        let (a, b) = self.mass_ab(sym);
        (a + b * (dq / 2.54).ln()).exp()
    }
    pub fn mass_ab(&self, sym: &str) -> (f64, f64) {
        if let Some(&ab) = self.species.mass.get(sym) { return ab; }
        // HBADPlugin.species_group + resolve_key: own key, else "_" * group, else "_ALL" (unknown plain symbols are hardwoods)
        let grp = if let Some(r) = sym.strip_prefix('_') {
            if r.starts_with('S') { "S" } else if r.starts_with('H') { "H" } else if let Some(n) = r.strip_prefix("GRP_") {
                let d: String = n.chars().take_while(|c| c.is_ascii_digit()).collect();
                match d.parse::<i64>() { Ok(g) => if g <= 24 { "S" } else { "H" }, Err(_) => "ALL" }
            } else { "ALL" }
        } else { "H" };
        self.species.mass.get(&format!("_{grp}")).or_else(|| self.species.mass.get("_ALL")).copied().unwrap_or((f64::NAN, f64::NAN))
    }
    /// one month of a loaded L4's climate (var 0 tmin, 1 tmax, 2 ppt)
    #[inline]
    pub fn clim(c: &[f64], var: usize, year: i64, month: usize) -> f64 { c[(var * CLIM_NY + (year - CLIM_Y0) as usize) * 12 + month] }
}

/// Split one CSV line (double quotes allowed).
pub fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new(); let mut cur = String::new(); let mut q = false; let mut it = line.chars().peekable();
    while let Some(ch) = it.next() {
        match ch {
            '"' if q && it.peek() == Some(&'"') => { cur.push('"'); it.next(); }
            '"' => q = !q,
            ',' if !q => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

fn text(bytes: &[u8], what: &str) -> Result<String, String> { String::from_utf8(bytes.to_vec()).map_err(|_| format!("{what}: not UTF-8 text")) }

/// Julia `_voleq_table` (missing min_dbh / sq_a / sq_c = NaN)
fn parse_voleq(bytes: &[u8]) -> Result<HashMap<(String, String, String), VolEq>, String> {
    let t = text(bytes, "volume_eqs.csv")?; let mut lines = t.lines();
    let head = csv_fields(lines.next().ok_or("volume_eqs.csv is empty")?);
    let col = |n: &str| head.iter().position(|h| h.trim() == n).ok_or(format!("volume_eqs.csv has no column {n}"));
    let (cm, cl, ck) = (col("model")?, col("level")?, col("key")?);
    let cs = [col("b0")?, col("b1")?, col("b2")?, col("cf")?, col("min_dbh")?, col("sq_a")?, col("sq_c")?];
    let mut d = HashMap::new();
    for l in lines {
        if l.trim().is_empty() { continue; }
        let f = csv_fields(l);
        let num = |i: usize, opt: bool| -> Result<f64, String> {
            let s = f.get(i).map(|s| s.trim()).unwrap_or("");
            if s.is_empty() || s == "NA" { if opt { Ok(f64::NAN) } else { Err(format!("volume_eqs.csv: an empty value in {l}")) } } else { s.parse::<f64>().map_err(|_| format!("volume_eqs.csv: '{s}' is no number")) }
        };
        let e = VolEq { b0: num(cs[0], false)?, b1: num(cs[1], false)?, b2: num(cs[2], false)?, cf: num(cs[3], false)?, min_dbh: num(cs[4], true)?, sq_a: num(cs[5], true)?, sq_c: num(cs[6], true)? };
        let g = |i: usize| f.get(i).cloned().unwrap_or_default();
        d.insert((g(cm), g(cl), g(ck)), e);
    }
    Ok(d)
}

/// Julia `_co2_observed`: first column the year, second the ppm
fn parse_co2(bytes: &[u8]) -> Result<BTreeMap<i64, f64>, String> {
    let t = text(bytes, "co2.csv")?; let mut d = BTreeMap::new();
    for l in t.lines().skip(1) {
        if l.trim().is_empty() { continue; }
        let f = csv_fields(l);
        if f.len() < 2 { return Err(format!("co2.csv: line '{l}' has no two columns")); }
        let y = f[0].trim().parse::<f64>().map_err(|_| format!("co2.csv: '{}' is no year", f[0]))?;
        let v = f[1].trim().parse::<f64>().map_err(|_| format!("co2.csv: '{}' is no number", f[1]))?;
        d.insert(y as i64, v);
    }
    Ok(d)
}

fn parse_species(bytes: &[u8]) -> Result<Species, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("species.json: {e}"))?;
    let mut s = Species::default();
    if let Some(o) = v["codes"].as_object() { for (k, c) in o { s.codes.insert(k.clone(), c.as_f64().ok_or("species.json: a code is no number")? as i64); } }
    if let Some(a) = v["softwood"].as_array() { for x in a { if let Some(t) = x.as_str() { s.softwood.insert(t.to_string()); } } }
    if let Some(o) = v["mass"].as_object() {
        for (k, ab) in o {
            let a = ab[0].as_f64().ok_or("species.json: a mass row is no pair of numbers")?; let b = ab[1].as_f64().ok_or("species.json: a mass row is no pair of numbers")?;
            s.mass.insert(k.clone(), (a, b));
        }
    }
    if let Some(o) = v["spgrp"].as_object() {
        for (k, g) in o { if let (Ok(c), Some(g)) = (k.parse::<i64>(), g.as_f64()) { s.spgrp.insert(c, g as i64); } }
    }
    Ok(s)
}

fn parse_translation(bytes: &[u8]) -> Result<Translation, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("hbad_translation.json: {e}"))?;
    let mut t = Translation { tpa_model: format!("tpa_{}", v["v_tpa"].as_str().ok_or("hbad_translation.json: no v_tpa")?), ..Default::default() };
    for (k, ms) in v["coefs"].as_object().ok_or("hbad_translation.json: no coefs")? {
        let mut d = HashMap::new();
        for (m, terms) in ms.as_object().ok_or("hbad_translation.json: a key's models are no object")? {
            let mut e = HashMap::new();
            for (term, x) in terms.as_object().ok_or("hbad_translation.json: a model's terms are no object")? { e.insert(term.clone(), x.as_f64().unwrap_or(f64::NAN)); }
            d.insert(m.clone(), e);
        }
        t.coefs.insert(k.clone(), d);
    }
    if let Some(g) = v["group"].as_object() { for (k, x) in g { if let Some(s) = x.as_str() { t.group.insert(k.clone(), s.to_string()); } } }
    Ok(t)
}

/// a number or null (NaN)
fn fnull(v: &Value) -> f64 { v.as_f64().unwrap_or(f64::NAN) }

/// a part of the inventory plots (docs/WASM_ENGINES.md "Tables"): {"format": 1, "plots": {cn: record}, "donors": {cn: donor cn}}
fn parse_plots(st: &mut State, name: &str, bytes: &[u8]) -> Result<(), String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("{name}: {e}"))?;
    if v["format"].as_i64() != Some(1) { return Err(format!("{name}: not a plot table of format 1")); }
    let bad = |what: &str| format!("{name}: {what}");
    for (cn, r) in v["plots"].as_object().ok_or(bad("no plots"))? {
        let s = |k: &str| r[k].as_str().map(|x| x.to_string()).ok_or(bad(&format!("plot {cn} has no {k}")));
        let measdate = s("measdate")?;
        let year = measdate.get(0..4).and_then(|y| y.parse::<i64>().ok()).ok_or(bad(&format!("plot {cn}: measdate {measdate}")))?;
        let soil = match &r["soil"] { Value::Array(a) if a.len() == 4 => Some([fnull(&a[0]), fnull(&a[1]), fnull(&a[2]), fnull(&a[3])]), _ => None };
        let mut cohorts = Vec::new();
        for c in r["cohorts"].as_array().ok_or(bad(&format!("plot {cn} has no cohorts")))? {
            let sym = c[0].as_str().ok_or(bad(&format!("plot {cn}: a cohort without a species")))?.to_string();
            cohorts.push((sym, c[1].as_i64().ok_or(bad(&format!("plot {cn}: a cohort's age is no whole number")))?, fnull(&c[2])));
        }
        let record = match &r["record"] {
            Value::Object(o) => {
                let g = |k: &str| o.get(k).cloned().unwrap_or(Value::Null);
                Some(crate::types::UnitRecord { stand_age: fnull(&g("stand_age")), planted: g("planted").as_bool().unwrap_or(false),
                    forest_type: g("forest_type").as_str().unwrap_or("unknown").to_string(), cut_before: g("cut_before").as_bool().unwrap_or(false),
                    disturbed_before: g("disturbed_before").as_bool().unwrap_or(false), owner: g("owner").as_str().unwrap_or("unknown").to_string(),
                    reserved: g("reserved").as_bool().unwrap_or(false), lat: fnull(&g("lat")), lon: fnull(&g("lon")) })
            }
            _ => None,
        };
        st.plots.insert(cn.clone(), PlotRec { key: s("key")?, status: s("status")?, measdate, year, l3: s("l3")?, l4: s("l4")?, siteclcd: r["siteclcd"].as_i64().unwrap_or(0),
            lat: fnull(&r["lat"]), lon: fnull(&r["lon"]), soil, cohorts, record });
    }
    if let Some(d) = v["donors"].as_object() { for (k, x) in d { if let Some(s) = x.as_str() { st.donors.insert(k.clone(), s.to_string()); } } }
    Ok(())
}
