//! The engine's tables, given once by the page (`pan_load(name, bytes)`); the engine reads no file. Names (docs/WASM_ENGINES.md):
//!   volume_eqs.csv   data/volume_eqs_r4.csv (Julia `_voleq_table`)
//!   co2.csv          observed annual CO2, `year,co2_ppm` (Julia `_co2_observed`)
//!   species.json     {"codes": {symbol: SPCD}, "softwood": [symbols], "mass": {symbol: [mq_a, mq_b]}, "spgrp": {SPCD: E_SPGRPCD}}
//!                    = FIADB REF_SPECIES (`_species_codes`, `_gen_grp`, `_spgrp_codes`) and the HBAD v1 mass allometry (`_gen_mass_lb`)
//!   climate/<L4>     f64 little endian [tmin, tmax, ppt][year 1895..2150][month 1..12], NaN where none (observed to 2024, forecast after)
//!   params/<file>    a parameter set's YAML (the worker's defaults, `PARAMS_DIR`)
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
}

impl State {
    pub fn load(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        match name {
            "volume_eqs.csv" => self.voleq = parse_voleq(bytes)?,
            "co2.csv" => self.co2 = parse_co2(bytes)?,
            "species.json" => self.species = parse_species(bytes)?,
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
