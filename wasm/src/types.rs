//! What the parts of the engine share. (Owner: the HBAD4P part; the harvest part reads it.)
use serde_json::{json, Map, Value};

pub type Obj = Map<String, Value>;

pub const HA_PER_AC: f64 = 0.40468564224;
pub const M2HA_TO_FT2AC: f64 = 4.356;
pub const M3HA_TO_FT3AC: f64 = 14.2913;
pub const ROOT_FRAC: f64 = 0.25;
pub const CARBON: f64 = 0.5;

/// One stand (or plot) of a request. `soil`: volumetric at saturation, 33 kPa, 1500 kPa, and rooting depth in mm (None: no soil known there).
#[derive(Clone, Debug, Default)]
pub struct Plot {
    pub cn: String, pub acres: f64, pub l4: String, pub lon: f64, pub lat: f64, pub site_class: Option<i64>, pub soil: Option<[f64; 4]>,
    pub cohorts: Option<Vec<CohortIn>>, pub stand: Option<String>, pub owner: Option<String>, pub reserved: Option<Value>, pub state: Option<String>,
    pub planted: Option<Value>, pub planted_chance: Option<f64>, pub forest_type: Option<Value>, pub stand_age: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct CohortIn { pub sym: String, pub tph: f64, pub qmd_cm: f64, pub ht_m: f64, pub cr: f64, pub age: f64 }

/// A unit of a run, as the harvest generators need it (Julia: `umeta`).
#[derive(Clone, Debug)]
pub struct UnitMeta {
    pub cn: String, pub key: String, pub l3: String, pub l4: String, pub lon: f64, pub lat: f64, pub site_class: i64, pub map_stand: bool,
    /// an inventory plot's record (Julia `bau_records` of its `veg_cn`; None: a map stand, or no forested condition on record)
    pub rec: Option<UnitRecord>,
}

/// The inventory record of the visit a unit's vegetation comes from (Julia `bau_records`: its largest forested condition)
#[derive(Clone, Debug)]
pub struct UnitRecord { pub stand_age: f64, pub planted: bool, pub forest_type: String, pub cut_before: bool, pub disturbed_before: bool, pub owner: String, pub reserved: bool, pub lat: f64, pub lon: f64 }

/// What the harvest generators may do with the engine's stands while a cycle is managed. Units count from 0.
pub trait Stands {
    /// the prescriptions' columns (Julia `_rx_state` / `_h4_harvest_state(.., :rx)`)
    fn rx_state(&self, u: usize) -> crate::rx::RxState;
    /// the survival model's columns (Julia `_bau_state` / `_h4_harvest_state(.., :bau)`)
    fn bau_state(&self, u: usize) -> crate::bau::BauState;
    /// a removal, as the plan's `harvest` action writes it ({"selection": .., "removal": ..}); the engine counts what is removed
    fn cut(&mut self, u: usize, action: &Obj) -> Result<(), String>;
    /// a planting, as the plan's `plant` action writes it
    fn plant(&mut self, u: usize, action: &Obj, warnings: &mut Vec<String>) -> Result<(), String>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    pub year: i64, pub ba: f64, pub tpa: f64, pub qmd: f64, pub tcuft: f64, pub bdft: f64, pub rem_tcuft: f64, pub rem_bdft: f64,
    pub carbon_total: f64, pub carbon_live_ag: f64, pub carbon_removed: f64, pub agb: f64,
}
/// (species code, lower edge of the 2-inch class) -> (trees an acre, basal area ft2/ac)
pub type Dist = std::collections::BTreeMap<(i64, i64), (f64, f64)>;

#[derive(Clone, Debug, Default)]
pub struct PlotResult { pub status: String, pub message: String, pub metrics: Vec<Metrics>, pub dist: Vec<(i64, Dist)> }

pub struct RunOut {
    pub plots: Vec<(String, PlotResult)>, pub spsym: Vec<(i64, String)>, pub warnings: Vec<String>,
    /// the harvest generator's log (Julia `bau_out`)
    pub bau: Option<Value>,
}

/// The answer of `simulate`, as tools/pan_worker.jl writes it (the species names once for the run, not once a plot).
pub fn answer(ps: &crate::params::ParamSet, r: RunOut) -> Value {
    let mut plots = Map::new();
    for (cn, p) in r.plots {
        let mets: Vec<Value> = p.metrics.iter().map(|m| json!({"year": m.year, "ba": m.ba, "tpa": m.tpa, "qmd": m.qmd, "tcuft": m.tcuft, "bdft": m.bdft,
            "rem_tcuft": m.rem_tcuft, "rem_bdft": m.rem_bdft, "carbon_total": m.carbon_total, "carbon_live_ag": m.carbon_live_ag,
            "carbon_removed": m.carbon_removed, "agb": m.agb})).collect();
        let dist: Map<String, Value> = p.dist.iter().map(|(y, d)| (y.to_string(), d.iter().map(|(k, v)| json!([k.0, k.1, v.0, v.1])).collect())).collect();
        plots.insert(cn, json!({"status": p.status, "message": p.message, "metrics": mets, "dist": dist}));
    }
    let spsym: Map<String, Value> = r.spsym.into_iter().map(|(k, v)| (k.to_string(), Value::from(v))).collect();
    let mut warnings = r.warnings;
    warnings.push(format!("Pan volumes: FIA Region-4 species equations at each cohort's QMD and height (total-stem ft³; board feet International ¼-inch); carbon_total = live above + belowground (roots {}×AG); no dead-wood pools", jl_float(ROOT_FRAC)));
    json!({"plots": plots, "spsym": spsym, "warnings": warnings, "engine_info": {"params_name": ps.name(), "plugin": ps.plugin(), "params_id": ps.id()}, "bau": r.bau})
}

/// A float as Julia's `string(x)` writes it (shortest digits; plain from 1e-4 to below 1e6, else `1.0e6`)
pub fn jl_float(x: f64) -> String {
    if x.is_nan() { return "NaN".into(); }
    if x.is_infinite() { return if x > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let e = format!("{x:e}"); let (m, ex) = e.split_once('e').unwrap_or((&e, "0")); let ex: i32 = ex.parse().unwrap_or(0);
    if (-4..=5).contains(&ex) { let s = format!("{x}"); if s.contains('.') { s } else { s + ".0" } }
    else { format!("{}e{}", if m.contains('.') { m.to_string() } else { format!("{m}.0") }, ex) }
}
/// Julia `round(x; digits=d)` (ties to even)
pub fn jl_round(x: f64, d: i32) -> f64 { let s = 10f64.powi(d); let r = (x * s).round_ties_even() / s; if r.is_finite() { r } else { x } }
