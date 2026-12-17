//! Harvest prescriptions (CONV C34, C35, C39): the rules (src/scenario_rx_rules.jl) and their run (src/scenario_rx.jl): the units' records, one
//! cycle's cuttings, the log. Map stands only: the inventory records (`bau_records`) are not read here.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity, clippy::needless_range_loop)] // (negations as the Julia writes them: a NaN fails the test)
use crate::bau;
use crate::rng::Rng;
use crate::types::{Obj, Plot, Stands, UnitMeta};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

pub const RX_FORMATS: [&str; 2] = ["conv-harvest-rx/3", "conv-harvest-rx/4"];
pub const RX_PARTS: [&str; 3] = ["leading species", "other softwoods", "other hardwoods"];
pub const RX_TAKE_MOST: f64 = 20.0;
pub const RX_SIZES: [f64; 5] = [5.0, 7.0, 9.0, 11.0, 15.0];
pub const RX_SETS: [&str; 2] = ["harvest", "thinning"];
pub const RX_AREAS: [&str; 2] = ["l4", "site_class"];
pub const RX_KINDS: [&str; 4] = ["clearcut", "thinning", "partial", "other cut"];
pub const RX_OWNERS: [&str; 6] = ["family", "corporate", "timber investment", "state and local", "national forest", "other federal"];
pub const RX_UNKNOWN: &str = "unknown";
pub const RX_PRIVATE: [&str; 3] = ["family", "corporate", "timber investment"];
/// the rules' columns, in this order in `RxInputs::cols`
pub const RX_COLUMNS: [&str; 7] = ["stand_age", "ba", "qmd", "height", "softwood_share", "dstrb_years", "cut_years"];
pub const RX_STEP: i64 = 5;
/// HBAD4P+S: the years from a planting to its trees at 1 inch (Julia H4_PLANT_LAG), said in the warning a run starts with
pub const H4_PLANT_LAG: i64 = 4;

// ---- JSON as Julia reads it (JSON3 values; `get(d, k, nothing)`: a null counts as absent) ----

pub(crate) fn g<'a>(v: &'a Value, k: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(k)).filter(|x| !x.is_null())
}
/// Julia `Float64(x)`: a number (a Bool is 0 or 1)
pub(crate) fn num(v: &Value, what: &str) -> Result<f64, String> {
    match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("{what}: {n} is not a number")),
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::Null => Ok(f64::NAN),
        x => Err(format!("{what}: {x} is not a number")),
    }
}
/// Julia `Bool(x)`
pub(crate) fn jbool(v: &Value, what: &str) -> Result<bool, String> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) if n.as_f64() == Some(1.0) => Ok(true),
        Value::Number(n) if n.as_f64() == Some(0.0) => Ok(false),
        x => Err(format!("{what}: {x} is not true or false")),
    }
}
/// Julia `String(x)`
pub(crate) fn jstr(v: &Value, what: &str) -> Result<String, String> {
    v.as_str().map(str::to_string).ok_or_else(|| format!("{what}: {v} is not a text"))
}
/// Julia `string(x)` of a Float64
pub fn jl_f64(x: f64) -> String {
    if x.is_nan() { return "NaN".into(); }
    if x.is_infinite() { return if x > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    let a = x.abs();
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    if !(1e-4..1e6).contains(&a) {
        let s = format!("{x:e}"); // 1.5e-5, 1e6
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let m = if m.contains('.') { m.to_string() } else { format!("{m}.0") };
        return format!("{m}e{e}");
    }
    let s = format!("{x}");
    if s.contains('.') { s } else { format!("{s}.0") }
}
/// Julia's interpolation of a JSON value read by JSON3 (an integer stays one)
pub(crate) fn jl_val(v: &Value) -> String {
    match v {
        Value::Number(n) if n.is_f64() => jl_f64(n.as_f64().unwrap_or(f64::NAN)),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Null => "nothing".into(),
        x => x.to_string(),
    }
}
/// Julia `round(x; digits=d)`: ties to even on x * 10^d
pub fn jl_round(x: f64, digits: i32) -> f64 {
    let s = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12][digits.clamp(0, 12) as usize];
    let y = (x * s).round_ties_even() / s;
    if y.is_finite() { y } else { x }
}
/// Julia `==` on plain JSON (a number and a Bool by value; dicts by their keys)
pub(crate) fn jl_eq(a: &Value, b: &Value) -> bool {
    let n = |v: &Value| match v { Value::Number(x) => x.as_f64(), Value::Bool(x) => Some(if *x { 1.0 } else { 0.0 }), _ => None };
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| jl_eq(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| jl_eq(v, w))),
        _ => matches!((n(a), n(b)), (Some(p), Some(q)) if p == q),
    }
}
fn tuple_str(xs: &[&str]) -> String {
    format!("({})", xs.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(", "))
}
fn obj_iter(v: Option<&Value>) -> Vec<(String, &Value)> {
    match v {
        Some(Value::Object(o)) => o.iter().map(|(k, x)| (k.clone(), x)).collect(),
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, x)| ((i + 1).to_string(), x)).collect(),
        _ => vec![],
    }
}
fn arr(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

// ---- the rules ----

#[derive(Clone, Debug)]
pub struct RxRule {
    pub name: String,
    /// column (place in RX_COLUMNS), over (-Inf: no bound), up to (Inf: no bound)
    pub ranges: Vec<(usize, f64, f64)>,
    pub planted: Option<bool>,
    pub type_in: Option<Vec<String>>, pub type_not: Option<Vec<String>>,
    pub state_in: Option<Vec<String>>, pub state_not: Option<Vec<String>>,
    pub rate: [f64; 4], pub share: [f64; 4], pub from: [String; 4],
    /// per kind, [part][size class]
    pub take: [Option<Vec<Vec<f64>>>; 4],
    pub edited: bool,
}
#[derive(Clone, Debug)]
pub struct RxPlanting { pub share: f64, pub species: Vec<(i64, f64)> }
#[derive(Clone, Debug)]
pub struct RxSet { pub name: String, pub kinds: [bool; 4], pub rules: Vec<RxRule>, pub areas: Vec<(String, HashMap<String, f64>)>, pub edited: bool }
#[derive(Clone, Debug)]
pub struct RxModel {
    pub classes: BTreeMap<String, Vec<RxSet>>,
    pub planting: BTreeMap<String, BTreeMap<String, RxPlanting>>,
    pub trees_per_acre: f64, pub survival_percent: f64, pub none_years: f64, pub sizes: Vec<f64>,
    pub about: Obj,
}
/// A stand as the rules read it: the RX_COLUMNS, planted, forest type, State.
#[derive(Clone, Debug)]
pub struct RxInputs { pub cols: [f64; 7], pub planted: bool, pub forest_type: String, pub state: String }

/// Julia `_rx_take`: a removal's table [part][size class]; None where it has none.
pub fn rx_take(m: Option<&Value>, at: &str, nsize: usize) -> Result<Option<Vec<Vec<f64>>>, String> {
    let Some(t) = m.and_then(|m| g(m, "take")) else { return Ok(None) };
    let keys: Vec<String> = obj_iter(Some(t)).into_iter().map(|(k, _)| k).collect();
    let mut ks = keys.clone(); ks.sort(); ks.dedup();
    let mut want: Vec<String> = RX_PARTS.iter().map(|s| s.to_string()).collect(); want.sort();
    if ks != want {
        return Err(format!("{at}: the table of which trees are taken has the parts {}; it takes {}", ks.join(", "), RX_PARTS.join(", ")));
    }
    let mut out = vec![vec![0.0; nsize]; 3];
    for (a, p) in RX_PARTS.iter().enumerate() {
        let v = arr(t.get(p));
        if v.len() != nsize { return Err(format!("{at}: the table's row '{p}' has {} numbers for {nsize} size classes", v.len())); }
        for b in 0..nsize {
            let x = num(&v[b], at)?;
            if !(0.0..=RX_TAKE_MOST).contains(&x) {
                return Err(format!("{at}: the table's '{p}', size class {}, is not a number from 0 to {}", b + 1, jl_f64(RX_TAKE_MOST)));
            }
            out[a][b] = x;
        }
    }
    if !out.iter().flatten().any(|&x| x > 0.0) { return Err(format!("{at}: the table of which trees are taken is 0 everywhere")); }
    Ok(Some(out))
}

/// Julia `rx_fill`: the share taken of each item, min(1, L x weight) for the one L at which sum(share x metric) = target.
pub fn rx_fill(metric: &[f64], weight: &[f64], target: f64) -> Result<Vec<f64>, String> {
    let n = metric.len();
    if n != weight.len() { return Err(format!("rx_fill: {n} metrics and {} weights", weight.len())); }
    if !metric.iter().all(|&x| x >= 0.0) { return Err("rx_fill: a negative metric".into()); }
    let tot: f64 = metric.iter().sum();
    if target <= 0.0 || tot <= 0.0 { return Ok(vec![0.0; n]); }
    if target >= tot { return Ok(vec![1.0; n]); }
    let w: Vec<f64> = weight.iter().map(|&x| x.max(1e-6)).collect();
    let (mut lo, mut hi) = (0.0, 1.0 / w.iter().cloned().fold(f64::INFINITY, f64::min));
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let s = (0..n).fold(0.0, |s, k| s + (mid * w[k]).min(1.0) * metric[k]);
        if s < target { lo = mid } else { hi = mid }
    }
    Ok(w.iter().map(|&x| (hi * x).min(1.0)).collect())
}

/// Julia `rx_table_weights`: each cohort's weight under a removal table `take` [part][size class] with the classes' lower `edges` (in).
pub fn rx_table_weights(species: &[String], soft: &[bool], dbh_in: &[f64], metric: &[f64], edges: &[f64], take: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let n = species.len();
    if !(n == soft.len() && n == dbh_in.len() && n == metric.len()) { return Err("rx_table_weights: the cohorts' vectors differ in length".into()); }
    if take.len() != RX_PARTS.len() || take.iter().any(|r| r.len() != edges.len()) {
        return Err(format!("rx_table_weights: a table of ({}, {}) for {} parts and {} size classes", take.len(), take.first().map_or(0, Vec::len), RX_PARTS.len(), edges.len()));
    }
    let mut by: BTreeMap<&str, f64> = BTreeMap::new();
    for k in 0..n {
        if !species[k].starts_with('_') { *by.entry(species[k].as_str()).or_insert(0.0) += metric[k]; }
    }
    // the most of the metric, the first by name on a tie
    let mut lead = "";
    let mut best = f64::NEG_INFINITY;
    for (s, &v) in &by { if lead.is_empty() || v > best { lead = s; best = v; } }
    Ok((0..n).map(|k| {
        let p = if !lead.is_empty() && species[k] == lead { 0 } else if soft[k] { 1 } else { 2 };
        let c = edges.iter().take_while(|&&e| e <= dbh_in[k]).count().max(1); // searchsortedlast
        take[p][c - 1]
    }).collect())
}

/// Julia `_rx_rule`.
fn rx_rule(r: &Value, at: &str, types: Option<&Vec<String>>, nsize: usize) -> Result<RxRule, String> {
    let empty = Value::Object(Map::new());
    let cond = g(r, "if").unwrap_or(&empty);
    let mut ranges = vec![]; let mut planted = None; let mut ft = &empty; let mut st = &empty;
    for (k, c) in obj_iter(Some(cond)) {
        if k == "planted" { planted = Some(jbool(c, at)?) }
        else if k == "forest_type" { ft = c }
        else if k == "state" { st = c }
        else if let Some(i) = RX_COLUMNS.iter().position(|x| *x == k) {
            let lo = g(c, "over").map(|x| num(x, at)).transpose()?.unwrap_or(f64::NEG_INFINITY);
            let hi = g(c, "up_to").map(|x| num(x, at)).transpose()?.unwrap_or(f64::INFINITY);
            ranges.push((i, lo, hi));
            if !(lo < hi) { return Err(format!("{at}: the condition on {k} leaves no stand (over {}, up to {})", jl_f64(lo), jl_f64(hi))); }
        } else {
            return Err(format!("{at}: '{k}' is not a condition a rule can read ({}, planted, forest_type, state)", RX_COLUMNS.join(", ")));
        }
    }
    for (what, c) in [("forest_type", ft), ("state", st)] {
        if c.as_object().is_some_and(|o| o.is_empty()) { continue; }
        let names = arr(g(c, "in").or_else(|| g(c, "not_in")));
        if names.is_empty() { return Err(format!("{at}: the condition on {what} names nothing (in / not_in with one name at least)")); }
        if let (true, Some(types)) = (what == "forest_type", types) {
            for x in names {
                let x = jl_val(x);
                if !(types.contains(&x) || x == "unknown") { return Err(format!("{at}: '{x}' is not a forest-type group of the rules file")); }
            }
        }
    }
    let list = |c: &Value, k: &str| -> Result<Option<Vec<String>>, String> {
        g(c, k).map(|v| arr(Some(v)).iter().map(|x| jstr(x, at)).collect()).transpose()
    };
    let rates = g(r, "cut_a_year_pct").unwrap_or(&empty); let rem = g(r, "removal").unwrap_or(&empty);
    let mut rate = [0.0; 4];
    for j in 0..4 { rate[j] = g(rates, RX_KINDS[j]).map(|x| num(x, at)).transpose()?.unwrap_or(0.0); }
    if !rate.iter().all(|x| (0.0..=100.0).contains(x)) { return Err(format!("{at}: a yearly rate is not between 0 and 100 per cent")); }
    let one = |m: Option<&Value>| -> Result<(f64, String), String> {
        Ok(match m { None => (f64::NAN, "across".into()), Some(m) => (g(m, "share_of_basal_area").map(|x| num(x, at)).transpose()?.unwrap_or(f64::NAN),
            g(m, "from").map(|x| jstr(x, at)).transpose()?.unwrap_or_else(|| "across".into())) })
    };
    let mut share = [0.0; 4]; let mut from: [String; 4] = Default::default();
    for j in 0..4 { let (a, b) = one(g(rem, RX_KINDS[j]))?; share[j] = a; from[j] = b; }
    for j in 0..4 {
        if !(share[j].is_nan() || (0.0..=1.0).contains(&share[j])) { return Err(format!("{at}: the share removed by a {} is not between 0 and 1", RX_KINDS[j])); }
        if !["below", "across", "above"].contains(&from[j].as_str()) { return Err(format!("{at}: a {} removes from '{}': below, across or above", RX_KINDS[j], from[j])); }
        if j > 0 && rate[j] > 0.0 && share[j].is_nan() { return Err(format!("{at}: {} has a rate and no share to remove", RX_KINDS[j])); }
    }
    let mut take: [Option<Vec<Vec<f64>>>; 4] = Default::default();
    for j in 0..4 { take[j] = rx_take(g(rem, RX_KINDS[j]), &format!("{at}, {}", RX_KINDS[j]), nsize)?; }
    // the fitted copy: the same conditions, rates and removals (short-circuit as Julia's &&: a fitted table is read only as far as needed)
    let same = match g(r, "fitted") {
        None => false,
        Some(f) => {
            let mut ok = g(f, "if").is_some_and(|x| jl_eq(x, cond));
            if ok {
                let fr = g(f, "cut_a_year_pct").unwrap_or(&empty);
                for j in 0..4 {
                    let a = g(fr, RX_KINDS[j]).map(|x| num(x, at)).transpose()?.unwrap_or(0.0);
                    if !(a == rate[j] || (a - rate[j]).abs() <= 1e-9) { ok = false; break; }
                }
            }
            if ok {
                let fm = g(f, "removal").unwrap_or(&empty);
                for j in 0..4 {
                    let m = g(fm, RX_KINDS[j]);
                    let (a, fr) = one(m)?;
                    let t0 = rx_take(m, &format!("{at}, the fitted {}", RX_KINDS[j]), nsize)?;
                    let sh = (a.is_nan() && share[j].is_nan()) || a == share[j] || (a - share[j]).abs() <= 1e-9;
                    let tk = match (&t0, &take[j]) {
                        (None, None) => true,
                        (Some(x), Some(y)) => x.iter().flatten().zip(y.iter().flatten()).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt() <= 1e-9,
                        _ => false,
                    };
                    if !(sh && fr == from[j] && tk) { ok = false; break; }
                }
            }
            ok
        }
    };
    let name = match g(r, "name") { Some(x) => jstr(x, at)?, None => at.to_string() };
    Ok(RxRule { name, ranges, planted, type_in: list(ft, "in")?, type_not: list(ft, "not_in")?, state_in: list(st, "in")?, state_not: list(st, "not_in")?,
                rate, share, from, take, edited: !same })
}

fn areas_of(st: &Value) -> Result<Vec<(String, HashMap<String, f64>)>, String> {
    obj_iter(g(st, "areas")).into_iter().map(|(a, t)| Ok((a, obj_iter(Some(t)).into_iter().map(|(k, v)| Ok((k, num(v, "areas")?))).collect::<Result<_, String>>()?))).collect()
}

/// Julia `_rx_sets`: a class's lists.
fn rx_sets(c: &Value, o: &str, types: Option<&Vec<String>>, nsize: usize) -> Result<Vec<RxSet>, String> {
    let Some(sets) = c.get("sets") else {
        let rules = arr(g(c, "rules")).iter().enumerate().map(|(i, r)| rx_rule(r, &format!("{o}, rule {}", i + 1), types, nsize)).collect::<Result<_, _>>()?;
        return Ok(vec![RxSet { name: "all".into(), kinds: [true; 4], rules, areas: areas_of(c)?, edited: false }]);
    };
    for (sn, _) in obj_iter(Some(sets)) {
        if !RX_SETS.contains(&sn.as_str()) { return Err(format!("harvest prescriptions: {o} has a list '{sn}' ({})", RX_SETS.join(", "))); }
    }
    let mut out = vec![];
    for sn in RX_SETS {
        let Some(st) = g(sets, sn) else { continue };
        let kn: Vec<String> = arr(g(st, "kinds")).iter().map(jl_val).collect();
        let kinds = [0, 1, 2, 3].map(|j| kn.iter().any(|k| k == RX_KINDS[j]));
        if !kinds.iter().any(|&x| x) { return Err(format!("harvest prescriptions: {o}, the list {sn} cuts no kind")); }
        let rules: Vec<RxRule> = arr(g(st, "rules")).iter().enumerate().map(|(i, r)| rx_rule(r, &format!("{o}, {sn}, rule {}", i + 1), types, nsize)).collect::<Result<_, _>>()?;
        for r in &rules {
            for j in 0..4 {
                if !(kinds[j] || r.rate[j] == 0.0) { return Err(format!("harvest prescriptions: {o}, rule {} of the list {sn} has a rate for {}, a kind of another list", r.name, RX_KINDS[j])); }
            }
        }
        let ar = areas_of(st)?;
        for (a, t) in &ar {
            if !RX_AREAS.contains(&a.as_str()) { return Err(format!("harvest prescriptions: {o}, {sn}: '{a}' is not an area a list can have a factor by ({})", RX_AREAS.join(", "))); }
            if !t.values().all(|v| v.is_finite() && *v >= 0.0) { return Err(format!("harvest prescriptions: {o}, {sn}: a factor by {a} is not a number of 0 or more")); }
        }
        let f = g(st, "fitted").and_then(|f| g(f, "areas"));
        let same = match f {
            None => false,
            Some(f) => {
                let fa = obj_iter(Some(f));
                fa.len() == ar.len() && ar.iter().all(|(a, t)| match fa.iter().find(|(k, _)| k == a) {
                    None => false,
                    Some((_, ft)) => { let fk = obj_iter(Some(ft)); fk.len() == t.len() && t.iter().all(|(k, v)| fk.iter().any(|(k2, x)| k2 == k && x.as_f64().is_some_and(|x| x == *v || (x - v).abs() <= 1e-9))) }
                })
            }
        };
        let edited = !same && !(f.is_none() && ar.is_empty());
        out.push(RxSet { name: sn.into(), kinds, rules, areas: ar, edited });
    }
    for j in 0..4 {
        if out.iter().filter(|s| s.kinds[j]).count() > 1 { return Err(format!("harvest prescriptions: {o} has two lists that cut {}", RX_KINDS[j])); }
    }
    Ok(out)
}

fn rx_names(c: &Value) -> Vec<String> {
    let nm = |r: &Value| g(r, "name").map(jl_val).unwrap_or_default();
    match c.get("sets") {
        Some(s) => RX_SETS.iter().filter_map(|sn| g(s, sn)).flat_map(|st| arr(g(st, "rules")).iter().map(nm)).collect(),
        None => arr(g(c, "rules")).iter().map(nm).collect(),
    }
}
type PlanCmp = BTreeMap<String, Option<(f64, BTreeMap<String, f64>)>>;
fn plan_of(x: &Value) -> Result<PlanCmp, String> {
    let mut out = BTreeMap::new();
    for (k, v) in obj_iter(x.get("planting")) {
        if k == "all" { continue; }
        out.insert(k, if v.is_null() { None } else {
            let sh = num(v.get("share_planted").ok_or("harvest prescriptions: a planting step without share_planted")?, "share_planted")?;
            Some((sh, obj_iter(g(v, "species")).into_iter().map(|(a, b)| Ok((a, num(b, "species")?))).collect::<Result<_, String>>()?))
        });
    }
    Ok(out)
}

/// Julia `rx_parse`: the rules of a file's content `j`; `classes`: a run's own owner classes in place of the file's.
pub fn rx_parse(j: &Value, classes: Option<&Value>) -> Result<RxModel, String> {
    let fmt = g(j, "format").map(jl_val).unwrap_or_default();
    if !RX_FORMATS.contains(&fmt.as_str()) { return Err(format!("harvest prescriptions: format '{fmt}' is not one of {}", RX_FORMATS.join(", "))); }
    let sizes: Vec<f64> = match g(j, "removal_sizes") {
        Some(r) => arr(g(r, "lower_edges_in")).iter().map(|x| num(x, "removal_sizes")).collect::<Result<_, _>>()?,
        None => RX_SIZES.to_vec(),
    };
    if !(!sizes.is_empty() && sizes.windows(2).all(|w| w[1] > w[0]) && sizes[0] >= 0.0) {
        return Err("harvest prescriptions: the removal tables' size classes (removal_sizes.lower_edges_in) must rise from 0 or more".into());
    }
    let Some(Value::Object(oc0)) = j.get("owner_classes") else { return Err("harvest prescriptions: the file has no owner_classes".into()) };
    let mut oc: Vec<(String, Value)> = oc0.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut given: Vec<String> = vec![]; let mut changed = Map::new();
    let empty = Value::Object(Map::new());
    if let Some(cl) = classes {
        for (o, c) in obj_iter(Some(cl)) {
            if !(RX_OWNERS.contains(&o.as_str()) || o == RX_UNKNOWN) {
                return Err(format!("harvest prescriptions: '{o}' is not an owner class ({}, {RX_UNKNOWN})", RX_OWNERS.join(", ")));
            }
            let f = oc.iter().find(|(k, _)| *k == o).map(|(_, v)| v.clone()).unwrap_or_else(|| empty.clone());
            let mut what: Vec<Value> = vec![];
            if rx_names(c) != rx_names(&f) { what.push("the order or the number of the rules".into()); }
            if plan_of(c)? != plan_of(&f)? { what.push("the planting step".into()); }
            if !what.is_empty() { changed.insert(o.clone(), Value::Array(what)); }
            match oc.iter_mut().find(|(k, _)| *k == o) { Some(e) => e.1 = c.clone(), None => oc.push((o.clone(), c.clone())) }
            given.push(o);
        }
    }
    let types: Option<Vec<String>> = g(j, "forest_types").map(|t| arr(Some(t)).iter().map(jl_val).collect());
    let mut cls = BTreeMap::new(); let mut pl = BTreeMap::new();
    for (o, c) in &oc {
        let sets = rx_sets(c, o, types.as_ref(), sizes.len())?;
        let mut names: Vec<&str> = sets.iter().flat_map(|s| s.rules.iter().map(|r| r.name.as_str())).collect();
        let n0 = names.len(); names.sort(); names.dedup();
        if names.len() != n0 { return Err(format!("harvest prescriptions: two rules of {o} have the same name (the log counts by name)")); }
        let mut po = BTreeMap::new();
        for (before, p) in obj_iter(c.get("planting")) {
            if p.is_null() || before == "all" { continue; }
            let sh = num(p.get("share_planted").ok_or_else(|| format!("harvest prescriptions: {o}, {before}: no share_planted"))?, "share_planted")?;
            if !(0.0..=1.0).contains(&sh) { return Err(format!("harvest prescriptions: {o}, planted share after a clearcut ({before}) is not between 0 and 1")); }
            let mut sp = vec![];
            for (k, v) in obj_iter(g(p, "species")) {
                let code: i64 = k.trim().parse().map_err(|_| format!("harvest prescriptions: {o}, {before}: '{k}' is not a species code"))?;
                let v = num(v, "species")?;
                if code > 0 && v > 0.0 { sp.push((code, v)); }
            }
            sp.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            po.insert(before, RxPlanting { share: sh, species: sp });
        }
        cls.insert(o.clone(), sets); pl.insert(o.clone(), po);
    }
    let d = g(j, "planting_defaults").unwrap_or(&empty);
    let mut nn = vec![];
    for (_, v) in obj_iter(g(j, "columns")) { if let Some(x) = v.get("none_on_record") { nn.push(num(x, "none_on_record")?); } }
    let med = g(j, "years_on_record_without_a_year").unwrap_or(&empty);
    let mut about = Map::new();
    about.insert("format".into(), fmt.into());
    about.insert("region".into(), g(j, "region").map(jl_val).unwrap_or_default().into());
    about.insert("rules".into(), cls.iter().map(|(o, ss)| (o.clone(), Value::from(ss.iter().map(|s: &RxSet| s.rules.len()).sum::<usize>()))).collect::<Map<_, _>>().into());
    about.insert("edited".into(), cls.iter().filter(|(_, ss)| ss.iter().any(|s| s.rules.iter().any(|r| r.edited)))
        .map(|(o, ss)| (o.clone(), json!(ss.iter().flat_map(|s| s.rules.iter().filter(|r| r.edited).map(|r| r.name.clone())).collect::<Vec<_>>()))).collect::<Map<_, _>>().into());
    about.insert("edited_factors".into(), cls.iter().filter(|(_, ss)| ss.iter().any(|s| s.edited))
        .map(|(o, ss)| (o.clone(), json!(ss.iter().filter(|s| s.edited).map(|s| s.name.clone()).collect::<Vec<_>>()))).collect::<Map<_, _>>().into());
    about.insert("classes_given_by_the_run".into(), json!(given));
    about.insert("changed".into(), changed.into());
    let mut grid = Map::new();
    for (k, v) in obj_iter(g(j, "columns")) { if let Some(x) = v.get("grid") { grid.insert(k, json!(num(x, "grid")?)); } }
    about.insert("grid".into(), grid.into());
    about.insert("owner_raster".into(), j.get("owner_raster").cloned().unwrap_or(Value::Null));
    about.insert("years_without_a_year".into(), obj_iter(Some(med)).into_iter().map(|(k, v)| Ok((k, json!(num(v, "years_on_record_without_a_year")?)))).collect::<Result<Map<_, _>, String>>()?.into());
    let dnum = |k: &str, def: f64| -> Result<f64, String> { g(d, k).map(|x| num(x, k)).transpose().map(|x| x.unwrap_or(def)) };
    Ok(RxModel { classes: cls, planting: pl, trees_per_acre: dnum("trees_per_acre", 600.0)?, survival_percent: dnum("survival_percent", 80.0)?,
                 none_years: nn.first().copied().unwrap_or(99.0), sizes, about })
}

/// Julia `rx_meets`
pub fn rx_meets(r: &RxRule, x: &RxInputs) -> bool {
    for &(f, lo, hi) in &r.ranges { let v = x.cols[f]; if !(v > lo && v <= hi) { return false; } }
    if r.planted.is_some_and(|p| p != x.planted) { return false; }
    if r.type_in.as_ref().is_some_and(|t| !t.contains(&x.forest_type)) { return false; }
    if r.type_not.as_ref().is_some_and(|t| t.contains(&x.forest_type)) { return false; }
    if r.state_in.as_ref().is_some_and(|t| !t.contains(&x.state)) { return false; }
    if r.state_not.as_ref().is_some_and(|t| t.contains(&x.state)) { return false; }
    true
}
/// Julia `rx_match`: the first rule met, counted from 1; 0 where none
pub fn rx_match(rules: &[RxRule], x: &RxInputs) -> usize {
    rules.iter().position(|r| rx_meets(r, x)).map_or(0, |i| i + 1)
}
fn older_at(x: &RxInputs, s: i64, none: f64) -> RxInputs {
    let older = |v: f64| if v >= none { v } else { (v + s as f64).min(none - 1.0) };
    let mut xs = x.clone();
    xs.cols[0] = x.cols[0] + s as f64; xs.cols[6] = older(x.cols[6]); xs.cols[5] = older(x.cols[5]);
    xs
}
/// Julia `rx_steps(rules, ...)`: per step the rule met and the step's summed yearly rates by kind (one list)
pub fn rx_steps_rules(rules: &[RxRule], x: &RxInputs, period: i64, mult: f64, none: f64) -> Vec<(usize, [f64; 4])> {
    (0..period.max(0)).step_by(RX_STEP as usize).map(|s| {
        let i = rx_match(rules, &older_at(x, s, none)); let yrs = RX_STEP.min(period - s) as f64;
        (i, if i > 0 { [0, 1, 2, 3].map(|j| mult * rules[i - 1].rate[j] / 100.0 * yrs) } else { [0.0; 4] })
    }).collect()
}
/// Julia `rx_period`: (H by kind, the rule at the start)
pub fn rx_period(rules: &[RxRule], x: &RxInputs, period: i64, mult: f64, none: f64) -> ([f64; 4], usize) {
    let st = rx_steps_rules(rules, x, period, mult, none); let mut h = [0.0; 4];
    for (_, s) in &st { for j in 0..4 { h[j] += s[j]; } }
    (h, st.first().map_or(0, |s| s.0))
}
/// Julia `rx_steps(sets, ...)`: per step the rule met in each list (0 = none) and the step's summed yearly rates by kind, times the lists' factors
pub fn rx_steps(sets: &[RxSet], x: &RxInputs, period: i64, mult: f64, none: f64, fac: &[f64]) -> Vec<(Vec<usize>, [f64; 4])> {
    (0..period.max(0)).step_by(RX_STEP as usize).map(|s| {
        let xs = older_at(x, s, none);
        let idx: Vec<usize> = sets.iter().map(|st| rx_match(&st.rules, &xs)).collect(); let yrs = RX_STEP.min(period - s) as f64;
        let h = [0, 1, 2, 3].map(|j| sets.iter().enumerate().fold(0.0, |acc, (a, st)|
            acc + if st.kinds[j] && idx[a] > 0 { fac[a] * mult * st.rules[idx[a] - 1].rate[j] / 100.0 * yrs } else { 0.0 }));
        (idx, h)
    }).collect()
}
/// Julia `rx_factors`: per list the product of its factors of the stand's areas (l4, site_class; 1 where not in its table)
pub fn rx_factors(sets: &[RxSet], l4: &str, site: &str) -> Vec<f64> {
    sets.iter().map(|st| st.areas.iter().fold(1.0, |p, (a, t)| p * t.get(if a == "l4" { l4 } else if a == "site_class" { site } else { "" }).copied().unwrap_or(1.0))).collect()
}
/// Julia `rx_kind_rule`
pub fn rx_kind_rule<'a>(sets: &'a [RxSet], idx: &[usize], j: usize) -> Option<&'a RxRule> {
    sets.iter().enumerate().find(|(a, st)| st.kinds[j] && idx[*a] > 0).map(|(a, st)| &st.rules[idx[a] - 1])
}
/// Julia `rx_snap`: the stand's values on the rules' grid (ties to even, as Julia's round)
pub fn rx_snap(x: &RxInputs, grid: &Obj) -> RxInputs {
    let mut y = x.clone();
    for (i, k) in RX_COLUMNS.iter().enumerate() {
        let v = x.cols[i];
        if let Some(gv) = grid.get(*k).and_then(Value::as_f64) { if v.is_finite() && gv > 0.0 { y.cols[i] = (v / gv).round_ties_even() * gv; } }
    }
    y
}
/// Julia `rx_draw_step`: (0, 0) = not cut, else (step, kind), both from 1
pub fn rx_draw_step(h: &[[f64; 4]], u1: f64, u2: f64) -> (usize, usize) {
    let total = h.iter().fold(0.0, |a, x| a + (((x[0] + x[1]) + x[2]) + x[3]));
    if !(total > 0.0 && u1 < -(-total).exp_m1()) { return (0, 0); }
    let z = u2 * total; let mut acc = 0.0; let mut last = (0, 0);
    for (s, x) in h.iter().enumerate() {
        for j in 0..4 {
            if !(x[j] > 0.0) { continue; }
            acc += x[j]; last = (s + 1, j + 1);
            if z < acc { return last; }
        }
    }
    last
}
/// Julia `rx_draw`: 0 (not cut) or the kind, from 1
pub fn rx_draw(h: &[f64; 4], u1: f64, u2: f64) -> usize {
    let total = ((h[0] + h[1]) + h[2]) + h[3];
    if !(total > 0.0 && u1 < -(-total).exp_m1()) { return 0; }
    let z = u2 * total; let mut acc = 0.0;
    for j in 0..4 { acc += h[j]; if z < acc { return j + 1; } }
    4
}
/// Julia `rx_planting`: 0 (left to seed in), the FIA code planted, or -1 (planted, but no species the engine knows)
pub fn rx_planting(m: &RxModel, owner: &str, softwood_before: bool, u1: f64, u2: f64, known: &dyn Fn(i64) -> bool) -> i64 {
    let Some(p) = m.planting.get(owner).and_then(|x| x.get(if softwood_before { "softwood before" } else { "hardwood before" })) else { return 0 };
    if u1 >= p.share { return 0; }
    let sp: Vec<&(i64, f64)> = p.species.iter().filter(|s| known(s.0)).collect();
    let Some(lastsp) = sp.last() else { return -1 };
    let z = u2 * sp.iter().fold(0.0, |a, s| a + s.1); let mut acc = 0.0;
    for s in &sp { acc += s.1; if z < acc { return s.0; } }
    lastsp.0
}

// ---- the run (scenario_rx.jl) ----

/// A unit's stand as the rules read it (Julia `_rx_state`; filled by the engine)
#[derive(Clone, Copy, Debug, Default)]
pub struct RxState { pub ba: f64, pub qmd: f64, pub height: f64, pub softwood_share: f64, pub big_ba: f64, pub mean_age: f64 }

#[derive(Clone, Debug)]
pub struct RxUnit {
    pub age: f64, pub since: i64, pub planted: bool, pub forest_type: String, pub state: String, pub owner: String, pub reserved: bool,
    pub cut0: f64, pub dstrb0: f64, pub cut_at: i64, pub l4: String, pub site: String,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RxEvent { pub kind: &'static str, pub share: f64, pub planted: String, pub rule: String }

/// Julia `_rx_areas` (the plot's own `l4` and `site_class` first, else the unit's)
pub fn rx_areas(x: Option<&Plot>, um: &UnitMeta) -> (String, String) {
    // the worker gives every plot an `l4` ("" when the request has none), so a plot of the request never falls back on the unit's own L4 (Julia as is)
    let l4 = match x { Some(p) => p.l4.clone(), None => um.l4.clone() };
    let sc = match x.and_then(|p| p.site_class) { Some(s) => s, None => um.site_class };
    (l4, if sc >= 1 { sc.to_string() } else { String::new() })
}

pub(crate) fn plot_index(plots: &[Plot]) -> HashMap<&str, &Plot> {
    plots.iter().map(|p| (p.cn.as_str(), p)).collect()
}
/// Julia `rx_units` (an inventory plot's record: `UnitMeta::rec`, from the plot table, as `bau_records` reads it)
/// the HBAD4P engine's last words of the generators' warnings ({} = the planting lag)
pub const H4_TAIL: &str = "; with HBAD4P a planted clearcut shows its trees {} years later, at 1 inch";

pub fn rx_units(m: &RxModel, act: &Obj, meta: &[UnitMeta], plots: &[Plot], unit_state: &[RxState], warnings: &mut Vec<String>, seed: i64) -> Result<Vec<RxUnit>, String> {
    let med = m.about.get("years_without_a_year").cloned().unwrap_or(Value::Null);
    let mcut = med.get("cut_years").and_then(Value::as_f64).unwrap_or(3.0); let mdis = med.get("dstrb_years").and_then(Value::as_f64).unwrap_or(2.0);
    let a = Value::Object(act.clone());
    let owner = g(&a, "owner").map(|x| jstr(x, "rx_harvest: owner")).transpose()?.unwrap_or_else(|| "family".into());
    let pclass = g(&a, "private_class").map(|x| jstr(x, "rx_harvest: private_class")).transpose()?.unwrap_or_else(|| "family".into());
    let res = act.get("reserved").cloned().unwrap_or(Value::Bool(false));
    if !(RX_OWNERS.contains(&owner.as_str()) || ["recorded", "map", RX_UNKNOWN].contains(&owner.as_str())) {
        return Err(format!("rx_harvest: owner '{owner}' is not one of {}, '{RX_UNKNOWN}', 'recorded' or 'map'", tuple_str(&RX_OWNERS)));
    }
    if !RX_PRIVATE.contains(&pclass.as_str()) { return Err(format!("rx_harvest: private_class '{pclass}' is not one of {}", tuple_str(&RX_PRIVATE))); }
    let fclass = g(&a, "federal_class").map(|x| jstr(x, "rx_harvest: federal_class")).transpose()?.unwrap_or_else(|| "national forest".into());
    if !["national forest", "other federal"].contains(&fclass.as_str()) { return Err(format!("rx_harvest: federal_class '{fclass}' is not national forest or other federal")); }
    let given = plot_index(plots);
    let (mut none, mut unknown, mut drawn, mut noarea) = (0, 0, 0, 0);
    let mut units = vec![];
    for (u, x_) in meta.iter().enumerate() {
        let r = x_.rec.as_ref(); if r.is_none() { none += 1; }
        let x = given.get(x_.cn.as_str()).copied();
        if bau::drawn_origin(x) { drawn += 1; }
        let mut own = match x.and_then(|p| p.owner.clone()) { Some(o) => o, None => if owner == "recorded" { r.map_or("unknown".into(), |r| r.owner.clone()) } else if owner == "map" { "unknown".into() } else { owner.clone() } };
        if own == "private" { own = pclass.clone(); }
        if own == "federal" { own = fclass.clone(); }
        if !RX_OWNERS.contains(&own.as_str()) { unknown += 1; if m.classes.contains_key(RX_UNKNOWN) { own = RX_UNKNOWN.into(); } }
        let rsv = match x.and_then(|p| p.reserved.as_ref()).filter(|v| !v.is_null()) {
            Some(v) => jbool(v, "a plot's reserved")?,
            None => if res == "recorded" { r.is_some_and(|r| r.reserved) } else { jbool(&res, "rx_harvest: reserved")? },
        };
        let st = match x.and_then(|p| p.state.clone()) { Some(s) => s, None => g(&a, "state").map(|v| jstr(v, "rx_harvest: state")).transpose()?.unwrap_or_else(|| "unknown".into()) };
        let us = unit_state.get(u).ok_or("rx_harvest: a unit without its stand")?;
        let mut age = x.and_then(|p| p.stand_age).unwrap_or(r.map_or(us.mean_age, |r| r.stand_age));
        let pl = bau::unit_planted_rec(x, r, seed)?;
        let ft = match x.and_then(|p| p.forest_type.as_ref()).filter(|v| !v.is_null()) { Some(v) => jstr(v, "a plot's forest_type")?, None => r.map_or("unknown".into(), |r| r.forest_type.clone()) };
        if age.is_nan() && us.ba == 0.0 { age = 0.0; }
        let (l4, site) = rx_areas(x, x_);
        if l4.is_empty() { noarea += 1; }
        units.push(RxUnit { age, since: 0, planted: pl, forest_type: ft, state: st, owner: own, reserved: rsv, cut0: if r.is_some_and(|r| r.cut_before) { mcut } else { m.none_years },
            dstrb0: if r.is_some_and(|r| r.disturbed_before) { mdis } else { m.none_years }, cut_at: -1, l4, site });
    }
    let n = meta.len();
    if none > 0 {
        warnings.push(format!("harvest prescriptions: {none} of {n} units have no inventory record of their stand (age, origin, forest type, earlier cutting); \
their age is the mean age of their trees; unless the caller gives their origin or a chance of it they count as not planted (the rules for planted stands, the most cut, do not reach them) and their forest type is unknown to the rules"));
    }
    if drawn > 0 { warnings.push(format!("harvest prescriptions: the origin (planted or not) of {drawn} of {n} stands is drawn at the start of every run from the chance their source gives (a map stand's chance of being planted)")); }
    if noarea > 0 && m.classes.values().any(|ss| ss.iter().any(|st| st.areas.iter().any(|(a, t)| a == "l4" && !t.is_empty()))) {
        warnings.push(format!("harvest prescriptions: {noarea} of {n} units have no level IV ecoregion on record; the rules' factor by ecoregion is 1 for them"));
    }
    if unknown > 0 {
        warnings.push(format!("harvest prescriptions: {unknown} of {n} units have no owner class the rules know (no owner data, tribal land); {}",
            if m.classes.contains_key(RX_UNKNOWN) { format!("they take the rules of the class '{RX_UNKNOWN}' (every owner together)") } else { format!("they are not cut (the rules' file has no class '{RX_UNKNOWN}')") }));
    }
    Ok(units)
}

/// Julia `_rx_inputs`
pub fn rx_inputs(b: &RxUnit, s: &RxState, t0: i64, none: f64) -> RxInputs {
    let grown = |v: f64| if v >= none { none } else { (v + t0 as f64).min(none - 1.0) };
    RxInputs { cols: [if b.age.is_nan() { f64::NAN } else { b.age + (t0 - b.since) as f64 }, s.ba, s.qmd, s.height, s.softwood_share, grown(b.dstrb0),
                      if b.cut_at >= 0 { ((t0 - b.cut_at) as f64).min(none - 1.0) } else { grown(b.cut0) }],
               planted: b.planted, forest_type: b.forest_type.clone(), state: b.state.clone() }
}

/// What one cycle gave: per unit the event, the summed rates by kind, the rule met in each list at the start (from 1; 0 none).
pub struct RxCycle { pub events: Vec<Option<RxEvent>>, pub h: Vec<[f64; 4]>, pub at: Vec<Vec<usize>> }

fn removal(st: &RxState, share: f64, dir: Value, table: Option<Value>) -> Obj {
    let mut rm = json!({"type": "residual_ba", "value": st.ba - share * st.big_ba, "direction": dir});
    if let (Some(t), Some(o)) = (table, rm.as_object_mut()) { o.insert("table".into(), t); }
    let mut a = Map::new(); a.insert("selection".into(), json!({"dbh_lo": 5.0})); a.insert("removal".into(), rm); a
}
pub(crate) fn clearcut_action() -> Obj { let mut a = Map::new(); a.insert("removal".into(), json!({"type": "clearcut"})); a }
pub(crate) fn plant_action(sym: &str, tpa: f64, surv: f64) -> Obj { json!({"species": sym, "tpa": tpa, "survival": surv}).as_object().cloned().unwrap_or_default() }
/// The table of a removal action as the engine reads it back: (edges, take [part][size class]); None where the action names none.
pub fn removal_table(rm: &Obj) -> Result<Option<(Vec<f64>, Vec<Vec<f64>>)>, String> {
    let Some(t) = rm.get("table").filter(|t| !t.is_null()) else { return Ok(None) };
    let edges = arr(g(t, "edges")).iter().map(|x| num(x, "table edges")).collect::<Result<Vec<_>, _>>()?;
    let take = arr(g(t, "take")).iter().map(|r| arr(Some(r)).iter().map(|x| num(x, "table take")).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?;
    Ok(Some((edges, take)))
}

/// Julia `rx_cycle!`: one cycle of the prescriptions, at elapsed `c * period` years. `known`: FIA code -> the engine's species.
#[allow(clippy::too_many_arguments)]
pub fn rx_cycle(m: &RxModel, units: &mut [RxUnit], stands: &mut dyn Stands, act: &Obj, c: i64, period: i64, seed: i64, groups: &[(String, Vec<usize>)],
                acr: &[f64], known: &HashMap<i64, String>, warnings: &mut Vec<String>) -> Result<RxCycle, String> {
    let mult = act.get("multiplier").filter(|v| !v.is_null()).map(|v| num(v, "rx_harvest: multiplier")).transpose()?.unwrap_or(1.0);
    if !(mult > 0.0) { return Err("rx_harvest: multiplier must be above 0".into()); }
    let t0 = c * period; let n = units.len();
    let mut out = RxCycle { events: vec![None; n], h: vec![[0.0; 4]; n], at: vec![vec![]; n] };
    let empty = Map::new();
    let grid = m.about.get("grid").and_then(Value::as_object).unwrap_or(&empty);
    let nosets: Vec<RxSet> = vec![];
    for (key, us) in groups {
        if us.iter().any(|&u| u >= n || u >= acr.len()) { return Err("rx_harvest: a unit out of range".into()); }
        let ss: Vec<RxState> = us.iter().map(|&u| stands.rx_state(u)).collect();
        let mut steps: Vec<Vec<(Vec<usize>, [f64; 4])>> = vec![]; let mut can = vec![false; us.len()];
        for (a, &u) in us.iter().enumerate() {
            let b = &units[u]; let sets = m.classes.get(&b.owner).unwrap_or(&nosets);
            can[a] = !b.reserved && sets.iter().any(|st| !st.rules.is_empty());
            let st = if can[a] {
                rx_steps(sets, &rx_snap(&rx_inputs(b, &ss[a], t0, m.none_years), grid), period, mult, m.none_years, &rx_factors(sets, &b.l4, &b.site))
            } else { vec![] };
            if can[a] {
                let first = st.first().ok_or("rx_harvest: a cycle of no years")?;
                out.h[u] = [0, 1, 2, 3].map(|j| st.iter().fold(0.0, |s, (_, h)| s + h[j]));
                out.at[u] = first.0.clone();
            }
            steps.push(st);
        }
        if !can.iter().any(|&x| x) { continue; }
        let mut w: Vec<f64> = us.iter().map(|&u| acr[u]).collect();
        let wcan = |w: &[f64]| (0..us.len()).filter(|&a| can[a]).fold(0.0, |s, a| s + w[a]);
        if !(wcan(&w) > 0.0) { w = vec![1.0; us.len()]; }
        let tw = wcan(&w);
        let ns = steps[can.iter().position(|&x| x).unwrap_or(0)].len();
        let hg: Vec<[f64; 4]> = (0..ns).map(|s| [0, 1, 2, 3].map(|j| (0..us.len()).filter(|&a| can[a]).fold(0.0, |acc, a| acc + w[a] * steps[a][s].1[j]) / tw)).collect();
        let mut rng = Rng::keyed(&[&seed.to_string(), &c.to_string(), key, "rx"]);
        let (u1, u2, u3, u4) = (rng.f64(), rng.f64(), rng.f64(), rng.f64());
        let (s, j) = rx_draw_step(&hg, u1, u2);
        if j == 0 { continue; }
        let (s, j) = (s - 1, j - 1);
        // the plot that weighs most in the step and kind drawn (the first of equals)
        let mut la = 0; let mut best = f64::NEG_INFINITY;
        for a in 0..us.len() { let v = if can[a] { w[a] * steps[a][s].1[j] } else { -1.0 }; if v > best { best = v; la = a; } }
        let b1 = units[us[la]].clone();
        let r1 = rx_kind_rule(&m.classes[&b1.owner], &steps[la][s].0, j).ok_or("rx_harvest: the drawn cutting has no rule")?.clone();
        let kind = RX_KINDS[j];
        let soft = (0..us.len()).filter(|&a| can[a]).fold(0.0, |acc, a| acc + w[a] * ss[a].softwood_share) / tw >= 0.5;
        let (mut code, mut sym, mut drawn) = (0i64, String::new(), false);
        for (a, &u) in us.iter().enumerate() {
            if !can[a] { continue; }
            let own = rx_kind_rule(&m.classes[&units[u].owner], &steps[a][s].0, j);
            let r = match own { Some(o) if o.rate[j] > 0.0 => o, _ => &r1 };
            let share = r.share[j];
            if j == 0 {
                if !drawn {
                    code = rx_planting(m, &b1.owner, soft, u3, u4, &|x| known.contains_key(&x));
                    sym = if code > 0 { known.get(&code).cloned().unwrap_or_default() } else { String::new() }; drawn = true;
                    if code == -1 { warnings.push("harvest prescriptions: a clearcut was to be planted, but none of the species the rules plant is in this parameter set; left to seed in".into()); }
                }
                stands.cut(u, &clearcut_action())?;
                let b = &mut units[u];
                if !sym.is_empty() {
                    stands.plant(u, &plant_action(&sym, m.trees_per_acre, m.survival_percent), warnings)?;
                    if let Some(t) = rx_planted_type(code) { b.forest_type = t.into(); }
                }
                b.planted = !sym.is_empty(); b.age = 0.0; b.since = t0; b.cut_at = t0;
                out.events[u] = Some(RxEvent { kind, share: 1.0, planted: sym.clone(), rule: r.name.clone() });
            } else {
                let st = &ss[a];
                if st.big_ba > 0.0 && share > 0.0 {
                    let act = match &r.take[j] {
                        None => removal(st, share, Value::from(if r.from[j] == "across" { "proportional" } else { r.from[j].as_str() }), None),
                        Some(tk) => removal(st, share, "table".into(), Some(json!({"edges": m.sizes, "take": tk}))),
                    };
                    stands.cut(u, &act)?;
                }
                units[u].cut_at = t0;
                out.events[u] = Some(RxEvent { kind, share, planted: String::new(), rule: r.name.clone() });
            }
        }
    }
    Ok(out)
}
/// Julia RX_PLANTED_TYPE
fn rx_planted_type(code: i64) -> Option<&'static str> {
    match code { 131 | 110 => Some("Loblolly / shortleaf pine group"), 111 | 121 => Some("Longleaf / slash pine group"), _ => None }
}

/// Julia `rx_model`: the rules of a run, the file's with the action's own classes (`rules`) in their place.
pub fn rx_model(tables: &crate::data::State, act: &Obj) -> Result<RxModel, String> {
    let b = tables.tables.get("harvest_rx.json").ok_or("the harvest prescriptions are not at harvest_rx.json (PAN_RX_RULES; made by conv/python/harvest_rx.py prescribe)")?;
    let j: Value = serde_json::from_slice(b).map_err(|e| format!("harvest_rx.json: {e}"))?;
    rx_parse(&j, act.get("rules").filter(|v| !v.is_null()))
}

/// One run of the prescriptions (the part of run_scenario_hbad4p that drives them).
pub struct RxRun {
    pub model: RxModel, pub units: Vec<RxUnit>, pub groups: Vec<(String, Vec<usize>)>, known: HashMap<i64, String>,
    start: Vec<Value>, act: Obj,
    /// every cycle run: its elapsed cycle and what it gave
    pub cycles: Vec<(i64, RxCycle)>,
}
fn clean(o: Map<String, Value>) -> Value {
    Value::Object(o.into_iter().map(|(k, v)| (k, if v.as_f64().is_some_and(f64::is_nan) { Value::Null } else { v })).collect())
}
fn fnum(x: f64) -> Value { if x.is_nan() { Value::Null } else { json!(x) } }

impl RxRun {
    #[allow(clippy::too_many_arguments)]
    /// `tail`: the engine's last words of the warning (HBAD4P: the planting lag; the SoA engines: what the rules cut)
    pub fn new(tables: &crate::data::State, ps: &crate::params::ParamSet, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
               warnings: &mut Vec<String>, seed: i64, tail: &str) -> Result<RxRun, String> {
        let model = rx_model(tables, action)?;
        let mut known = HashMap::new();
        for (k, v) in ps.symbols_with_codes() { if v > 0 { known.insert(v, k.to_string()); } }
        Self::start_with(model, known, action, meta, plots, stands, warnings, seed, tail)
    }
    /// `new` with the rules read and the species the engine can plant (FIA code -> its species) given
    #[allow(clippy::too_many_arguments)]
    pub fn start(model: RxModel, known: HashMap<i64, String>, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
                 warnings: &mut Vec<String>, seed: i64) -> Result<RxRun, String> {
        Self::start_with(model, known, action, meta, plots, stands, warnings, seed, &H4_TAIL.replace("{}", &H4_PLANT_LAG.to_string()))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn start_with(model: RxModel, known: HashMap<i64, String>, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
                 warnings: &mut Vec<String>, seed: i64, tail: &str) -> Result<RxRun, String> {
        let start: Vec<RxState> = (0..meta.len()).map(|u| stands.rx_state(u)).collect();
        let units = rx_units(&model, action, meta, plots, &start, warnings, seed)?;
        let sv = start.iter().zip(&units).map(|(s, b)| {
            let mut o = Map::new();
            for (k, v) in [("ba", s.ba), ("qmd", s.qmd), ("height", s.height), ("softwood_share", s.softwood_share), ("big_ba", s.big_ba), ("mean_age", s.mean_age), ("stand_age", b.age)] { o.insert(k.into(), fnum(v)); }
            o.insert("forest_type".into(), b.forest_type.clone().into()); o.insert("planted".into(), b.planted.into()); o.insert("owner".into(), b.owner.clone().into());
            o.insert("reserved".into(), b.reserved.into()); o.insert("state".into(), b.state.clone().into());
            clean(o)
        }).collect();
        let ned: usize = model.about.get("edited").and_then(Value::as_object).map_or(0, |e| e.values().map(|v| v.as_array().map_or(0, Vec::len)).sum());
        warnings.push(format!("harvest prescriptions are experimental: stands are cut at random at the yearly rates of the first rule of their owner class they meet \
(rules fitted to FIA remeasurements, {}; conv/DECISIONS.md C34){}{tail}",
            model.about.get("region").map(jl_val).unwrap_or_default(), if ned > 0 { format!("; {ned} rule(s) of this run were edited") } else { String::new() }));
        Ok(RxRun { groups: bau::bau_groups(plots, meta), model, units, known, start: sv, act: action.clone(), cycles: vec![] })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn cycle(&mut self, stands: &mut dyn Stands, action: &Obj, c: i64, period: i64, seed: i64, acres: &[f64], warnings: &mut Vec<String>) -> Result<(), String> {
        let r = rx_cycle(&self.model, &mut self.units, stands, action, c, period, seed, &self.groups, acres, &self.known, warnings)?;
        self.cycles.push((c, r));
        Ok(())
    }
    /// land that left forest: the prescriptions cut it no more (their log lists it with the reserved land)
    pub fn reserve(&mut self, u: usize) { if let Some(b) = self.units.get_mut(u) { b.reserved = true; } }
    /// Julia `_rx_log`
    pub fn log(&self, cns: &[String], acres: &[f64], period: i64) -> Value { rx_log(&self.model, &self.act, &self.cycles, cns, acres, period, &self.start, &self.units) }
}

/// Julia `_rx_log`: per cycle the acres and units cut by kind, the acres cut by rule, the acres by rule at the start; with `diagnostics` the events and the start.
#[allow(clippy::too_many_arguments)]
pub fn rx_log(m: &RxModel, act: &Obj, log: &[(i64, RxCycle)], cns: &[String], acr: &[f64], period: i64, start: &[Value], units: &[RxUnit]) -> Value {
    let a0 = |u: usize| acr.get(u).copied().unwrap_or(0.0);
    let mut cycles = vec![]; let mut events = vec![]; let mut byrule: Map<String, Value> = Map::new();
    for (c, l) in log {
        let mut acres = [0.0; 4]; let mut nun = [0i64; 4];
        for (u, e) in l.events.iter().enumerate() {
            let Some(e) = e else { continue };
            let k = RX_KINDS.iter().position(|x| *x == e.kind).unwrap_or(0);
            acres[k] += a0(u); nun[k] += 1;
            let rr = byrule.entry(e.rule.clone()).or_insert_with(|| json!({"acres": 0.0, "units": 0}));
            let (ra, rn) = (rr["acres"].as_f64().unwrap_or(0.0) + a0(u), rr["units"].as_i64().unwrap_or(0) + 1);
            *rr = json!({"acres": ra, "units": rn});
            events.push(json!({"cn": cns.get(u), "cycle": c, "kind": e.kind, "share": e.share, "planted": e.planted, "rule": e.rule}));
        }
        let ac: Map<String, Value> = (0..4).map(|k| (RX_KINDS[k].to_string(), json!(acres[k]))).collect();
        cycles.push(json!({"cycle": c, "acres": ac, "acres_min": ac, "acres_max": ac,
            "acres_runs": (0..4).map(|k| (RX_KINDS[k].to_string(), json!([acres[k]]))).collect::<Map<_, _>>(),
            "units": (0..4).map(|k| (RX_KINDS[k].to_string(), json!(nun[k]))).collect::<Map<_, _>>()}));
    }
    let mut at0: Map<String, Value> = Map::new();
    let mut add = |name: &str, a: f64| { let v = at0.get(name).and_then(Value::as_f64).unwrap_or(0.0) + a; at0.insert(name.into(), json!(v)); };
    if let Some((_, l0)) = log.first() {
        for (u, idx) in l0.at.iter().enumerate() {
            let Some(b) = units.get(u) else { continue };
            if idx.is_empty() { add(if b.reserved { "reserved" } else { "no rule" }, a0(u)); }
            for (a, &i) in idx.iter().enumerate() {
                let name = if i > 0 { m.classes.get(&b.owner).and_then(|ss| ss.get(a)).and_then(|st| st.rules.get(i - 1)).map_or("no rule", |r| r.name.as_str()) } else { "no rule" };
                add(name, a0(u));
            }
        }
    }
    let mut owners: Map<String, Value> = Map::new();
    for (u, b) in units.iter().enumerate() { let v = owners.get(&b.owner).and_then(Value::as_f64).unwrap_or(0.0) + a0(u); owners.insert(b.owner.clone(), json!(v)); }
    let settings: Map<String, Value> = [("owner", json!("family")), ("private_class", json!("family")), ("federal_class", json!("national forest")), ("reserved", json!(false)), ("multiplier", json!(1.0))]
        .into_iter().map(|(k, d)| (k.to_string(), act.get(k).cloned().unwrap_or(d))).collect();
    let mut out = json!({"generator": "prescriptions", "kinds": RX_KINDS, "model": m.about, "replicates": 1, "period": period, "area_acres": acr.iter().fold(0.0, |s, x| s + x),
        "units": cns.len(), "cycles": cycles, "cut_by_rule": byrule, "acres_by_rule_at_start": at0, "settings": settings, "acres_by_owner": owners});
    if act.get("diagnostics").is_some_and(|d| jbool(d, "diagnostics").unwrap_or(false)) {
        out["events"] = Value::Array(events);
        if let Some((_, l0)) = log.first() {
            out["start"] = cns.iter().enumerate().map(|(u, cn)| (cn.clone(), json!({"H": l0.h.get(u), "rule": l0.at.get(u), "inputs": start.get(u)}))).collect::<Map<_, _>>().into();
        }
    }
    out
}
