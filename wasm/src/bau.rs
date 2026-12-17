//! "Business as usual" harvest: stands cut at the yearly rates of CONV's survival model (src/scenario_bau.jl). The model file, the rate from its
//! tables, the leading species group, the units' records (map stands only: no inventory record is read here), the groups, the log, replicates.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity, clippy::needless_range_loop)] // (negations as the Julia writes them: a NaN fails the test)
pub use crate::bau_cycle::{bau_cycle, BauEvent};
use crate::rng::Rng;
use crate::rx::{self, g, jbool, jl_f64, jl_round, jl_val, jstr, num};
use crate::types::{Metrics, Obj, Plot, PlotResult, RunOut, Stands, UnitMeta};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

pub const BAU_KINDS: [&str; 3] = ["clearcut", "thinning", "other cutting"];
pub const BAU_KINDS2: [&str; 4] = ["clearcut", "thinning", "partial", "other cut"];
pub const BAU_OWNERS: [&str; 4] = ["private", "national forest", "other federal", "state and local"];
pub const BAU_GROUPS: [&str; 7] = ["loblolly pine", "slash pine", "longleaf pine", "other softwood", "oak", "sweetgum", "other hardwood"];
pub const BAU_OAKS: (i64, i64) = (800, 899);

#[derive(Clone, Debug)]
pub struct BauCurve { pub x: Vec<f64>, pub y: Vec<f64>, pub missing: f64 }
#[derive(Clone, Debug)]
pub struct BauKind {
    pub level: f64, pub age: BauCurve, pub curves: Vec<(String, BauCurve)>,
    /// mean, sd, slope, value when missing
    pub lines: Vec<(String, [f64; 4])>,
    pub classes: Vec<(String, HashMap<String, f64>)>,
    pub lat0: f64, pub lon0: f64, pub half_x: f64, pub half_y: f64, pub weight: Vec<Vec<f64>>,
    pub year_first: i64, pub year_effect: Vec<f64>, pub year_recent: f64, pub year_long_run: f64,
}
#[derive(Clone, Debug)]
pub struct BauTake { pub shares: Vec<f64>, pub take: Vec<Vec<f64>> }
#[derive(Clone, Debug)]
pub struct BauModel {
    pub order: Vec<String>, pub kinds: HashMap<String, BauKind>,
    /// owner class => kind => how (empty: the eight States' file); "unknown": every owner together
    pub takes: BTreeMap<String, BTreeMap<String, BauTake>>,
    pub edges: Vec<f64>, pub removal: HashMap<String, Vec<f64>>, pub planted_share: HashMap<String, f64>,
    pub species_by_cell: HashMap<String, String>, pub species_region: String, pub forest_type_of_planted: HashMap<String, String>,
    pub trees_per_acre: f64, pub survival_percent: f64, pub about: Obj, pub tests: Vec<Value>,
}

fn nums(v: Option<&Value>, at: &str) -> Result<Vec<f64>, String> {
    v.and_then(Value::as_array).ok_or_else(|| format!("{at}: not a list of numbers"))?.iter().map(|x| num(x, at)).collect()
}
fn need<'a>(v: &'a Value, k: &str, at: &str) -> Result<&'a Value, String> { g(v, k).ok_or_else(|| format!("{at}: no '{k}'")) }
fn pairs(v: Option<&Value>) -> Vec<(&String, &Value)> { v.and_then(Value::as_object).map(|o| o.iter().collect()).unwrap_or_default() }
fn curve(t: &Value, at: &str) -> Result<BauCurve, String> {
    let c = BauCurve { x: nums(t.get("x"), at)?, y: nums(t.get("y"), at)?, missing: num(need(t, "missing", at)?, at)? };
    if c.x.is_empty() || c.x.len() != c.y.len() { return Err(format!("{at}: a curve's x and y differ in length or are empty")); }
    Ok(c)
}

/// Julia `load_bau_model` (`path`: the table's name, for the messages)
pub fn load_bau_model(j: &Value, path: &str) -> Result<BauModel, String> {
    let fmt = g(j, "format").map(jl_val).unwrap_or_default();
    if !(fmt == "conv-survival-sim/1" || fmt == "conv-survival-sim/2") { return Err(format!("{path}: format {fmt} is not conv-survival-sim/1 or /2")); }
    let order: Vec<String> = if fmt == "conv-survival-sim/1" { BAU_KINDS.iter().map(|s| s.to_string()).collect() } else { BAU_KINDS2.iter().map(|s| s.to_string()).collect() };
    let mut kinds = HashMap::new();
    for (name, t) in pairs(j.get("kinds")) {
        let at = format!("{path}: {name}");
        let f = need(t, "field", &at)?; let rows = f.get("weight").and_then(Value::as_array).ok_or_else(|| format!("{at}: no field weights"))?;
        let n = rows.len();
        let weight: Vec<Vec<f64>> = rows.iter().map(|r| nums(Some(r), &at)).collect::<Result<_, _>>()?;
        if weight.iter().any(|r| r.len() != n) { return Err(format!("{at}: the field's weights are not square")); }
        let y = need(t, "years", &at)?;
        kinds.insert(name.clone(), BauKind {
            level: num(need(t, "level", &at)?, &at)?, age: curve(need(t, "age", &at)?, &at)?,
            curves: pairs(t.get("curves")).into_iter().map(|(c, v)| Ok((c.clone(), curve(v, &at)?))).collect::<Result<_, String>>()?,
            lines: pairs(t.get("lines")).into_iter().map(|(c, v)| Ok((c.clone(), [num(need(v, "mean", &at)?, &at)?, num(need(v, "sd", &at)?, &at)?, num(need(v, "slope", &at)?, &at)?, num(need(v, "missing", &at)?, &at)?]))).collect::<Result<_, String>>()?,
            classes: pairs(t.get("classes")).into_iter().map(|(c, v)| Ok((c.clone(), pairs(Some(v)).into_iter().map(|(l, x)| Ok((l.clone(), num(x, &at)?))).collect::<Result<_, String>>()?))).collect::<Result<_, String>>()?,
            lat0: num(need(f, "lat0", &at)?, &at)?, lon0: num(need(f, "lon0", &at)?, &at)?, half_x: num(need(f, "half_x", &at)?, &at)?, half_y: num(need(f, "half_y", &at)?, &at)?, weight,
            year_first: num(need(y, "first", &at)?, &at)? as i64, year_effect: nums(y.get("effect"), &at)?, year_recent: num(need(y, "recent", &at)?, &at)?, year_long_run: num(need(y, "long_run", &at)?, &at)?,
        });
    }
    let mut ks: Vec<&String> = kinds.keys().collect(); ks.sort(); let mut os: Vec<&String> = order.iter().collect(); os.sort();
    if ks != os { return Err(format!("{path}: the kinds {:?} are not {:?}", kinds.keys().collect::<Vec<_>>(), order)); }
    let mut takes = BTreeMap::new(); let mut edges = vec![]; let mut deciles = HashMap::new();
    let rem = need(j, "removal", path)?;
    if fmt == "conv-survival-sim/1" {
        for (k, v) in pairs(Some(rem)) { deciles.insert(k.clone(), nums(v.get("deciles"), path)?); }
    } else {
        edges = nums(rem.get("lower_edges_in"), path)?;
        let gr = need(j, "leading_groups", path)?;
        let ord: Vec<String> = gr.get("order").and_then(Value::as_array).map(|a| a.iter().map(jl_val).collect()).unwrap_or_default();
        let codes: BTreeMap<i64, String> = pairs(gr.get("codes")).into_iter().filter_map(|(k, v)| Some((k.trim().parse().ok()?, jl_val(v)))).collect();
        let want: BTreeMap<i64, String> = [(131, "loblolly pine"), (111, "slash pine"), (121, "longleaf pine"), (611, "sweetgum")].into_iter().map(|(k, v)| (k, v.to_string())).collect();
        let oaks = nums(gr.get("oaks"), path).unwrap_or_default();
        if !(ord == BAU_GROUPS && codes == want && pairs(gr.get("codes")).len() == 4 && oaks == [BAU_OAKS.0 as f64, BAU_OAKS.1 as f64] && gr.get("none").map(jl_val).as_deref() == Some("none")) {
            return Err(format!("{path}: the species groups are not the engine's"));
        }
        for (o, ks) in pairs(rem.get("classes")) {
            let mut m = BTreeMap::new();
            for (k, v) in pairs(Some(ks)) {
                let sh = nums(v.get("shares"), path)?;
                if !(sh.iter().all(|x| (0.0..=1.0).contains(x)) && !sh.is_empty()) { return Err(format!("{path}: {o}, {k}: a share taken is not between 0 and 1")); }
                let take = rx::rx_take(Some(v), &format!("{path}: {o}, {k}"), edges.len())?.ok_or_else(|| format!("{path}: {o}, {k}: no table"))?;
                m.insert(k.clone(), BauTake { shares: sh, take });
            }
            takes.insert(o.clone(), m);
        }
        if !order[1..].iter().all(|k| takes.get("unknown").is_some_and(|u| u.contains_key(k))) { return Err(format!("{path}: no shares and tables for every owner together")); }
    }
    let ac = need(j, "after_clearcut", path)?;
    let mut about = Map::new();
    for k in ["made", "records", "plots"] { about.insert(k.into(), json!(g(j, k).map(jl_val).unwrap_or_default())); }
    let fo = need(j, "fitted_on", path)?;
    about.insert("intervals".into(), json!(num(need(fo, "intervals", path)?, path)? as i64));
    about.insert("states".into(), json!(fo.get("states").and_then(Value::as_array).map(|a| a.iter().map(jl_val).collect::<Vec<_>>()).unwrap_or_default()));
    about.insert("bars".into(), pairs(j.get("bars")).into_iter().map(|(k, v)| Ok((k.clone(), json!(jbool(v, path)?)))).collect::<Result<Map<_, _>, String>>()?.into());
    about.insert("kinds".into(), json!(order));
    about.insert("held_out".into(), pairs(j.get("held_out_expected_over_recorded")).into_iter().map(|(k, v)| Ok((k.clone(), json!(num(v, path)?)))).collect::<Result<Map<_, _>, String>>()?.into());
    Ok(BauModel {
        order, kinds, takes, edges, removal: deciles,
        planted_share: pairs(ac.get("planted_share")).into_iter().map(|(k, v)| Ok((k.clone(), num(need(v, "share", path)?, path)?))).collect::<Result<_, String>>()?,
        species_by_cell: pairs(ac.get("species_by_cell")).into_iter().map(|(k, v)| (k.clone(), jl_val(v))).collect(),
        species_region: g(ac, "species_region").map(jl_val).unwrap_or_default(),
        forest_type_of_planted: pairs(ac.get("forest_type_of_planted")).into_iter().map(|(k, v)| (k.clone(), jl_val(v))).collect(),
        trees_per_acre: num(need(ac, "trees_per_acre", path)?, path)?, survival_percent: num(need(ac, "survival_percent", path)?, path)?,
        about, tests: j.get("tests").and_then(Value::as_array).cloned().unwrap_or_default(),
    })
}

/// Julia `_bau_inside`: inside a ring of (lon, lat)
fn inside(r: &[(f64, f64)], lon: f64, lat: f64) -> bool {
    let mut c = false;
    for i in 0..r.len() {
        let ((x1, y1), (x2, y2)) = (r[i], r[(i + 1) % r.len()]);
        if ((y1 > lat) != (y2 > lat)) && lon < x1 + (lat - y1) / (y2 - y1) * (x2 - x1) { c = !c; }
    }
    c
}
/// The States' outline (data/gafl_outline.json): rings of (lon, lat)
pub fn outline(tables: &crate::data::State) -> Result<Vec<Vec<(f64, f64)>>, String> {
    let b = tables.tables.get("outline.json").ok_or("the outline of Georgia and Florida (outline.json) is not loaded")?;
    let j: Value = serde_json::from_slice(b).map_err(|e| format!("outline.json: {e}"))?;
    j.get("rings").and_then(Value::as_array).ok_or("outline.json: no rings")?.iter()
        .map(|r| r.as_array().ok_or("outline.json: a ring is no list")?.iter()
            .map(|p| Ok((num(p.get(0).ok_or("outline.json: a point")?, "outline.json")?, num(p.get(1).ok_or("outline.json: a point")?, "outline.json")?))).collect()).collect()
}
/// Julia `bau_covered`
pub fn bau_covered(rings: &[Vec<(f64, f64)>], lat: f64, lon: f64) -> bool { lat.is_nan() || lon.is_nan() || rings.iter().any(|r| inside(r, lon, lat)) }

/// Julia `bau_model_path` + `bau_model`: Georgia and Florida's file where every unit lies there, else the eight States'. (No PAN_BAU_MODEL here.)
pub fn bau_model(tables: &crate::data::State, units: &[BauUnit]) -> Result<BauModel, String> {
    let gafl = tables.tables.contains_key("bau_gafl.json") && { let r = outline(tables)?; units.iter().all(|b| bau_covered(&r, b.lat, b.lon)) };
    let name = if gafl { "bau_gafl.json" } else { "bau_r4.json" };
    let b = tables.tables.get(name).ok_or_else(|| format!("the business-as-usual harvest model is not at {name} (PAN_BAU_MODEL; made by conv/tools/export_survival.py)"))?;
    let j: Value = serde_json::from_slice(b).map_err(|e| format!("{name}: {e}"))?;
    load_bau_model(&j, name)
}

/// Julia `bau_said`. `verify`: results/bau_verify.json (the table `bau_verify.json`), where loaded.
pub fn bau_said(m: &BauModel, verify: Option<&Value>) -> String {
    let base = format!("business-as-usual harvest is experimental: stands are cut at random at the rates of a survival model fitted to FIA remeasurements ({} intervals, {})",
        m.about["intervals"], m.about["states"].as_array().map(|a| a.iter().map(jl_val).collect::<Vec<_>>().join(" ")).unwrap_or_default());
    if m.takes.is_empty() {
        let v = verify.map(|v| bau_verified(m, v)).unwrap_or_default();
        return format!("{base}; the model of the eight States, as a stand of this run lies outside Georgia and Florida or the run names it{}", if v.is_empty() { String::new() } else { format!("; {v}") });
    }
    let h = &m.about["held_out"];
    let r = |k: &str| h.get(k).and_then(Value::as_f64).map_or("?".to_string(), |x| jl_f64(jl_round(x, 2)));
    format!("{base}; on held-out plots it expects {} cuttings for each one recorded, on the years after 2017 {} (thinnings {}): too many",
        r("any cutting, shared held-out plots"), r("any cutting, forward in time"), r("thinning, forward in time"))
}
/// Julia `bau_verified`: what tools/bau_verify.jl found for this model file; "" when it was not run for it
pub fn bau_verified(m: &BauModel, v: &Value) -> String {
    let made = v.get("model").and_then(|x| x.get("made")).map(jl_val);
    let iv = v.get("model").and_then(|x| x.get("intervals")).and_then(Value::as_f64);
    if !(made.as_deref() == m.about["made"].as_str() && iv == m.about["intervals"].as_f64()) { return String::new(); }
    let b3 = &v["B3"]; let mut said = vec![];
    for r in b3["readings"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        if r["low"].is_null() { continue; }
        let (ratio, low, high) = (r["ratio"].as_f64().unwrap_or(f64::NAN), r["low"].as_f64().unwrap_or(f64::NAN), r["high"].as_f64().unwrap_or(f64::NAN));
        said.push(format!("{} {}{}", jl_val(&r["what"]), jl_f64(jl_round(ratio, 2)),
            if low <= ratio && ratio <= high { String::new() } else { format!(" (outside {} to {})", jl_val(&r["low"]), jl_val(&r["high"])) }));
    }
    format!("against the inventory over {} years on {} plots, simulated over recorded: {}", jl_f64(jl_round(b3["mean_years"].as_f64().unwrap_or(f64::NAN), 0)), jl_val(&b3["plots"]), said.join(", "))
}

// ---- the rate from the tables

fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if x <= xs[0] { return ys[0]; }
    if x >= xs[n - 1] { return ys[n - 1]; }
    let i = xs.iter().take_while(|&&v| v <= x).count().max(1) - 1; // searchsortedlast
    let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
    ys[i] + t * (ys[i + 1] - ys[i])
}
/// Julia `_bau_along`
pub fn bau_along(c: &BauCurve, x: f64) -> f64 { if x.is_nan() { c.missing } else { interp(&c.x, &c.y, x) } }
/// Julia `_bau_field`
pub fn bau_field(k: &BauKind, lat: f64, lon: f64) -> f64 {
    if lat.is_nan() || lon.is_nan() { return 0.0; }
    let x = (6371.0 * (lon - k.lon0).to_radians() * k.lat0.to_radians().cos()).clamp(-k.half_x, k.half_x);
    let y = (6371.0 * (lat - k.lat0).to_radians()).clamp(-k.half_y, k.half_y);
    let n = k.weight.len(); let pi = std::f64::consts::PI; let mut v = 0.0;
    for i in 1..=n {
        let sx = (i as f64 * pi / 2.0 * (x / k.half_x + 1.0)).sin();
        for j in 1..=n { v += k.weight[i - 1][j - 1] * sx * (j as f64 * pi / 2.0 * (y / k.half_y + 1.0)).sin(); }
    }
    v
}
/// A stand's column for the rate: a number (NaN missing), a yes/no or a word.
#[derive(Clone, Debug, PartialEq)]
pub enum XV { N(f64), B(bool), S(String) }
fn xnum(x: &HashMap<String, XV>, c: &str) -> Result<f64, String> {
    match x.get(c) { Some(XV::N(v)) => Ok(*v), Some(XV::B(b)) => Ok(if *b { 1.0 } else { 0.0 }), Some(XV::S(s)) => Err(format!("business-as-usual harvest: {c} is '{s}', not a number")), None => Err(format!("business-as-usual harvest: the stand has no {c}")) }
}
/// Julia `bau_static`: the part of a stand's log yearly rate that does not move within a cycle
pub fn bau_static(k: &BauKind, x: &HashMap<String, XV>) -> Result<f64, String> {
    let mut v = k.level;
    for (c, t) in &k.curves { v += bau_along(t, xnum(x, c)?); }
    for (c, l) in &k.lines { let z = xnum(x, c)?; v += if z.is_nan() { l[3] } else { l[2] * (z - l[0]) / l[1] }; }
    for (c, t) in &k.classes {
        let lv = match x.get(c) { Some(XV::B(b)) => if *b { "True".to_string() } else { "False".to_string() }, Some(XV::S(s)) => s.clone(),
            Some(XV::N(_)) => return Err(format!("business-as-usual harvest: {c} is a number, not a class")), None => return Err(format!("business-as-usual harvest: the stand has no {c}")) };
        v += t.get(&lv).copied().unwrap_or(0.0);
    }
    Ok(v + bau_field(k, xnum(x, "lat")?, xnum(x, "lon")?))
}
/// Julia `bau_year`
pub fn bau_year(k: &BauKind, year: Option<i64>, level: &str, logmult: f64) -> f64 {
    let last = k.year_first + k.year_effect.len() as i64 - 1;
    match year {
        Some(y) if y <= last && !k.year_effect.is_empty() => k.year_effect[(y.max(k.year_first) - k.year_first) as usize] + logmult,
        _ => (if level == "long_run" { k.year_long_run } else { k.year_recent }) + logmult,
    }
}
/// Julia `bau_log_rate`
pub fn bau_log_rate(k: &BauKind, x: &HashMap<String, XV>, age: f64, year: i64) -> Result<f64, String> {
    Ok(bau_static(k, x)? + bau_along(&k.age, age) + bau_year(k, Some(year), "recent", 0.0))
}
/// Julia `bau_selftest`: the file's test rows give the yearly rates the file says -> the largest difference of the log rates
pub fn bau_selftest(m: &BauModel) -> Result<f64, String> {
    let mut worst: f64 = 0.0;
    for t in &m.tests {
        let mut x = HashMap::new();
        for (c, v) in pairs(Some(t)) {
            if c == "log_rate" || c == "age" || c == "year" { continue; }
            x.insert(c.clone(), match v { Value::Null => XV::N(f64::NAN), Value::Bool(b) => XV::B(*b), Value::Number(n) => XV::N(n.as_f64().unwrap_or(f64::NAN)), v => XV::S(jstr(v, "a test row")?) });
        }
        let age = match t.get("age") { None | Some(Value::Null) => f64::NAN, Some(a) => num(a, "age")? };
        let year = num(t.get("year").ok_or("a test row without its year")?, "year")? as i64;
        for kind in &m.order {
            let k = m.kinds.get(kind).ok_or("a kind without its tables")?;
            let want = num(t.get("log_rate").and_then(|l| l.get(kind)).ok_or("a test row without its rate")?, "log_rate")?;
            worst = worst.max((bau_log_rate(k, &x, age, year)? - want).abs());
        }
    }
    Ok(worst)
}

// ---- what the simulator knows of a unit

/// Julia `bau_group`: a species' group (`code` its FIA code; 0 or less: a lump known only as softwood or hardwood)
pub fn bau_group(code: i64, soft: bool) -> &'static str {
    match code { 131 => "loblolly pine", 111 => "slash pine", 121 => "longleaf pine", 611 => "sweetgum",
        _ => if soft { "other softwood" } else if BAU_OAKS.0 <= code && code <= BAU_OAKS.1 { "oak" } else { "other hardwood" } }
}
/// Julia `bau_group_sym`: the oaks among the cohort engines' lumps (`_GRP_25` to `_GRP_28`)
pub fn bau_group_sym(code: i64, soft: bool, sym: &str) -> &'static str {
    if let Some(rest) = sym.strip_prefix("_GRP_") {
        let d: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(n) = d.parse::<i64>() { if (25..=28).contains(&n) { return "oak"; } }
    }
    bau_group(code, soft)
}
#[derive(Clone, Debug, PartialEq)]
pub struct Leading { pub leading: String, pub leading_share: f64, pub leading_ba: f64, pub leading_height: f64 }
/// Julia `bau_leading`: the leading species group of the trees of 5 in and more (`w` their basal area, `h` heights ft, `ba` the stand's ft2/ac)
pub fn bau_leading(groups: &[&str], w: &[f64], h: &[f64], ba: f64) -> Leading {
    let tot: f64 = w.iter().sum();
    if !(tot > 0.0) { return Leading { leading: "none".into(), leading_share: 0.0, leading_ba: 0.0, leading_height: 0.0 }; }
    let by: Vec<f64> = BAU_GROUPS.iter().map(|gname| (0..w.len()).filter(|&k| groups.get(k) == Some(gname)).fold(0.0, |s, k| s + w[k])).collect();
    let mut a = 0; let mut best = f64::NEG_INFINITY;
    for (i, b) in by.iter().enumerate() { let r = jl_round(b / tot, 12); if r > best { best = r; a = i; } }
    let s = by[a] / tot;
    let hw = (0..w.len()).filter(|&k| groups.get(k) == Some(&BAU_GROUPS[a])).fold(0.0, |acc, k| acc + w[k] * h[k]);
    Leading { leading: BAU_GROUPS[a].into(), leading_share: s, leading_ba: s * ba, leading_height: hw / by[a] }
}
/// Julia `bau_all_trees`: of the trees of 1 inch and more, (trees per area, diameter cm, height m, softwood) each cohort ->
/// the quadratic mean diameter (in), the height 80 % of their basal area lies at or below (ft), the softwoods' share of it.
pub fn bau_all_trees(a: &[(f64, f64, f64, bool)]) -> (f64, f64, f64) {
    if a.is_empty() { return (f64::NAN, f64::NAN, f64::NAN); }
    let w: Vec<f64> = a.iter().map(|x| x.0 * (x.1 * x.1)).collect(); let tot: f64 = w.iter().sum();
    let mut o: Vec<usize> = (0..a.len()).collect();
    o.sort_by(|&p, &q| jl_isless_cmp(a[p].2, a[q].2));
    let mut cum = 0.0; let mut pick = o[o.len() - 1];
    for &k in &o { cum += w[k]; if cum / tot >= 0.8 - 1e-12 { pick = k; break; } }
    let n: f64 = a.iter().fold(0.0, |s, x| s + x.0);
    ((tot / n).sqrt() / 2.54, a[pick].2 * 3.280839895, (0..a.len()).filter(|&k| a[k].3).fold(0.0, |s, k| s + w[k]) / tot)
}
/// Julia's `isless` order of floats (NaN last), for a stable sort
pub fn jl_isless_cmp(x: f64, y: f64) -> std::cmp::Ordering {
    match (x.is_nan(), y.is_nan()) { (true, true) => std::cmp::Ordering::Equal, (true, false) => std::cmp::Ordering::Greater, (false, true) => std::cmp::Ordering::Less, _ => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal) }
}

/// A unit's stand as the survival model reads it (Julia `_bau_state` / `_h4_harvest_state(.., :bau)`; filled by the engine)
#[derive(Clone, Debug, Default)]
pub struct BauState {
    pub ba: f64, pub tree_dia: f64, pub tree_height: f64, pub softwood_share: f64, pub big_ba: f64, pub mean_age: f64,
    pub all_dia: f64, pub all_height: f64, pub all_soft: f64,
    pub leading: String, pub leading_share: f64, pub leading_ba: f64, pub leading_height: f64,
}

#[derive(Clone, Debug)]
pub struct BauUnit {
    pub age: f64, pub since: i64, pub planted: bool, pub forest_type: String, pub cut_before: bool, pub disturbed_before: bool,
    pub owner: String, pub reserved: bool, pub site_class: f64, pub lat: f64, pub lon: f64,
    /// the owner class whose way of cutting it takes (the map's own class, where `owner` knows private land as one)
    pub taker: String,
}

/// Julia `_unit_planted(x, nothing, seed)`: the caller's word, else a draw from the caller's chance (one a run, by the stand or plot and the seed), else not planted
pub fn unit_planted(plot: &Plot, seed: i64) -> Result<bool, String> { unit_planted_of(Some(plot), seed) }
pub(crate) fn unit_planted_of(x: Option<&Plot>, seed: i64) -> Result<bool, String> { unit_planted_rec(x, None, seed) }
/// Julia `_unit_planted(x, r, seed)`: the caller's word, else the caller's chance, else the inventory record's
pub(crate) fn unit_planted_rec(x: Option<&Plot>, r: Option<&crate::types::UnitRecord>, seed: i64) -> Result<bool, String> {
    let Some(x) = x else { return Ok(r.is_some_and(|r| r.planted)) };
    if let Some(p) = x.planted.as_ref().filter(|v| !v.is_null()) { return jbool(p, "a plot's planted"); }
    if let Some(p) = x.planted_chance {
        if !(0.0..=1.0).contains(&p) { return Err(format!("a plot's planted_chance is {}: not a chance", jl_f64(p))); }
        let key = match &x.stand { Some(s) => format!("stand {s}"), None => format!("plot {}", x.cn) };
        return Ok(Rng::keyed(&["origin", &key, &seed.to_string()]).f64() < p);
    }
    Ok(r.is_some_and(|r| r.planted))
}
/// Julia `_drawn_origin`
pub(crate) fn drawn_origin(x: Option<&Plot>) -> bool { x.is_some_and(|p| p.planted.as_ref().is_none_or(Value::is_null) && p.planted_chance.is_some()) }

/// Julia `bau_units` (an inventory plot's record: `UnitMeta::rec`, from the plot table, as `bau_records` reads it)
pub fn bau_units(act: &Obj, meta: &[UnitMeta], plots: &[Plot], unit_state: &[BauState], warnings: &mut Vec<String>, seed: i64) -> Result<Vec<BauUnit>, String> {
    let a = Value::Object(act.clone());
    let owner = g(&a, "owner").map(|x| jstr(x, "bau_harvest: owner")).transpose()?.unwrap_or_else(|| "private".into());
    let res = act.get("reserved").cloned().unwrap_or(Value::Bool(false));
    if !(BAU_OWNERS.contains(&owner.as_str()) || owner == "recorded" || owner == "map") {
        return Err(format!("bau_harvest: owner '{owner}' is not one of ({}), 'recorded' or 'map'", BAU_OWNERS.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(", ")));
    }
    let fclass = g(&a, "federal_class").map(|x| jstr(x, "bau_harvest: federal_class")).transpose()?.unwrap_or_else(|| "national forest".into());
    if !(fclass == "national forest" || fclass == "other federal") { return Err(format!("bau_harvest: federal_class '{fclass}' is not national forest or other federal")); }
    let given = rx::plot_index(plots);
    let mut units = vec![]; let mut none = 0; let mut drawn = 0;
    for (u, m) in meta.iter().enumerate() {
        let r = m.rec.as_ref(); if r.is_none() { none += 1; }
        let x = given.get(m.cn.as_str()).copied();
        if drawn_origin(x) { drawn += 1; }
        let mut own = match x.and_then(|p| p.owner.clone()) { Some(o) => o, None => if owner == "recorded" { r.map_or("unknown".into(), |r| r.owner.clone()) } else if owner == "map" { "unknown".into() } else { owner.clone() } };
        if own == "federal" { own = fclass.clone(); }
        let taker = own.clone();
        if ["family", "corporate", "timber investment"].contains(&own.as_str()) { own = "private".into(); }
        let rsv = match x.and_then(|p| p.reserved.as_ref()).filter(|v| !v.is_null()) {
            Some(v) => jbool(v, "a plot's reserved")?,
            None => if res == "recorded" { r.is_some_and(|r| r.reserved) } else { jbool(&res, "bau_harvest: reserved")? },
        };
        let us = unit_state.get(u).ok_or("bau_harvest: a unit without its stand")?;
        let age = x.and_then(|p| p.stand_age).unwrap_or(r.map_or(us.mean_age, |r| r.stand_age));
        let planted = unit_planted_rec(x, r, seed)?;
        let (lat, lon) = match r { Some(r) if m.lon.is_nan() => (r.lat, r.lon), _ => (m.lat, m.lon) };
        units.push(BauUnit { age, since: 0, planted, forest_type: r.map_or("unknown".into(), |r| r.forest_type.clone()), cut_before: r.is_some_and(|r| r.cut_before),
            disturbed_before: r.is_some_and(|r| r.disturbed_before), owner: own, reserved: rsv,
            site_class: if (m.site_class as f64) > 0.0 { m.site_class as f64 } else { f64::NAN }, lat, lon, taker });
    }
    let n = meta.len();
    if none > 0 { warnings.push(format!("business-as-usual harvest: {none} of {n} units have no inventory record of their stand (age, origin, forest type); their age is the mean age of their trees and their forest type is unknown to the model")); }
    let odd = if owner == "map" { units.iter().filter(|b| !BAU_OWNERS.contains(&b.owner.as_str())).count() } else { 0 };
    if odd > 0 { warnings.push(format!("business-as-usual harvest: {odd} of {n} stands have an owner on the map that the survival model does not know (no owner data, tribal); they are cut at the model's rates without an owner's effect (the prescriptions give such stands the rules of their class 'unknown')")); }
    if drawn > 0 { warnings.push(format!("business-as-usual harvest: the origin (planted or not) of {drawn} of {n} stands is drawn at the start of every run from the chance their source gives (a map stand's chance of being planted)")); }
    Ok(units)
}

/// Julia `_bau_inputs`: the Georgia and Florida file (it has cutting tables) reads the trees of 1 inch and more, the eight States' 5 inches and more
pub fn bau_inputs(m: &BauModel, b: &BauUnit, s: &BauState) -> HashMap<String, XV> {
    let ga = !m.takes.is_empty();
    let mut x = HashMap::new();
    for (k, v) in [("ba", s.ba), ("tree_dia", if ga { s.all_dia } else { s.tree_dia }), ("tree_height", if ga { s.all_height } else { s.tree_height }),
                   ("softwood_share", if ga { s.all_soft } else { s.softwood_share }), ("site_class", b.site_class), ("lat", b.lat), ("lon", b.lon),
                   ("leading_share", s.leading_share), ("leading_ba", s.leading_ba), ("leading_height", s.leading_height)] { x.insert(k.to_string(), XV::N(v)); }
    for (k, v) in [("planted", b.planted), ("cut_before", b.cut_before), ("disturbed_before", b.disturbed_before), ("reserved", b.reserved)] { x.insert(k.to_string(), XV::B(v)); }
    for (k, v) in [("forest_type", &b.forest_type), ("owner", &b.owner), ("leading", &s.leading)] { x.insert(k.to_string(), XV::S(v.clone())); }
    x
}

/// Julia `bau_groups`: the plots that carry the same `stand` are one stand (one draw); a plot without one stands alone -> [(key of the draw, its units)]
pub fn bau_groups(plots: &[Plot], meta: &[UnitMeta]) -> Vec<(String, Vec<usize>)> {
    let given = rx::plot_index(plots);
    let mut out: Vec<(String, Vec<usize>)> = vec![]; let mut at: HashMap<String, usize> = HashMap::new();
    for (u, m) in meta.iter().enumerate() {
        let key = match given.get(m.cn.as_str()).and_then(|x| x.stand.as_ref()) { Some(s) => format!("stand:{s}"), None => m.cn.clone() };
        match at.get(&key) { Some(&i) => out[i].1.push(u), None => { at.insert(key.clone(), out.len()); out.push((key, vec![u])); } }
    }
    out
}

/// Julia `_bau_action`: the plan's harvest generator (`bau_harvest` or `rx_harvest`), or None
pub fn action_of(plan: &Value) -> Result<Option<Obj>, String> {
    let mut found = vec![];
    for a in plan.get("actions").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
        let Some(o) = a.as_object() else { return Err("a plan's action is not an object".into()) };
        let kind = o.get("kind").map(jl_val).unwrap_or_default();
        if kind == "bau_harvest" || kind == "rx_harvest" { found.push(o.clone()); }
    }
    if found.len() > 1 { return Err("a plan holds at most one of bau_harvest and rx_harvest".into()); }
    Ok(found.into_iter().next())
}

/// Julia `_bau_log`: per cycle the acres and units cut by kind; with `diagnostics` every cutting and the units' starting inputs and H
pub fn bau_log(m: &BauModel, act: &Obj, log: &[(i64, Vec<Option<BauEvent>>, Vec<Vec<f64>>)], cns: &[String], acr: &[f64], period: i64, start: &[Value]) -> Value {
    let a0 = |u: usize| acr.get(u).copied().unwrap_or(0.0);
    let nk = m.order.len(); let mut cycles = vec![]; let mut events = vec![];
    for (c, evs, _) in log {
        let mut acres = vec![0.0; nk]; let mut units = vec![0i64; nk];
        for (u, e) in evs.iter().enumerate() {
            let Some(e) = e else { continue };
            let k = m.order.iter().position(|x| *x == e.kind).unwrap_or(0);
            acres[k] += a0(u); units[k] += 1;
            events.push(json!({"cn": cns.get(u), "cycle": c, "kind": e.kind, "share": e.share, "planted": e.planted}));
        }
        let ac: Map<String, Value> = (0..nk).map(|k| (m.order[k].clone(), json!(acres[k]))).collect();
        cycles.push(json!({"cycle": c, "acres": ac, "acres_min": ac, "acres_max": ac, "acres_runs": (0..nk).map(|k| (m.order[k].clone(), json!([acres[k]]))).collect::<Map<_, _>>(),
            "units": (0..nk).map(|k| (m.order[k].clone(), json!(units[k]))).collect::<Map<_, _>>()}));
    }
    let settings: Map<String, Value> = [("owner", json!("private")), ("reserved", json!(false)), ("level", json!("recent")), ("multiplier", json!(1.0)), ("year_effects", json!("level"))]
        .into_iter().map(|(k, d)| (k.to_string(), act.get(k).cloned().unwrap_or(d))).collect();
    let mut out = json!({"generator": "survival model", "kinds": m.order, "model": m.about, "replicates": 1, "period": period, "area_acres": acr.iter().fold(0.0, |s, x| s + x),
        "units": cns.len(), "cycles": cycles, "settings": settings});
    if act.get("diagnostics").is_some_and(|d| jbool(d, "diagnostics").unwrap_or(false)) {
        out["events"] = Value::Array(events);
        if let Some((_, _, h)) = log.first() {
            out["start"] = cns.iter().enumerate().map(|(u, cn)| (cn.clone(), json!({"H": h.get(u), "inputs": start.get(u)}))).collect::<Map<_, _>>().into();
        }
    }
    out
}

/// Julia `_bau_summary`: the logs of several runs as one (per cycle and kind the mean, the least and the most acres cut; the diagnostics of every run, numbered)
pub fn summary(logs: Vec<Value>) -> Value {
    let Some(first) = logs.first() else { return Value::Null };
    let mut out = first.clone(); let n = logs.len() as f64;
    out["replicates"] = json!(logs.len());
    let ks: Vec<String> = match first.get("kinds").and_then(Value::as_array) { Some(k) => k.iter().map(jl_val).collect(), None => BAU_KINDS.iter().map(|s| s.to_string()).collect() };
    let at = |l: &Value, i: usize, what: &str, k: &str| l["cycles"][i][what][k].as_f64().unwrap_or(0.0);
    let cyc = first["cycles"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    out["cycles"] = cyc.iter().enumerate().map(|(i, c)| {
        let per = |f: &dyn Fn(&str) -> Value| ks.iter().map(|k| (k.clone(), f(k))).collect::<Map<_, _>>();
        json!({"cycle": c["cycle"],
            "acres": per(&|k| json!(logs.iter().fold(0.0, |s, l| s + at(l, i, "acres", k)) / n)),
            "acres_min": per(&|k| json!(logs.iter().map(|l| at(l, i, "acres", k)).fold(f64::INFINITY, f64::min))),
            "acres_max": per(&|k| json!(logs.iter().map(|l| at(l, i, "acres", k)).fold(f64::NEG_INFINITY, f64::max))),
            "acres_runs": per(&|k| json!(logs.iter().map(|l| at(l, i, "acres", k)).collect::<Vec<_>>())),
            "units": per(&|k| json!(logs.iter().fold(0.0, |s, l| s + at(l, i, "units", k)) / n))})
    }).collect::<Vec<_>>().into();
    let names_of = |what: &str| { let mut v: Vec<String> = vec![]; for l in &logs { for k in l[what].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default() { if !v.contains(&k) { v.push(k); } } } v };
    if out.get("cut_by_rule").is_some() {
        out["cut_by_rule"] = names_of("cut_by_rule").into_iter().map(|r| {
            let s = |f: &str| logs.iter().fold(0.0, |s, l| s + l["cut_by_rule"].get(&r).and_then(|x| x[f].as_f64()).unwrap_or(0.0)) / n;
            let v = json!({"acres": s("acres"), "units": s("units")}); (r, v)
        }).collect::<Map<_, _>>().into();
    }
    if out.get("acres_by_rule_at_start").is_some() {
        out["acres_by_rule_at_start"] = names_of("acres_by_rule_at_start").into_iter().map(|r| {
            let v = logs.iter().fold(0.0, |s, l| s + l["acres_by_rule_at_start"].get(&r).and_then(Value::as_f64).unwrap_or(0.0)) / n; (r, json!(v))
        }).collect::<Map<_, _>>().into();
    }
    if out.get("start").is_some() { out["start_of"] = json!(format!("the first of the {} runs (a stand's drawn origin and its rule at the start are that run's)", logs.len())); }
    if out.get("events").is_some() {
        out["events"] = logs.iter().enumerate().flat_map(|(r, l)| l["events"].as_array().cloned().unwrap_or_default().into_iter().map(move |mut e| { e["run"] = json!(r + 1); e })).collect::<Vec<_>>().into();
    }
    out
}

/// Julia `_bau_mean` (and the replicates branch of run_scenario): several runs of a plan that differ in their draws as one, every number the mean
/// over the runs; the warnings of all runs once each; the logs as one (`summary`) where the runs have them.
pub fn mean_runs(runs: Vec<RunOut>) -> RunOut {
    let n = runs.len();
    let mut warnings: Vec<String> = vec![];
    for r in &runs { for w in &r.warnings { if !warnings.contains(w) { warnings.push(w.clone()); } } }
    let logs: Vec<Value> = runs.iter().filter_map(|r| r.bau.clone()).filter(|b| b.as_object().is_some_and(|o| !o.is_empty())).collect();
    let mut spsym: BTreeMap<i64, String> = BTreeMap::new();
    for r in &runs { for (k, v) in &r.spsym { spsym.insert(*k, v.clone()); } }
    let Some(first) = runs.first() else { return RunOut { plots: vec![], spsym: vec![], warnings, bau: None } };
    let find = |run: &RunOut, cn: &str| run.plots.iter().find(|(c, _)| c == cn).map(|(_, p)| p.clone());
    let mut plots = vec![];
    for (cn, r) in &first.plots {
        if r.status != "ok" { plots.push((cn.clone(), r.clone())); continue; }
        let all: Vec<PlotResult> = runs.iter().map(|run| find(run, cn).unwrap_or_default()).collect();
        let nf = n as f64;
        let metrics = (0..r.metrics.len()).map(|i| {
            let ms: Vec<Metrics> = all.iter().map(|p| p.metrics.get(i).copied().unwrap_or_default()).collect();
            let mean = |f: fn(&Metrics) -> f64| ms.iter().fold(0.0, |s, m| s + f(m)) / nf;
            Metrics { year: ms[0].year, ba: mean(|m| m.ba), tpa: mean(|m| m.tpa), qmd: mean(|m| m.qmd), tcuft: mean(|m| m.tcuft), bdft: mean(|m| m.bdft),
                rem_tcuft: mean(|m| m.rem_tcuft), rem_bdft: mean(|m| m.rem_bdft), carbon_total: mean(|m| m.carbon_total), carbon_live_ag: mean(|m| m.carbon_live_ag),
                carbon_removed: mean(|m| m.carbon_removed), agb: mean(|m| m.agb) }
        }).collect();
        let dist = r.dist.iter().map(|(y, _)| {
            let mut d = crate::types::Dist::new();
            for p in &all {
                if let Some((_, dy)) = p.dist.iter().find(|(yy, _)| yy == y) {
                    for (k, v) in dy { let e = d.entry(*k).or_insert((0.0, 0.0)); *e = (e.0 + v.0 / nf, e.1 + v.1 / nf); }
                }
            }
            (*y, d)
        }).collect();
        plots.push((cn.clone(), PlotResult { status: "ok".into(), message: r.message.clone(), metrics, dist }));
    }
    RunOut { plots, spsym: spsym.into_iter().collect(), warnings, bau: if logs.is_empty() { None } else { Some(summary(logs)) } }
}

/// One run of the survival model (the part of run_scenario_hbad4p that drives it).
pub struct BauRun {
    pub model: BauModel, pub units: Vec<BauUnit>, pub groups: Vec<(String, Vec<usize>)>,
    start: Vec<Value>, act: Obj,
    /// every cycle run: its elapsed cycle, the units' events and their H by kind
    pub cycles: Vec<(i64, Vec<Option<BauEvent>>, Vec<Vec<f64>>)>,
}
impl BauRun {
    #[allow(clippy::too_many_arguments)]
    /// `tail`: the engine's last words of the warning (HBAD4P: the planting lag; the SoA engines: none)
    pub fn new(tables: &crate::data::State, _ps: &crate::params::ParamSet, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
               warnings: &mut Vec<String>, seed: i64, tail: &str) -> Result<BauRun, String> {
        Self::start_with(tables, action, meta, plots, stands, warnings, seed, tail)
    }
    /// `new` without the parameter set (the survival model needs none of it)
    pub fn start(tables: &crate::data::State, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
                 warnings: &mut Vec<String>, seed: i64) -> Result<BauRun, String> {
        Self::start_with(tables, action, meta, plots, stands, warnings, seed, &rx::H4_TAIL.replace("{}", &rx::H4_PLANT_LAG.to_string()))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn start_with(tables: &crate::data::State, action: &Obj, meta: &[UnitMeta], plots: &[Plot], stands: &dyn Stands,
                 warnings: &mut Vec<String>, seed: i64, tail: &str) -> Result<BauRun, String> {
        let start: Vec<BauState> = (0..meta.len()).map(|u| stands.bau_state(u)).collect();
        let units = bau_units(action, meta, plots, &start, warnings, seed)?;
        let model = bau_model(tables, &units)?;
        let f = |x: f64| if x.is_nan() { Value::Null } else { json!(x) };
        let sv = start.iter().zip(&units).map(|(s, b)| json!({"ba": f(s.ba), "tree_dia": f(s.tree_dia), "tree_height": f(s.tree_height), "softwood_share": f(s.softwood_share),
            "big_ba": f(s.big_ba), "mean_age": f(s.mean_age), "all_dia": f(s.all_dia), "all_height": f(s.all_height), "all_softwood": f(s.all_soft), "leading": s.leading,
            "leading_share": f(s.leading_share), "leading_ba": f(s.leading_ba), "leading_height": f(s.leading_height),
            "stand_age": f(b.age), "forest_type": b.forest_type, "planted": b.planted, "owner": b.owner, "site_class": f(b.site_class)})).collect();
        let verify = tables.tables.get("bau_verify.json").and_then(|b| serde_json::from_slice::<Value>(b).ok());
        warnings.push(format!("{}{tail}", bau_said(&model, verify.as_ref())));
        Ok(BauRun { groups: bau_groups(plots, meta), model, units, start: sv, act: action.clone(), cycles: vec![] })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn cycle(&mut self, stands: &mut dyn Stands, action: &Obj, c: i64, period: i64, seed: i64, acres: &[f64], year0: &[i64], warnings: &mut Vec<String>) -> Result<(), String> {
        let (ev, h) = bau_cycle(&self.model, &mut self.units, stands, action, c, period, year0, seed, &self.groups, acres, warnings)?;
        self.cycles.push((c, ev, h));
        Ok(())
    }
    /// land that left forest: the survival model's draws may still name it (nothing is cut there: the engine's removal finds no trees)
    pub fn reserve(&mut self, _u: usize) {}
    /// Julia `_bau_log`
    pub fn log(&self, cns: &[String], acres: &[f64], period: i64) -> Value { bau_log(&self.model, &self.act, &self.cycles, cns, acres, period, &self.start) }
}
