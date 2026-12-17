//! The plan's actions as events: src/scenario.jl `_plan_events`, `_sel_species`; and the reading of JSON values as Julia reads them.
use crate::types::Obj;
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// a number of a JSON object with a default (Julia `Float64(get(d, k, def))`); null or text is an error
pub fn getf(d: &Obj, k: &str, def: f64) -> Result<f64, String> {
    match d.get(k) { None => Ok(def), Some(v) => as_f64(v, k) }
}
pub fn as_f64(v: &Value, k: &str) -> Result<f64, String> {
    match v { Value::Number(n) => n.as_f64().ok_or(format!("{k}: no number")), Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        _ => Err(format!("MethodError: {k} is {v}, not a number")) }
}
/// Julia `Int(x)` of a JSON number (an error when not whole)
pub fn as_int(v: &Value, k: &str) -> Result<i64, String> {
    let x = as_f64(v, k)?;
    if x.fract() != 0.0 || !x.is_finite() { return Err(format!("InexactError: Int64({})", crate::types::jl_float(x))); }
    Ok(x as i64)
}
pub fn geti(d: &Obj, k: &str, def: i64) -> Result<i64, String> { match d.get(k) { None => Ok(def), Some(v) => as_int(v, k) } }
/// Julia `String(get(d, k, def))`
pub fn gets(d: &Obj, k: &str, def: &str) -> Result<String, String> {
    match d.get(k) { None => Ok(def.to_string()), Some(Value::String(s)) => Ok(s.clone()), Some(v) => Err(format!("MethodError: {k} is {v}, not a text")) }
}
/// a sub-object (`get(d, k, Dict())`; null = none here, as `something(get(..), Dict())`)
pub fn geto(d: &Obj, k: &str) -> Obj { d.get(k).and_then(|v| v.as_object()).cloned().unwrap_or_default() }

/// Julia `_sel_species(spec)`: None = all species
pub fn sel_species(spec: Option<&Value>) -> Result<Option<BTreeSet<String>>, String> {
    let s = match spec { None | Some(Value::Null) => "all".to_string(), Some(Value::String(s)) => s.clone(), Some(v) => return Err(format!("MethodError: species is {v}, not a text")) };
    let s = s.trim();
    if s.is_empty() || s.to_lowercase() == "all" { return Ok(None); }
    Ok(Some(s.split(',').map(|x| x.trim().to_uppercase()).collect()))
}

/// Julia `_plan_events(plan, cycles)`: (cycle, kind, action) in the plan's order
pub fn plan_events(plan: &Obj, cycles: i64) -> Result<Vec<(i64, String, Obj)>, String> {
    let mut ev = Vec::new();
    let acts = match plan.get("actions") { None => vec![], Some(Value::Array(a)) => a.clone(), Some(v) => return Err(format!("plan.actions is {v}, not a list")) };
    for a in acts {
        let mut d = a.as_object().cloned().ok_or("an action is no object")?;
        let mut kind = gets(&d, "kind", "grow")?;
        if kind == "grow" { continue; }
        let c0 = geti(&d, "cycle", 1)?;
        let rep = match d.get("repeat_every") { None | Some(Value::Null) => 0, Some(v) => as_int(v, "repeat_every")? };
        let until = d.get("until_cycle").filter(|v| !v.is_null()).cloned();
        if let Some(u) = &until {
            let ui = as_int(u, "until_cycle")?;
            if !(rep > 0 && c0 <= ui) { return Err(format!("action '{kind}': until_cycle {u} needs repeat_every > 0 and a first cycle ({c0}) not after it")); }
        }
        let mut cs: Vec<i64> = if rep > 0 {
            let hi = cycles.min(match &until { Some(u) => as_int(u, "until_cycle")?, None => cycles });
            (c0..=hi).step_by(rep as usize).collect()
        } else { vec![c0] };
        if ["bau_harvest", "rx_harvest", "land_use_change"].contains(&kind.as_str()) { cs = (0..cycles).collect(); }
        if kind == "thin" {
            let m = gets(&d, "metric", "BA")?.to_uppercase(); let tgt = getf(&d, "target", 0.0)?;
            let g = |k: &str, def: Value| d.get(k).cloned().unwrap_or(def);
            let nd = json!({"kind": "harvest", "selection": {"species": g("species", json!("all")), "dbh_lo": g("dbh_lo", json!(0.0)), "dbh_hi": g("dbh_hi", json!(999.0))},
                "removal": {"type": if tgt <= 0.0 { "clearcut" } else if m == "TPA" { "residual_tpa" } else if m == "SDI" { "residual_sdi" } else { "residual_ba" },
                            "value": tgt, "direction": g("direction", json!("below"))},
                "stands": {"rank": "all", "area_pct": 100}});
            d = nd.as_object().cloned().unwrap_or_default(); kind = "harvest".into();
        }
        for c in cs { if 0 <= c && c <= cycles { ev.push((c, kind.clone(), d.clone())); } }
    }
    Ok(ev)
}
