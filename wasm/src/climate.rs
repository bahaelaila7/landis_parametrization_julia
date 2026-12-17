//! Climate scenarios: src/climate_scenario.jl (baseline, changes, CO2), src/scenario.jl `scenario_climate` from the loaded tables and
//! `climate_preview` (op climate_preview). A monthly series is 12 x n years, the month fastest (Julia's column order).
use crate::data::{State, CLIM_NY, CLIM_Y0};
use crate::plan::{as_f64, as_int};
use crate::types::{jl_round, Obj};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// tmin, tmax, ppt: 12 x n
#[derive(Clone, Debug, Default)]
pub struct Clim { pub v: [Vec<f64>; 3] }
pub const VARS: [&str; 3] = ["tmin", "tmax", "ppt"];
const OBS_Y1: i64 = 2024;

/// Julia `max(x, y)`: NaN when either is
#[inline] pub fn jmax(x: f64, y: f64) -> f64 { if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) } }

fn ae(m: String) -> String { format!("ArgumentError: {m}") }

/// ClimateScenario `_get(x, k, d)` on a JSON object (null counts as a value, as in Julia)
fn get<'a>(x: &'a Value, k: &str) -> Option<&'a Value> { x.as_object().and_then(|o| o.get(k)) }
fn get_s(x: &Value, k: &str, d: &str) -> Result<String, String> {
    match get(x, k) { None => Ok(d.into()), Some(Value::String(s)) => Ok(s.clone()), Some(v) => Err(format!("MethodError: no method matching String({v})")) }
}
fn get_i(x: &Value, k: &str, d: i64) -> Result<i64, String> { match get(x, k) { None => Ok(d), Some(v) => as_int(v, k) } }

/// ClimateScenario `baseline` for one variable: `obs` 12 x 130 (1895..2024), `fc` 12 x 126 (2025..2150) or none
fn baseline(obs: &[f64], fc: Option<&[f64]>, mode: &str, t: i64, k: i64, y1: i64, y2: i64) -> Result<Vec<f64>, String> {
    if y2 < y1 { return Err(ae("end_year < start_year".into())); }
    if !["forecast", "repeat", "average"].contains(&mode) { return Err(ae(format!("unknown baseline mode {mode}"))); }
    let n = (OBS_Y1 - CLIM_Y0 + 1) as i64; let l = OBS_Y1;
    let mut rep: Vec<f64> = vec![]; let mut avg: Vec<f64> = vec![];
    if mode == "repeat" {
        if !(t <= n) { return Err(ae(format!("T={t} > number of observed years {n}"))); }
        if t < 1 { return Err("BoundsError: T must be at least 1".into()); }
        rep = obs[((n - t) * 12) as usize..(n * 12) as usize].to_vec();
    } else if mode == "average" {
        let ke = k.min(if t != 0 { n.div_euclid(t) } else { return Err("DivideError: integer division error".into()) });
        if !(ke >= 1) { return Err(ae(format!("need at least T={t} observed years"))); }
        avg = vec![0.0; (12 * t) as usize];
        for kk in 1..=ke { let a = ((n - kk * t) * 12) as usize; for i in 0..avg.len() { avg[i] += obs[a + i]; } }
        for x in avg.iter_mut() { *x /= ke as f64; }
    }
    let mut out = Vec::with_capacity(((y2 - y1 + 1) * 12) as usize);
    for y in y1..=y2 {
        if (CLIM_Y0..=l).contains(&y) { let a = ((y - CLIM_Y0) * 12) as usize; out.extend_from_slice(&obs[a..a + 12]); }
        else if y < CLIM_Y0 { return Err(ae(format!("year {y} precedes the observed record"))); }
        else {
            let j = y - l;
            match mode {
                "forecast" => {
                    let f = match fc { Some(f) if y <= CLIM_Y0 + CLIM_NY as i64 - 1 => f, _ => return Err(ae(format!("forecast does not cover year {y}"))) };
                    let a = ((y - l - 1) * 12) as usize; out.extend_from_slice(&f[a..a + 12]);
                }
                "repeat" => { let a = ((j - 1).rem_euclid(t) * 12) as usize; out.extend_from_slice(&rep[a..a + 12]); }
                _ => { let a = ((j - 1).rem_euclid(t) * 12) as usize; out.extend_from_slice(&avg[a..a + 12]); }
            }
        }
    }
    Ok(out)
}

/// ClimateScenario `_frac`
fn frac(shape: &str, y: i64, sy: i64, ey: i64) -> Result<f64, String> {
    if y < sy { return Ok(0.0); }
    match shape { "step" => Ok(1.0), "ramp" => Ok(if ey <= sy { 1.0 } else { (((y - sy) as f64) / ((ey - sy) as f64)).clamp(0.0, 1.0) }),
        _ => Err(ae(format!("unknown shape '{shape}' (use \"step\" or \"ramp\")"))) }
}

/// ClimateScenario `_apply_one!`
fn apply_one(cl: &mut Clim, years: &[i64], ch: &Value) -> Result<(), String> {
    let var = match get(ch, "var") { Some(Value::String(s)) => s.clone(), v => return Err(format!("MethodError: no method matching String({})", v.map(|x| x.to_string()).unwrap_or("nothing".into()))) };
    let kind = match get(ch, "kind") { Some(Value::String(s)) => s.clone(), v => return Err(format!("MethodError: no method matching String({})", v.map(|x| x.to_string()).unwrap_or("nothing".into()))) };
    let value = match get(ch, "value") { Some(v) => as_f64(v, "value")?, None => return Err("MethodError: no method matching Float64(::Nothing)".into()) };
    let shape = get_s(ch, "shape", "step")?;
    let sy = get_i(ch, "start_year", years[0])?; let ey = get_i(ch, "end_year", *years.last().unwrap_or(&0))?;
    let ms: Vec<i64> = match get(ch, "months") { None | Some(Value::Null) => (1..=12).collect(),
        Some(Value::Array(a)) => a.iter().map(|x| as_int(x, "months")).collect::<Result<_, _>>()?, Some(v) => vec![as_int(v, "months")?] };
    if !ms.iter().all(|&m| (1..=12).contains(&m)) { return Err(ae("months must be in 1..12".into())); }
    if !(kind == "add" || kind == "mul") { return Err(ae(format!("unknown kind '{kind}' (use \"add\" or \"mul\")"))); }
    if var == "tmean" && kind == "mul" { return Err(ae("kind=\"mul\" is not supported for tmean (a multiplicative change on degC is ill-defined); use tmin/tmax or add".into())); }
    if !["tmean", "tmin", "tmax", "ppt"].contains(&var.as_str()) { return Err(ae(format!("unsupported var '{var}'"))); }
    let mut uniq: Vec<usize> = ms.iter().map(|&m| (m - 1) as usize).collect(); uniq.sort(); uniq.dedup();
    let targets: Vec<usize> = if var == "tmean" { vec![0, 1] } else { vec![VARS.iter().position(|v| *v == var).unwrap_or(2)] };
    for t in targets {
        let m = &mut cl.v[t];
        for (c, &y) in years.iter().enumerate() {
            let f = frac(&shape, y, sy, ey)?;
            if f == 0.0 { continue; }
            if kind == "add" { let a = value * f; for &mo in &uniq { m[c * 12 + mo] += a; } }
            else { let a = 1.0 + value / 100.0 * f; for &mo in &uniq { m[c * 12 + mo] *= a; } }
        }
    }
    Ok(())
}

/// ClimateScenario `build_climate` (baseline of every variable, then `apply_scenario`)
fn build_climate(c: &[f64], sc: &Value, y1: i64, y2: i64) -> Result<Clim, String> {
    let dflt = json!({"mode": "forecast"});
    let b = get(sc, "baseline").unwrap_or(&dflt);
    let mode = get_s(b, "mode", "forecast")?; let t = get_i(b, "T", 30)?; let k = get_i(b, "K", 3)?;
    let years: Vec<i64> = (y1..=y2).collect();
    let mut cl = Clim::default();
    let no = ((OBS_Y1 - CLIM_Y0 + 1) * 12) as usize;
    for v in 0..3 {
        let all = &c[v * CLIM_NY * 12..(v + 1) * CLIM_NY * 12];
        let fc = &all[no..]; let fc = if fc.iter().all(|x| x.is_nan()) { None } else { Some(fc) };
        cl.v[v] = baseline(&all[..no], fc, &mode, t, k, y1, y2)?;
    }
    // apply_scenario
    match get(sc, "changes") { None | Some(Value::Null) => {}, Some(Value::Array(a)) => for ch in a { apply_one(&mut cl, &years, ch)?; }, Some(v) => apply_one(&mut cl, &years, v)? }
    for x in cl.v[2].iter_mut() { *x = jmax(*x, 0.0); }
    let (lo, hi) = cl.v.split_at_mut(1);
    for (x, n) in hi[0].iter_mut().zip(lo[0].iter()) { *x = jmax(*x, *n); }
    Ok(cl)
}

const SSP245: [(f64, f64); 15] = [(2015., 399.9), (2020., 414.4), (2030., 444.1), (2040., 475.3), (2050., 506.9), (2060., 537.1), (2070., 563.9), (2080., 585.1), (2090., 597.7), (2100., 602.8), (2110., 605.7), (2120., 610.1), (2130., 615.2), (2140., 620.6), (2150., 626.3)];
const SSP585: [(f64, f64); 15] = [(2015., 399.9), (2020., 414.9), (2030., 451.5), (2040., 500.0), (2050., 562.8), (2060., 643.0), (2070., 743.7), (2080., 864.4), (2090., 998.3), (2100., 1135.2), (2110., 1269.3), (2120., 1397.6), (2130., 1519.0), (2140., 1632.5), (2150., 1737.3)];
fn interp(tab: &[(f64, f64)], y: f64) -> f64 {
    if y <= tab[0].0 { return tab[0].1; }
    if y >= tab[tab.len() - 1].0 { return tab[tab.len() - 1].1; }
    let i = tab.iter().rposition(|p| p.0 <= y).unwrap_or(0);
    let ((x0, v0), (x1, v1)) = (tab[i], tab[i + 1]);
    v0 + (v1 - v0) * (y - x0) / (x1 - x0)
}
/// ClimateScenario `co2_series`
fn co2_series(years: &[i64], spec: &Value, obs: &BTreeMap<i64, f64>) -> Result<Vec<f64>, String> {
    if obs.is_empty() { return Err(ae("observed CO2 dictionary is empty".into())); }
    let mode = get_s(spec, "mode", "constant")?;
    let rate = match get(spec, "rate_ppm_per_yr") { None => 2.0, Some(v) => as_f64(v, "rate_ppm_per_yr")? };
    let oy: Vec<i64> = obs.keys().copied().collect(); let lo = oy[oy.len() - 1]; let vlo = obs[&lo];
    let mut out = Vec::with_capacity(years.len());
    for &y in years {
        out.push(if let Some(v) = obs.get(&y) { *v } else if y < oy[0] { obs[&oy[0]] } else if y < lo {
            let j = oy.iter().rposition(|&x| x < y).unwrap_or(0); let (x0, x1) = (oy[j], oy[j + 1]);
            obs[&x0] + (obs[&x1] - obs[&x0]) * ((y - x0) as f64) / ((x1 - x0) as f64)
        } else {
            match mode.as_str() { "constant" => vlo, "linear" => vlo + rate * ((y - lo) as f64), "ssp245" => interp(&SSP245, y as f64), "ssp585" => interp(&SSP585, y as f64),
                _ => return Err(ae(format!("unknown co2 mode '{mode}'"))) }
        });
    }
    Ok(out)
}

pub fn default_climate() -> Value { json!({"baseline": {"mode": "forecast", "T": 30, "K": 3}, "co2": {"mode": "constant"}, "changes": []}) }

/// Julia `scenario_climate(scen, l4s, y1, y2, climate)` -> (years, L4 -> series, CO2)
pub fn scenario_climate(st: &State, l4s: &[String], y1: i64, y2: i64, climate: Option<&Value>) -> Result<(Vec<i64>, BTreeMap<String, Clim>, Vec<f64>), String> {
    let dflt = default_climate();
    let sc = match climate { None | Some(Value::Null) => &dflt, Some(c) => c };
    let mut out = BTreeMap::new();
    for l in l4s {
        let c = st.climate.get(l).ok_or(format!("no PRISM climate for L4 {l} in the climate tables"))?;
        let no = ((OBS_Y1 - CLIM_Y0 + 1) * 12) as usize;
        if c[..no].iter().any(|x| x.is_nan()) { return Err(format!("incomplete PRISM record for L4 {l}")); }
        out.insert(l.clone(), build_climate(c, sc, y1, y2)?);
    }
    let years: Vec<i64> = (y1..=y2).collect();
    let dco2 = json!({"mode": "constant"});
    let co2 = co2_series(&years, get(sc, "co2").unwrap_or(&dco2), &st.co2)?;
    Ok((years, out, co2))
}

/// PnET `vpd_kpa`
fn vp(a: f64, b: f64, c: f64, t: f64) -> f64 { a * (b * t / (t + c)).exp() }
pub fn vpd_kpa(tday: f64, tmin: f64) -> f64 {
    let es = if tday < 0.0 { vp(0.61078, 21.87456, 265.5, tday) } else { vp(0.61078, 17.26939, 237.3, tday) };
    let em = if tmin < 0.0 { vp(0.61078, 21.87456, 265.5, tmin) } else { vp(0.61078, 17.26939, 237.3, tmin) };
    es - em
}

/// L3 of an L4 id ("8.3.4.45b" -> "8.3.4"; "" when malformed): Julia `l3_of_l4`
pub fn l3_of_l4(l4: &str) -> String { let p: Vec<&str> = l4.split('.').collect(); if p.len() >= 4 { p[..3].join(".") } else { String::new() } }

/// op `climate_preview {plots, climate, start_year, years}`: Julia `climate_preview` (the plots' L4 weighted by their acres)
pub fn preview(st: &mut State, req: &Value) -> Result<Value, String> {
    let plots = crate::run_hbad4p::plots_of(req)?;
    let anyg = plots.iter().any(|p| p.cohorts.is_some()); let allg = !plots.is_empty() && plots.iter().all(|p| p.cohorts.is_some());
    if anyg && !allg { return Err("a scenario request cannot mix generative stands (with cohorts) and FIA / TreeMap plots".into()); }
    let mut acres: BTreeMap<String, f64> = BTreeMap::new();
    for p in &plots { acres.insert(p.cn.clone(), p.acres); }
    let mut w: BTreeMap<String, f64> = BTreeMap::new();
    for p in &plots { if !l3_of_l4(&p.l4).is_empty() { *w.entry(p.l4.clone()).or_insert(0.0) += acres[&p.cn]; } }
    if w.is_empty() { return Err("no plot of the AOI has climate data (no FIA cohort data / L4)".into()); }
    let l4s: Vec<String> = w.keys().cloned().collect(); let tw: f64 = w.values().sum();
    let ro = req.as_object().cloned().unwrap_or_default();
    let y1 = crate::plan::geti(&ro, "start_year", 2025)?; let ny = crate::plan::geti(&ro, "years", 100)?; let y2 = y1 + ny - 1;
    let dflt = default_climate();
    let sc = match req.get("climate") { None | Some(Value::Null) => &dflt, Some(c) => c };
    let base_sc = json!({"baseline": get(sc, "baseline").cloned().unwrap_or(dflt["baseline"].clone()), "co2": {"mode": "constant"}, "changes": []});
    let (yrs, cb, co2b) = scenario_climate(st, &l4s, y1, y2, Some(&base_sc))?;
    let (_, cm, co2m) = scenario_climate(st, &l4s, y1, y2, Some(sc))?;
    let n = yrs.len() * 12;
    let agg = |cl: &BTreeMap<String, Clim>, v: usize| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (i, l) in l4s.iter().enumerate() { let f = w[l] / tw; let m = &cl[l].v[v]; for x in 0..n { if i == 0 { out[x] = f * m[x]; } else { out[x] += f * m[x]; } } }
        out
    };
    let r = |v: &[f64], d: i32| -> Vec<f64> { v.iter().map(|x| jl_round(*x, d)).collect() };
    let annual = |x: &[f64], total: bool| -> Vec<f64> { x.chunks(12).map(|c| { let s: f64 = c.iter().sum(); if total { s } else { s / 12.0 } }).collect() };
    let mut vars = Vec::new();
    for (v, lab, un) in [("tmin", "Minimum temperature", "°C"), ("tmax", "Maximum temperature", "°C"), ("tmean", "Mean temperature", "°C"), ("ppt", "Precipitation", "mm/month")] {
        let pick = |cl: &BTreeMap<String, Clim>| -> Vec<f64> {
            match v { "tmean" => { let a = agg(cl, 0); let b = agg(cl, 1); a.iter().zip(b.iter()).map(|(x, y)| 0.5 * (x + y)).collect() }, "tmin" => agg(cl, 0), "tmax" => agg(cl, 1), _ => agg(cl, 2) }
        };
        let b = pick(&cb); let m = pick(&cm); let tot = v == "ppt";
        vars.push(json!({"name": v, "label": lab, "units": un, "annual_units": if tot { "mm/yr" } else { un }, "years": yrs,
            "baseline_annual": r(&annual(&b, tot), 3), "modified_annual": r(&annual(&m, tot), 3), "baseline_monthly": r(&b, 3), "modified_monthly": r(&m, 3)}));
    }
    let vpd = |cl: &BTreeMap<String, Clim>| -> Vec<f64> {
        let tn = agg(cl, 0); let tx = agg(cl, 1);
        tn.iter().zip(tx.iter()).map(|(&tn, &tx)| { let ta = 0.5 * (tn + tx); let td = 0.5 * (tx + ta); vpd_kpa(td, tn) }).collect()
    };
    let vb = vpd(&cb); let vm = vpd(&cm);
    vars.push(json!({"name": "vpd", "label": "Vapour-pressure deficit (derived)", "units": "kPa", "annual_units": "kPa", "years": yrs,
        "baseline_annual": r(&annual(&vb, false), 4), "modified_annual": r(&annual(&vm, false), 4), "baseline_monthly": r(&vb, 4), "modified_monthly": r(&vm, 4)}));
    let rep = |c: &[f64]| -> Vec<f64> { c.iter().flat_map(|x| std::iter::repeat_n(jl_round(*x, 2), 12)).collect() };
    vars.push(json!({"name": "co2", "label": "Atmospheric CO₂", "units": "ppm", "annual_units": "ppm", "years": yrs,
        "baseline_annual": r(&co2b, 2), "modified_annual": r(&co2m, 2), "baseline_monthly": rep(&co2b), "modified_monthly": rep(&co2m)}));
    let _ = Obj::new();
    Ok(json!({"l4s": l4s, "l4_weights": l4s.iter().map(|l| jl_round(w[l] / tw, 4)).collect::<Vec<_>>(), "start_year": y1, "vars": vars}))
}
