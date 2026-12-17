//! The HBAD3P water index (src/plugins/HBAD3P/water.jl) and its series for a run (src/scenario.jl `_hbad3p_water!`, the parts HBAD4P uses).
use crate::climate::{scenario_climate, Clim};
use crate::data::State;
use serde_json::{json, Value};

const WB_J: [f64; 12] = [15.0, 45.0, 74.0, 105.0, 135.0, 166.0, 196.0, 227.0, 258.0, 288.0, 319.0, 349.0];
const WB_DAYS: [f64; 12] = [31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0];
pub const H3W_START: i64 = 1980;
pub const H3W_DEFAULT_AWC: f64 = 100.0;
pub const WINDOW: usize = 5;

/// Julia `thornthwaite_pet` (one calendar year)
fn thornthwaite_pet(t: &[f64], lat: f64, pet: &mut [f64; 12]) {
    let i: f64 = t.iter().map(|&x| (x.max(0.0) / 5.0).powf(1.514)).sum();
    let a = 6.75e-7 * (i * i * i) - 7.71e-5 * (i * i) + 1.792e-2 * i + 0.49239;
    let tl = lat.to_radians().tan();
    for m in 0..12 {
        pet[m] = 0.0;
        let tm = t[m].max(0.0);
        if !(tm > 0.0) { continue; }
        let dec = 0.409 * (2.0 * std::f64::consts::PI * WB_J[m] / 365.0 - 1.39).sin();
        let ws = (-tl * dec.tan()).clamp(-1.0, 1.0).acos(); let n = 24.0 / std::f64::consts::PI * ws;
        pet[m] = 16.0 * (10.0 * tm / i.max(1e-9)).powf(a) * n / 12.0 * WB_DAYS[m] / 30.0;
    }
}

/// Julia `water_index(tmean, ppt, lat, awc)`: growing-season AET / PET of each year
pub fn water_index(tmean: &[f64], ppt: &[f64], lat: f64, awc: f64) -> Vec<f64> {
    let cap = awc.max(5.0); let mut w = cap; let n = tmean.len() / 12; let mut out = vec![0.0; n]; let mut pet = [0.0; 12];
    for y in 0..n {
        thornthwaite_pet(&tmean[y * 12..y * 12 + 12], lat, &mut pet); let mut sa = 0.0; let mut se = 0.0;
        for m in 0..12 {
            w += ppt[y * 12 + m]; let aet = pet[m].min(w); w = cap.min(w - aet);
            if (3..=9).contains(&m) { sa += aet; se += pet[m]; }
        }
        out[y] = sa / se.max(1e-9);
    }
    out
}

/// Julia `trailing_mean(x, window)`
pub fn trailing_mean(x: &[f64], window: usize) -> Vec<f64> {
    (0..x.len()).map(|i| { let lo = (i + 1).saturating_sub(window); x[lo..=i].iter().sum::<f64>() / ((i - lo + 1) as f64) }).collect()
}

/// Julia `water_normal`: the 1991-2020 mean
pub fn water_normal(w: &[f64], years: &[i64]) -> Result<f64, String> {
    let v: Vec<f64> = w.iter().zip(years).filter(|(_, y)| (1991..=2020).contains(*y)).map(|(x, _)| *x).collect();
    if v.is_empty() { return Err("water_normal: the series does not cover 1991–2020".into()); }
    Ok(v.iter().sum::<f64>() / v.len() as f64)
}

/// One located unit as `_hbad3p_water!` reads it
pub struct WaterUnit<'a> { pub l4: &'a str, pub lat: f64, pub lon: f64, pub soil: Option<[f64; 4]>, pub year0: i64 }

/// Julia `_hbad3p_water!` (HBAD4P's use: the units all have an L4): per unit the series W from `first_year` (trailing means) and the normal Wn.
/// Returns None without climate tables (the warning is the caller's).
pub fn hbad3p_water(st: &State, units: &[WaterUnit], horizon: i64, climate: Option<&Value>, warnings: &mut Vec<String>) -> Result<Option<(i64, Vec<Vec<f64>>, Vec<f64>)>, String> {
    if units.is_empty() { return Ok(None); }
    let mut l4s: Vec<String> = units.iter().map(|u| u.l4.to_string()).collect(); l4s.sort(); l4s.dedup();
    let y1 = H3W_START; let y2 = units.iter().map(|u| u.year0).max().unwrap_or(0) + horizon + 1;
    let dflt = crate::climate::default_climate();
    let sc = match climate { None | Some(Value::Null) => &dflt, Some(c) => c };
    let bl = sc.get("baseline").cloned().unwrap_or(dflt["baseline"].clone());
    let base_sc = json!({"baseline": bl, "co2": {"mode": "constant"}, "changes": []});
    let (years, cs, _) = scenario_climate(st, &l4s, y1, y2, Some(sc))?;
    let (_, cb, _) = scenario_climate(st, &l4s, y1, y2, Some(&base_sc))?;
    let mode = match bl.get("mode") { None => "forecast".to_string(), Some(Value::String(s)) => s.clone(), Some(v) => return Err(format!("MethodError: no method matching String({v})")) };
    let k = match bl.get("K") { None => 3, Some(v) => crate::plan::as_int(v, "K")? };
    let replay = mode == "repeat" || (mode == "average" && k == 1);
    let last_obs = 2024;
    let tmean = |c: &Clim| -> Vec<f64> { c.v[0].iter().zip(c.v[1].iter()).map(|(a, b)| 0.5 * (a + b)).collect() };
    let mut ws_out = Vec::new(); let mut wn_out = Vec::new(); let mut nawc = 0; let mut nlat = 0;
    for u in units {
        let mut awc = match u.soil { Some(s) => (s[1] - s[2]) * s[3], None => f64::NAN };
        if !(awc.is_finite() && awc > 0.0) { nawc += 1; awc = H3W_DEFAULT_AWC; }
        let lat = if u.lat.is_finite() { u.lat } else { nlat += 1; 33.0 };
        let s = &cs[u.l4]; let b = &cb[u.l4];
        let ws = water_index(&tmean(s), &s.v[2], lat, awc);
        let wb = water_index(&tmean(b), &b.v[2], lat, awc);
        let wn = water_normal(&wb, &years)?;
        let weff: Vec<f64> = years.iter().enumerate().map(|(i, &y)| ws[i] - wb[i] + if y <= last_obs || replay { wb[i] } else { wn }).collect();
        ws_out.push(trailing_mean(&weff, WINDOW)); wn_out.push(wn);
    }
    if nawc > 0 { warnings.push(format!("HBAD3P: {nawc} plot(s) have no soil data; their water bucket uses AWC = {} mm", crate::types::jl_float(H3W_DEFAULT_AWC))); }
    if nlat > 0 { warnings.push(format!("HBAD3P: {nlat} plot(s) have no latitude; 33° was used for the day length of the PET")); }
    Ok(Some((y1, ws_out, wn_out)))
}
