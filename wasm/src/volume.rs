//! Cohort volumes for the scenario output: src/scenario_volume.jl.
use crate::data::{State, VolEq};
use crate::types::HA_PER_AC;

/// Julia `_voleq_for(scen, sp, spcd, model)`: the species' own equation, else its FIA species group's, else softwood / hardwood
pub fn voleq_for(st: &State, sp: &str, spcd: i64, model: &str) -> Option<VolEq> {
    let look = |level: &str, key: String| st.voleq.get(&(model.to_string(), level.to_string(), key)).copied();
    let s = sp.to_uppercase();
    if spcd > 0 {
        if let Some(e) = look("spcd", spcd.to_string()) { return Some(e); }
        let g = st.species.spgrp.get(&spcd).copied().unwrap_or(0);
        if g > 0 { if let Some(e) = look("spgrpcd", g.to_string()) { return Some(e); } }
        return look("major", (if spcd < 300 { "S" } else { "H" }).to_string());
    }
    if let Some(r) = s.strip_prefix("_GRP_") {
        let d: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(g) = d.parse::<i64>() {
            if let Some(e) = look("spgrpcd", g.to_string()) { return Some(e); }
            return look("major", (if g <= 24 { "S" } else { "H" }).to_string());
        }
    }
    look("major", (if s.starts_with("_S") { "S" } else { "H" }).to_string())
}

/// Julia `cohort_volume`: trees/ha `t`, QMD `dq` (cm), height `h` (m) -> (total cubic ft/ac, board feet/ac)
#[inline]
pub fn cohort_volume(eqs: &(Option<VolEq>, Option<VolEq>), t: f64, dq: f64, h: f64) -> Result<(f64, f64), String> {
    if !(t > 0.0 && dq > 0.0 && h > 0.0) { return Ok((0.0, 0.0)); }
    let (Some(ec), Some(eb)) = eqs else { return Err("the volume equation table has no equation for a species of this parameter set".into()) };
    let d = dq / 2.54; let hh = h * 3.28084; let ba = 0.005454154 * (d * d); let tpa = t * HA_PER_AC;
    let v = tpa * ec.cf * ec.b0.exp() * ba.powf(ec.b1) * hh.powf(ec.b2);
    let mut b = 0.0;
    if d >= eb.min_dbh {
        let p = if eb.sq_a.is_finite() { 1.0 / (1.0 + (-(eb.sq_a + eb.sq_c * d.ln())).exp()) } else { 1.0 };
        b = tpa * p * eb.cf * eb.b0.exp() * ba.powf(eb.b1) * hh.powf(eb.b2);
    }
    Ok((v, b))
}
