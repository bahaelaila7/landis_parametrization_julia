//! One cycle of business as usual (Julia `bau_cycle!`, src/scenario_bau.jl): each group of units (a stand, or a plot alone) is cut or not for the
//! cycle to come, by the area-weighted mean of its units' rates; a cutting is applied now.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity, clippy::needless_range_loop)] // (negations as the Julia writes them: a NaN fails the test)
use crate::bau::{bau_along, bau_inputs, bau_static, bau_year, BauModel, BauState, BauUnit};
use crate::rng::Rng;
use crate::rx::{clearcut_action, g, jl_val, num, plant_action};
use crate::types::{Obj, Stands};
use serde_json::{json, Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct BauEvent { pub kind: String, pub share: f64, pub planted: String }

/// -> per unit the event, and the units' H by kind (the model's order)
#[allow(clippy::too_many_arguments)]
pub fn bau_cycle(m: &BauModel, units: &mut [BauUnit], stands: &mut dyn Stands, act: &Obj, c: i64, period: i64, year0: &[i64], seed: i64,
                 groups: &[(String, Vec<usize>)], acr: &[f64], warnings: &mut Vec<String>) -> Result<(Vec<Option<BauEvent>>, Vec<Vec<f64>>), String> {
    let a = Value::Object(act.clone());
    let level = g(&a, "level").map(jl_val).unwrap_or_else(|| "recent".into());
    if !(level == "recent" || level == "long_run") { return Err(format!("bau_harvest: level '{level}' is not recent or long_run")); }
    let mult = g(&a, "multiplier").map(|v| num(v, "bau_harvest: multiplier")).transpose()?.unwrap_or(1.0);
    if !(mult > 0.0) { return Err("bau_harvest: multiplier must be above 0".into()); }
    let logmult = mult.ln(); let calendar = g(&a, "year_effects").map(jl_val).as_deref() == Some("calendar");
    let t0 = c * period; let n = units.len(); let nk = m.order.len();
    let mut events: Vec<Option<BauEvent>> = vec![None; n]; let mut hs = vec![vec![0.0; nk]; n];
    let kinds = m.order.iter().map(|k| m.kinds.get(k).ok_or_else(|| format!("bau_harvest: no tables for {k}"))).collect::<Result<Vec<_>, _>>()?;
    for (key, us) in groups {
        if us.iter().any(|&u| u >= n || u >= acr.len() || u >= year0.len()) { return Err("bau_harvest: a unit out of range".into()); }
        let ss: Vec<BauState> = us.iter().map(|&u| stands.bau_state(u)).collect();
        for (ai, &u) in us.iter().enumerate() {
            let b = &mut units[u]; let x = bau_inputs(m, b, &ss[ai]);
            let age = if b.age.is_nan() { f64::NAN } else { b.age + (t0 - b.since) as f64 };
            for (j, k) in kinds.iter().enumerate() {
                let fixed = bau_static(k, &x)?; let mut h = 0.0;
                for yy in 0..period.max(0) {
                    h += (fixed + bau_along(&k.age, age + yy as f64 + 0.5) + bau_year(k, if calendar { Some(year0[u] + t0 + yy) } else { None }, &level, logmult)).exp();
                }
                hs[u][j] = h;
            }
            b.cut_before = false; // the record said what came before the start; from here on: cut in the cycle before or not
            b.disturbed_before = false; // no disturbance is simulated
        }
        let mut w: Vec<f64> = us.iter().map(|&u| acr[u]).collect();
        if !(w.iter().sum::<f64>() > 0.0) { w = vec![1.0; us.len()]; }
        let sw: f64 = w.iter().sum();
        let h: Vec<f64> = (0..nk).map(|j| us.iter().enumerate().fold(0.0, |s, (ai, &u)| s + w[ai] * hs[u][j]) / sw).collect();
        let mut rng = Rng::keyed(&[&seed.to_string(), &c.to_string(), key]);
        let total = h.iter().fold(0.0, |s, x| s + x);
        if !(rng.f64() < -(-total).exp_m1()) { continue; }
        let z = rng.f64() * total;
        let mut cum = 0.0; let mut j = nk - 1;
        for (i, x) in h.iter().enumerate() { cum += x; if cum > z { j = i; break; } }
        let kind = m.order[j].clone();
        if j == 0 {
            let soft = us.iter().enumerate().fold(0.0, |s, (ai, _)| s + w[ai] * if ss[ai].softwood_share.is_nan() { 0.0 } else { ss[ai].softwood_share }) / sw >= 0.5;
            let b1 = units[us[0]].clone(); let mut sym = String::new();
            let ps = m.planted_share.get(&format!("{}, {}", if b1.owner == "private" { "private" } else { "public" }, if soft { "softwood" } else { "hardwood" })).copied().unwrap_or(0.0);
            if rng.f64() < ps {
                sym = if b1.lat.is_nan() || b1.lon.is_nan() { m.species_region.clone() } else {
                    m.species_by_cell.get(&format!("{},{}", b1.lat.floor() as i64, b1.lon.floor() as i64)).cloned().unwrap_or_else(|| m.species_region.clone())
                };
            }
            for &u in us {
                stands.cut(u, &clearcut_action())?;
                let b = &mut units[u];
                if !sym.is_empty() {
                    stands.plant(u, &plant_action(&sym, m.trees_per_acre, m.survival_percent), warnings)?;
                    if let Some(t) = m.forest_type_of_planted.get(&sym) { b.forest_type = t.clone(); }
                }
                b.planted = !sym.is_empty(); b.age = 0.0; b.since = t0; b.cut_before = true;
                events[u] = Some(BauEvent { kind: kind.clone(), share: 1.0, planted: sym.clone() });
            }
        } else {
            let tenth = (10.0 * rng.f64()).floor() as usize; // one draw for the stand: how heavy the cutting is (1 + floor(10 rand), from 0 here)
            for (ai, &u) in us.iter().enumerate() {
                let s = &ss[ai];
                let way = if m.takes.is_empty() { None } else {
                    let unk = m.takes.get("unknown").ok_or("bau_harvest: no ways of cutting for every owner together")?;
                    let t = m.takes.get(&units[u].taker).unwrap_or(unk);
                    Some(t.get(&kind).or_else(|| unk.get(&kind)).ok_or_else(|| format!("bau_harvest: no way of cutting for {kind}"))?)
                };
                let shares = match way { Some(w) => &w.shares, None => m.removal.get(&kind).ok_or_else(|| format!("bau_harvest: no shares removed for {kind}"))? };
                let share = *shares.get(tenth).ok_or("bau_harvest: fewer than ten shares removed")?;
                if s.big_ba > 0.0 && share > 0.0 {
                    let mut rm = json!({"type": "residual_ba", "value": s.ba - share * s.big_ba, "direction": match way { Some(_) => "table", None => if j == 1 { "below" } else { "above" } }});
                    if let (Some(w), Some(o)) = (way, rm.as_object_mut()) { o.insert("table".into(), json!({"edges": m.edges, "take": w.take})); }
                    let mut a = Map::new(); a.insert("selection".into(), json!({"dbh_lo": 5.0})); a.insert("removal".into(), rm);
                    stands.cut(u, &a)?;
                }
                units[u].cut_before = true;
                events[u] = Some(BauEvent { kind: kind.clone(), share, planted: String::new() });
            }
        }
    }
    Ok((events, hs))
}
