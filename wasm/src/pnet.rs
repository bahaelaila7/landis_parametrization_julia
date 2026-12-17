//! PnET-Succession (src/plugins/PnET/*.jl) as the scenario run uses it: parameters of the set, constants, Saxton-Rawls soils, the climate of a
//! request, the monthly kernel of a site-year, cohort start from an observed biomass, and the plugin's part of the run (`SoaPlugin`).
//! The Julia keeps every stored state in Float32 (`FloatType`) and computes in Float64: here too (`f32` fields, `as f64` on reading, `as f32` on
//! storing exactly where the Julia stores). Cohorts of a site are one flat vector in the Julia's order (swap-removal).
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::too_many_arguments, clippy::needless_range_loop)] // (negations as the Julia writes them: a NaN fails the test)
use crate::rng::Rng;
use crate::run_soa::{RunCtx, SiteInit, SoaPlugin};
use serde_json::Value;
use std::collections::HashMap;

pub const IMAX: usize = 5;
pub const MAXL: usize = 3;
const PI: f64 = std::f64::consts::PI;

// ---- Julia's float helpers

/// Julia `max` / `min` on floats: NaN wins, +0.0 above -0.0
#[inline] pub fn jmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a > b { a } else if b > a { b } else if a.is_sign_negative() { b } else { a }
}
#[inline] pub fn jmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a < b { a } else if b < a { b } else if a.is_sign_negative() { a } else { b }
}
#[inline] fn jmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { f32::NAN } else if a > b { a } else if b > a { b } else if a.is_sign_negative() { b } else { a }
}
/// Julia `clamp(x, lo, hi)`
#[inline] fn jclamp(x: f64, lo: f64, hi: f64) -> f64 { if x > hi { hi } else if x < lo { lo } else { x } }
/// Julia `round(x)` (ties to even)
#[inline] fn jround(x: f64) -> f64 { x.round_ties_even() }
/// Julia `x^y` (Float64, base/special/pow.jl): an integer power by Julia's compensated squaring (`pow_body`), else the library's (Julia's own
/// log/exp there may differ in the last bit)
pub fn jpow(x: f64, y: f64) -> f64 {
    if x == 1.0 { return 1.0; }
    if y.abs() < 6.917529027641082e18 && y == y.trunc() {
        let n = y as i64;
        if n == 0 { return 1.0; }
        if (-4096..=24576).contains(&n) { return pow_body(x, n); }
    }
    x.powf(y)
}
#[inline] fn two_mul(x: f64, y: f64) -> (f64, f64) { let xy = x * y; (xy, x.mul_add(y, -xy)) }
fn pow_body(xin: f64, nin: i64) -> f64 {
    let (mut x, mut n) = (xin, nin);
    let mut y: f64 = 1.0; let mut xnlo: f64 = -0.0; let mut ynlo: f64 = 0.0;
    if n == 3 { return x * x * x; }
    if n < 0 {
        let rx = 1.0 / x;
        if n == -2 { return rx * rx; }
        if x.is_finite() { xnlo = -(x.mul_add(rx, -1.0)) * rx; }
        x = rx; n = -n;
    }
    while n > 1 {
        if n & 1 > 0 {
            let err = y.mul_add(xnlo, x * ynlo);
            let (a, b) = two_mul(x, y); y = a; ynlo = b + err;
        }
        let err = x * 2.0 * xnlo;
        let (a, b) = two_mul(x, x); x = a; xnlo = b + err;
        n >>= 1;
    }
    let err = y.mul_add(xnlo, x * ynlo);
    if x.is_finite() && err.is_finite() && err != 0.0 { x.mul_add(y, err) } else { x * y }
}

// ---- params.jl: plant functional types, constants, the set's parameters

/// One PFT row (params.jl `PFTSpec`)
#[derive(Clone, Copy, Debug)]
pub struct PftSpec {
    pub foln: f64, pub slwmax: f64, pub slwdel: f64, pub tofol: f64, pub amaxa: f64, pub amaxb: f64, pub halfsat: f64,
    pub h1: f64, pub h2: f64, pub h3: f64, pub h4: f64, pub k: f64, pub fracfol: f64, pub maxfracfol: f64, pub fracfolshape: f64,
    pub fractwd: f64, pub psntmin: f64, pub psntopt: f64, pub psntmax: f64, pub leafonmint: f64, pub psnagered: f64, pub fracbelowg: f64,
}
const fn pft(v: [f64; 22]) -> PftSpec {
    PftSpec { foln: v[0], slwmax: v[1], slwdel: v[2], tofol: v[3], amaxa: v[4], amaxb: v[5], halfsat: v[6], h1: v[7], h2: v[8], h3: v[9], h4: v[10],
              k: v[11], fracfol: v[12], maxfracfol: v[13], fracfolshape: v[14], fractwd: v[15], psntmin: v[16], psntopt: v[17], psntmax: v[18],
              leafonmint: v[19], psnagered: v[20], fracbelowg: v[21] }
}
/// params.jl `PFT_TABLE`: needle-leaf evergreen, broadleaf deciduous, broadleaf evergreen, deciduous conifer
pub const PFT_TABLE: [PftSpec; 4] = [
    pft([1.5, 205.0, 0.0, 0.4, 5.3, 21.5, 300.0, 0.0, 4.0, 111.0, 152.0, 0.5, 0.11, 0.15, 6.0, 4.4e-5, 1.4, 25.0, 33.0, 2.3, 5.0, 0.33]),
    pft([2.4, 70.0, 0.2, 1.0, -46.0, 71.9, 300.0, 0.0, 4.0, 111.0, 152.0, 0.58, 0.021, 0.025, 6.0, 3.5e-5, 1.25, 27.1, 34.1, 2.5, 5.0, 0.33]),
    pft([1.5, 110.0, 0.0, 0.5, 5.3, 21.5, 300.0, 0.0, 4.0, 111.0, 152.0, 0.5, 0.05, 0.06, 6.0, 4.0e-5, 1.5, 26.0, 34.0, 2.3, 5.0, 0.33]),
    pft([1.3, 150.0, 0.0, 1.0, 5.3, 21.5, 300.0, 0.0, 4.0, 111.0, 152.0, 0.5, 0.11, 0.15, 6.0, 4.4e-5, 1.4, 25.0, 33.0, 2.3, 5.0, 0.33]),
];
/// params.jl `pft_spec` (Julia indexes the tuple: a PFT outside 1..4 is a BoundsError)
fn pft_spec(p: u8) -> Result<&'static PftSpec, String> {
    PFT_TABLE.get((p as usize).wrapping_sub(1)).ok_or_else(|| format!("BoundsError: attempt to access 4-element Tuple at index [{p}]"))
}

/// params.jl `PnETConst` (the scenario run takes the defaults: `pnet_const(Dict())`)
#[derive(Clone, Debug)]
pub struct Const {
    pub precip_events: i32, pub prec_int_const: f64, pub prec_loss_frac: f64, pub leakage_frac: f64, pub snow_sublim: f64, pub et_ext: f64,
    pub ret_crop: f64, pub evap_depth: f64, pub layer_thresh: f64, pub max_layers: i32, pub canopy_sum_scale: f64, pub cfrac: f64, pub dnsc: f64,
    pub maint_resp: f64, pub amax_frac: f64, pub dvpd1: f64, pub dvpd2: f64, pub toroot: f64, pub initial_nsc: f64, pub init_biomass_death: bool,
    pub root_depth_base: f64,
}
impl Default for Const {
    fn default() -> Self {
        Const { precip_events: 11, prec_int_const: 0.1, prec_loss_frac: 0.0, leakage_frac: 1.0, snow_sublim: 0.15, et_ext: 0.65, ret_crop: 0.3,
                evap_depth: 500.0, layer_thresh: 0.5, max_layers: 3, canopy_sum_scale: 0.206, cfrac: 0.45, dnsc: 0.05, maint_resp: 0.002,
                amax_frac: 0.75, dvpd1: 0.05, dvpd2: 2.0, toroot: 0.02, initial_nsc: 7.0, init_biomass_death: true, root_depth_base: 1000.0 }
    }
}

/// params.jl `PnETParams` (Float32 as the Julia keeps them); `eco_species_ids` 1-based global species
#[derive(Clone, Debug)]
pub struct Params {
    pub eco_list: Vec<String>, pub species_list: Vec<String>, pub eco_species_ids: Vec<Vec<usize>>,
    pub pft: Vec<u8>, pub longevity: Vec<f32>, pub maxfracfol: Vec<f32>, pub fractwd: Vec<f32>, pub slwmax: Vec<f32>, pub towood: Vec<f32>,
    pub psnagered: Vec<f32>, pub foln: Vec<Vec<f32>>, pub rd_mult: Vec<f32>,
}

fn jtype(v: &Value) -> &'static str {
    match v { Value::Null => "Nothing", Value::Bool(_) => "Bool", Value::Number(n) if n.is_i64() || n.is_u64() => "Int64", Value::Number(_) => "Float64",
              Value::String(_) => "String", Value::Array(_) => "Vector{Any}", Value::Object(_) => "Dict{Any, Any}" }
}
/// config/params_yaml.jl `_conv(Float32, x)`
fn conv_f32(v: &Value) -> Result<f32, String> {
    match v {
        Value::Number(n) => Ok(n.as_f64().unwrap_or(f64::NAN) as f32),
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse::<f64>().map(|x| x as f32).map_err(|_| format!("ArgumentError: cannot parse \"{s}\" as Float64")),
        _ => Err(format!("MethodError: no method matching Float32(::{})", jtype(v))),
    }
}
/// `_conv(UInt8, x)` = UInt8(round(Int, x))
fn conv_u8(v: &Value) -> Result<u8, String> {
    let x = match v { Value::Number(n) => n.as_f64().unwrap_or(f64::NAN), Value::Bool(b) => if *b { 1.0 } else { 0.0 },
                      _ => return Err(format!("MethodError: no method matching round(::Type{{Int64}}, ::{})", jtype(v))) };
    let r = jround(x);
    if !(r >= 0.0 && r <= 255.0) { return Err(format!("InexactError: trunc(UInt8, {})", r as i64)); }
    Ok(r as u8)
}
fn arr(v: &Value) -> Result<&Vec<Value>, String> { v.as_array().ok_or_else(|| format!("MethodError: no method matching iterate(::{})", jtype(v))) }

impl Params {
    /// config/params_yaml.jl `params_from_yaml` for `PnETParams`, on the YAML as JSON: each field from `global`, else every species, else every
    /// ecoregion, else every ecoregion's species rows (the first place that has it everywhere)
    pub fn from_doc(doc: &Value) -> Result<Params, String> {
        fn get<'a>(o: &'a Value, k: &str) -> Option<&'a Value> { o.as_object().and_then(|m| m.get(k)).filter(|v| !v.is_null()) }
        let spe = arr(get(doc, "species").ok_or("KeyError: key \"species\" not found")?)?;
        let ecos = arr(get(doc, "ecoregions").ok_or("KeyError: key \"ecoregions\" not found")?)?;
        let empty = Value::Object(Default::default());
        let glob = get(doc, "global").unwrap_or(&empty);
        let name = |o: &Value, k: &str| -> Result<String, String> {
            match get(o, k) { Some(Value::String(s)) => Ok(s.clone()), Some(v) => Ok(v.to_string()), None => Err(format!("KeyError: key \"{k}\" not found")) }
        };
        let species_list: Vec<String> = spe.iter().map(|s| name(s, "name")).collect::<Result<_, _>>()?;
        let spidx: HashMap<&str, usize> = species_list.iter().enumerate().map(|(k, s)| (s.as_str(), k + 1)).collect();
        let eco_list: Vec<String> = ecos.iter().map(|e| name(e, "name")).collect::<Result<_, _>>()?;
        let rows = |e: &Value| -> Result<Vec<Value>, String> { match get(e, "species") { None => Ok(vec![]), Some(v) => Ok(arr(v)?.clone()) } };
        let mut esi = vec![];
        for e in ecos {
            let mut ids = vec![];
            for r in rows(e)? { let s = name(&r, "species")?; ids.push(*spidx.get(s.as_str()).ok_or(format!("KeyError: key \"{s}\" not found"))?); }
            esi.push(ids);
        }
        let has = |o: &Value, k: &str| o.as_object().is_some_and(|m| m.contains_key(k));
        // the values of field k, as the Julia finds them
        let find = |k: &str| -> Result<Value, String> {
            if has(glob, k) { return Ok(glob[k].clone()); }
            if !spe.is_empty() && spe.iter().all(|s| has(s, k)) { return Ok(Value::Array(spe.iter().map(|s| s[k].clone()).collect())); }
            if !ecos.is_empty() && ecos.iter().all(|e| has(e, k)) { return Ok(Value::Array(ecos.iter().map(|e| e[k].clone()).collect())); }
            let mut all = true; let mut out = vec![];
            for e in ecos { let r = rows(e)?; all &= r.iter().all(|x| has(x, k)); out.push(Value::Array(r.iter().map(|x| x[k].clone()).collect())); }
            if all { Ok(Value::Array(out)) } else { Err(format!("parameter '{k}' missing from the roster (expected under global, species, ecoregions or ecoregions[].species)")) }
        };
        let v32 = |k: &str| -> Result<Vec<f32>, String> { arr(&find(k)?)?.iter().map(conv_f32).collect() };
        let pft: Vec<u8> = arr(&find("PFT")?)?.iter().map(conv_u8).collect::<Result<_, _>>()?;
        let longevity = v32("LONGEVITY")?;
        let (maxfracfol, fractwd, slwmax, towood, psnagered) = (v32("MaxFracFol")?, v32("FrActWd")?, v32("SLWmax")?, v32("TOwood")?, v32("PsnAgeRed")?);
        let foln: Vec<Vec<f32>> = arr(&find("FolN")?)?.iter().map(|e| arr(e)?.iter().map(conv_f32).collect()).collect::<Result<_, _>>()?;
        let rd_mult = v32("RD_MULT")?;
        Ok(Params { eco_list, species_list, eco_species_ids: esi, pft, longevity, maxfracfol, fractwd, slwmax, towood, psnagered, foln, rd_mult })
    }
}

/// params.jl `PnETEcoParams`: one eco cell's parameters by eco-local species (0-based here)
#[derive(Clone, Debug, Default)]
pub struct EcoParams {
    pub foln: Vec<f64>, pub maxfracfol: Vec<f64>, pub fracfol: Vec<f64>, pub fracfolshape: Vec<f64>, pub fractwd: Vec<f64>, pub slwmax: Vec<f64>,
    pub slwdel: Vec<f64>, pub tofol: Vec<f64>, pub towood: Vec<f64>, pub amaxa: Vec<f64>, pub amaxb: Vec<f64>, pub halfsat: Vec<f64>, pub k: Vec<f64>,
    pub psnagered: Vec<f64>, pub psntmin: Vec<f64>, pub psntopt: Vec<f64>, pub psntmax: Vec<f64>, pub leafonmint: Vec<f64>,
    pub h1: Vec<f64>, pub h2: Vec<f64>, pub h3: Vec<f64>, pub h4: Vec<f64>, pub fracbelowg: Vec<f64>, pub longevity: Vec<f64>,
    pub maxlai: Vec<f64>, pub initbiomass: Vec<f64>, pub rd_mult: f64,
}

/// params.jl `max_lai`
pub fn max_lai(fracfol: f64, fractwd: f64, slwmax: f64, slwdel: f64) -> f64 {
    let peakb = 1.0 / fractwd;
    let peakfol = peakb * fracfol * (-fractwd * peakb).exp();
    let sub = peakfol / IMAX as f64;
    let mut s = 0.0;
    for i in 0..IMAX { s += jmax(0.01, sub / (slwmax - slwdel * i as f64 * sub)); }
    s
}

/// params.jl `generate_pnet_eco_params`
pub fn eco_params(p: &Params, cst: &Const) -> Result<Vec<EcoParams>, String> {
    let ib = (cst.initial_nsc / (cst.dnsc * cst.cfrac)).trunc();
    let mut out = vec![];
    for (e, gids) in p.eco_species_ids.iter().enumerate() {
        let mut ep = EcoParams { rd_mult: *p.rd_mult.get(e).ok_or("BoundsError: RD_MULT has fewer ecoregions than the roster")? as f64, ..Default::default() };
        for (j, &g) in gids.iter().enumerate() {
            let g0 = g - 1;
            let gv = |v: &Vec<f32>, n: &str| v.get(g0).map(|x| *x as f64).ok_or(format!("BoundsError: {n} has fewer species than the roster"));
            let s = pft_spec(*p.pft.get(g0).ok_or("BoundsError: PFT has fewer species than the roster")?)?;
            ep.foln.push(*p.foln.get(e).and_then(|v| v.get(j)).ok_or("BoundsError: FolN has fewer rows than the ecoregion's species")? as f64);
            let maxff = gv(&p.maxfracfol, "MaxFracFol")?;
            ep.maxfracfol.push(maxff);
            let ff = jmin(s.fracfol, maxff); ep.fracfol.push(ff);
            ep.fracfolshape.push(s.fracfolshape);
            let fawd = gv(&p.fractwd, "FrActWd")?; ep.fractwd.push(fawd);
            let slw = gv(&p.slwmax, "SLWmax")?; ep.slwmax.push(slw);
            ep.slwdel.push(s.slwdel); ep.tofol.push(s.tofol);
            let tw = gv(&p.towood, "TOwood")?; ep.towood.push(tw);
            ep.amaxa.push(s.amaxa); ep.amaxb.push(s.amaxb); ep.halfsat.push(s.halfsat); ep.k.push(s.k);
            ep.psnagered.push(gv(&p.psnagered, "PsnAgeRed")?);
            ep.psntmin.push(s.psntmin); ep.psntopt.push(s.psntopt); ep.psntmax.push(s.psntmax); ep.leafonmint.push(s.leafonmint);
            ep.h1.push(s.h1); ep.h2.push(s.h2); ep.h3.push(s.h3); ep.h4.push(s.h4); ep.fracbelowg.push(s.fracbelowg);
            ep.longevity.push(gv(&p.longevity, "LONGEVITY")?);
            ep.maxlai.push(max_lai(ff, fawd, slw, s.slwdel));
            let fbg = s.fracbelowg;
            ep.initbiomass.push((ib - (fbg * ib).trunc() * cst.toroot - ((1.0 - fbg) * ib).trunc() * tw).trunc());
        }
        out.push(ep);
    }
    Ok(out)
}

// ---- Saxton & Rawls soils (params.jl)

/// params.jl `SOIL_TABLE`
const SOIL_TABLE: [(&str, [f64; 3]); 13] = [
    ("BEDR", [0.10, 0.10, 1.00]), ("CLAY", [0.13, 0.55, 2.88]), ("CLLO", [0.29, 0.32, 3.51]), ("LOAM", [0.41, 0.19, 3.06]), ("LOSA", [0.80, 0.05, 2.33]),
    ("SACL", [0.50, 0.40, 2.50]), ("SALO", [0.63, 0.10, 2.52]), ("SAND", [0.85, 0.04, 2.08]), ("SICL", [0.08, 0.47, 3.59]), ("SILO", [0.15, 0.18, 3.05]),
    ("SILT", [0.05, 0.10, 1.89]), ("SLCL", [0.09, 0.32, 4.06]), ("SNCL", [0.53, 0.26, 2.29])];

/// params.jl `saxton_rawls(texture)` -> [porosity, fieldcap, wiltpnt, A, B]
pub fn saxton_rawls(texture: &str) -> Result<[f64; 5], String> {
    let t = texture.to_uppercase();
    let Some((_, [sand, clay, om])) = SOIL_TABLE.iter().find(|(k, _)| *k == t) else {
        let names: Vec<String> = SOIL_TABLE.iter().map(|(k, _)| format!("\"{k}\"")).collect();
        return Err(format!("unknown PnET soil texture '{texture}' (valid: [{}])", names.join(", ")));
    };
    let (sand, clay, om) = (*sand, *clay, *om);
    let pm1500 = -0.024 * sand + 0.487 * clay + 0.006 * om + 0.005 * sand * om - 0.013 * clay * om + 0.068 * sand * clay + 0.031;
    let pm1500a = pm1500 + 0.14 * pm1500 - 0.02;
    let pm33 = -0.251 * sand + 0.195 * clay + 0.011 * om + 0.006 * sand * om - 0.027 * clay * om + 0.452 * sand * clay + 0.299;
    let pm33a = pm33 + (1.283 * (pm33 * pm33) - 0.374 * pm33 - 0.015);
    let por33 = 0.278 * sand + 0.034 * clay + 0.022 * om - 0.018 * sand * om - 0.027 * clay * om - 0.584 * sand * clay + 0.078;
    let por33a = por33 + (0.636 * por33 - 0.107);
    let satpor33 = por33a + pm33a;
    let sandadjsat = satpor33 + (-0.097 * sand + 0.043);
    let dens_om = (1.0 - sandadjsat) * 2.65;
    let dens_comp = dens_om * 1.0;
    let porosity = 1.0 - dens_comp / 2.65;
    let moist33 = pm33a + 0.2 * ((1.0 - dens_comp / 2.65) - (1.0 - dens_om / 2.65));
    let b = (1500f64.ln() - 33f64.ln()) / (moist33.ln() - pm1500a.ln());
    let a = (33f64.ln() + b * moist33.ln()).exp();
    let fc = jpow(33.0 / a, 1.0 / -b);
    let wp = jpow(1500.0 / a, 1.0 / -b);
    Ok([porosity, fc, wp, a, b])
}

/// params.jl `saxton_rawls_theta(porosity, fieldcap, wiltpnt)` -> ([por, fc, wp, A, B], repaired)
pub fn saxton_rawls_theta(porosity: f64, fieldcap: f64, wiltpnt: f64) -> ([f64; 5], u32) {
    let (mut por, mut fc, mut wp) = (porosity, fieldcap, wiltpnt);
    let w0 = wp;
    wp = jclamp(wp, 0.005, 0.60);
    fc = jmax(fc, wp + 0.01);
    let lr = 1500f64.ln() - 33f64.ln();
    let r = fc.ln() - wp.ln();
    if r < lr / 12.0 { wp = (fc.ln() - lr / 12.0).exp(); } else if r > lr { wp = (fc.ln() - lr).exp(); }
    por = jmax(por, fc + 0.01);
    let nrep = if wp != w0 || fc != fieldcap || por != porosity { 1 } else { 0 };
    let b = lr / (fc.ln() - wp.ln());
    let a = (33f64.ln() + b * fc.ln()).exp();
    ([por, fc, wp, a, b], nrep)
}

// ---- climate.jl

pub const DV_TMIN: usize = 0; pub const DV_TMAX: usize = 1; pub const DV_TAVE: usize = 2; pub const DV_TDAY: usize = 3;
pub const DV_PREC: usize = 4; pub const DV_CO2: usize = 5; pub const DV_VPD: usize = 6; pub const DV_DTR: usize = 7;
pub const N_DV: usize = 8;
const MID_DOY: [i32; 12] = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349];
const DAYSPAN: [f64; 12] = [31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0];

/// climate.jl `PnETClimate`: `d[((c * ny + y) * 12 + m) * N_DV + v]` (Float32 as the Julia keeps it)
#[derive(Clone, Debug, Default)]
pub struct Climate { pub ids: Vec<String>, pub y1: i64, pub y2: i64, pub ny: usize, pub d: Vec<f32> }
impl Climate {
    #[inline] pub fn at(&self, v: usize, m: usize, y: usize, c: usize) -> f64 { self.d[((c * self.ny + y) * 12 + m) * N_DV + v] as f64 }
}

/// climate.jl `build_climate`: `raw(c, var, y, m)` = tmin / tmax / ppt (var 0, 1, 2) of clim c, year index y, month m (0-based)
pub fn build_climate(ids: Vec<String>, years: &[i64], raw: impl Fn(usize, usize, usize, usize) -> f64, co2: &[f64]) -> Climate {
    let ny = years.len(); let ncl = ids.len();
    let mut d = vec![0f32; ncl * ny * 12 * N_DV];
    for c in 0..ncl { for y in 0..ny { for m in 0..12 {
        let (tn, tx) = (raw(c, 0, y, m), raw(c, 1, y, m));
        let ta = 0.5 * (tn + tx); let td = 0.5 * (tx + ta);
        let o = ((c * ny + y) * 12 + m) * N_DV;
        d[o + DV_TMIN] = tn as f32; d[o + DV_TMAX] = tx as f32; d[o + DV_TAVE] = ta as f32; d[o + DV_TDAY] = td as f32;
        d[o + DV_PREC] = jmax(0.0, raw(c, 2, y, m)) as f32; d[o + DV_CO2] = co2[y] as f32;
        d[o + DV_VPD] = crate::climate::vpd_kpa(td, tn) as f32; d[o + DV_DTR] = (tx - tn) as f32;
    } } }
    Climate { ids, y1: *years.first().unwrap_or(&0), y2: *years.last().unwrap_or(&-1), ny, d }
}

/// climate.jl `daylength_ra!`: daylength hours and extraterrestrial radiation (MJ/m2/day) by month
pub fn daylength_ra(lat_deg: f64, hr: &mut [f64; 12], ra: &mut [f64; 12]) {
    let phi = lat_deg * (2.0 * PI) / 360.0;
    for m in 0..12 {
        let doy = MID_DOY[m] as f64;
        let z = 0.39785 * (4.868961 + 0.017203 * doy + 0.033446 * (6.224111 + 0.017202 * doy).sin()).sin();
        let decl = jclamp(z, -1.0, 1.0).asin();
        let z2 = -decl.tan() * phi.tan();
        let h = if z2 >= 1.0 { 0.0 } else if z2 <= -1.0 { PI } else { z2.acos() };
        hr[m] = 24.0 * h / PI;
        let dr = 1.0 + 0.033 * ((2.0 * PI) * doy / 365.0).cos();
        ra[m] = (1440.0 / PI) * 0.0820 * dr * (h * phi.sin() * decl.sin() + phi.cos() * decl.cos() * h.sin());
    }
}

/// climate.jl `par_daytime`
#[inline] pub fn par_daytime(ra: f64, dtr: f64, daylen_s: f64) -> f64 {
    let tau = 0.7 * (1.0 - (-0.004 * jpow(jmax(dtr, 0.0), 2.4)).exp());
    let rs = tau * ra;
    if daylen_s > 0.0 { rs * 1e6 * 0.45 * 4.57 / daylen_s } else { 0.0 }
}

// ---- plugin.jl: the equations

/// plugin.jl `SpMonth`
#[derive(Clone, Copy, Debug, Default)]
pub struct SpMonth { pub ftemp: f64, pub dvpd: f64, pub jh2o: f64, pub basefrac: f64, pub q10f: f64, pub maintf: f64 }

/// plugin.jl `MonthWork`
#[derive(Clone, Debug)]
pub struct MonthWork {
    pub water: f64, pub rd: f64, pub por: f64, pub fc: f64, pub wp: f64, pub t_a: f64, pub t_b: f64,
    pub melt_in: f64, pub pe: f64, pub gpe: f64, pub snowpack: f64, pub par_layer: f64,
    pub tmin: f64, pub tave: f64, pub tday: f64, pub co2: f64, pub vpd: f64, pub dayl: f64, pub nightl: f64, pub dayspan: f64, pub month: usize,
}
impl Default for MonthWork {
    fn default() -> Self {
        MonthWork { water: 0.0, rd: 1.0, por: 0.0, fc: 0.0, wp: 0.0, t_a: 1.0, t_b: 1.0, melt_in: 0.0, pe: 0.0, gpe: 0.0, snowpack: 0.0, par_layer: 0.0,
                    tmin: 0.0, tave: 0.0, tday: 0.0, co2: 0.0, vpd: 0.0, dayl: 0.0, nightl: 0.0, dayspan: 0.0, month: 1 }
    }
}

/// plugin.jl `dtemp_response`
#[inline] pub fn dtemp_response(tday: f64, topt: f64, tmin: f64, tmax: f64) -> f64 {
    if tday < tmin || tday > tmax { return 0.0; }
    if tday <= topt {
        let tmx = topt + (topt - tmin); let h = (tmx - tmin) / 2.0;
        jmax(0.0, (tmx - tday) * (tday - tmin) / (h * h))
    } else {
        let tmn = topt + (topt - tmax); let h = (tmax - tmn) / 2.0;
        jmax(0.0, (tmax - tday) * (tday - tmn) / (h * h))
    }
}

/// plugin.jl `sp_month` (s: eco-local species, 0-based)
#[inline] pub fn sp_month(ep: &EcoParams, cst: &Const, s: usize, tmin: f64, tave: f64, tday: f64, dayl: f64, nightl: f64, vpd: f64) -> SpMonth {
    let topt = ep.psntopt[s];
    let dvpd = jmax(0.0, 1.0 - cst.dvpd1 * jpow(vpd, cst.dvpd2));
    let jh2o = 0.239 * vpd / (8314.47 * (tmin + 273.0));
    let ftemp = dtemp_response(tday, topt, ep.psntmin[s], ep.psntmax[s]);
    let basefrac = 0.138071 - 0.0024519 * tave;
    let q10base = 3.22 - 0.046 * 0.5 * (tave + topt);
    let q10f = jpow(q10base, (tave - topt) / 10.0);
    let fday = jpow(q10base, (tday - topt) / 10.0);
    let fnight = jpow(q10base, (tmin - topt) / 10.0);
    let wtd = jmin(1.0, (fday * dayl + fnight * nightl) / (dayl + nightl));
    SpMonth { ftemp, dvpd, jh2o, basefrac, q10f, maintf: cst.maint_resp * wtd }
}

/// plugin.jl `lai_sub` (i: sublayer 0-based)
#[inline] pub fn lai_sub(fol: f64, slwmax: f64, slwdel: f64, i: usize, laisum_above: f64) -> f64 {
    let laimax = jmax(0.01, 25.0 - laisum_above);
    let l = (1.0 / IMAX as f64) * fol / (slwmax - slwdel * i as f64 * (1.0 / IMAX as f64) * fol);
    if fol > 0.0 && l <= 0.0 { return laimax / (IMAX - i) as f64; }
    jmin(laimax, l)
}

/// plugin.jl `press_head`
#[inline] pub fn press_head(water: f64, por: f64, t_a: f64, t_b: f64) -> f64 {
    if water > por { return 0.0; }
    if water <= 0.0 { return f64::INFINITY; }
    let ph = t_a * jpow(water, -t_b) * 0.1019977334;
    jround(ph * 100.0) / 100.0
}

/// plugin.jl `fwater_of`
#[inline] pub fn fwater_of(h1: f64, h2: f64, h3: f64, h4: f64, ph: f64) -> f64 {
    if ph <= h1 { return 0.0; }
    if ph < jmin(h1, h2) || ph >= h4 { return 0.0; }
    if ph > h3 { return 1.0 - (ph - h3) / (h4 - h3); }
    if ph < h2 { return ph / (h2 - h1) - h1 / (h2 - h1); }
    1.0
}

// ---- cohort start from an observed biomass (plugin.jl, spec section 8)

/// plugin.jl `reported_of_tb`
pub fn reported_of_tb(tb: f64, ep: &EcoParams, s: usize) -> f64 {
    let fbg = ep.fracbelowg[s];
    let fol = ep.maxfracfol[s] * (-ep.fractwd[s] * tb).exp() * tb;
    let mut lai = 0.0;
    for i in 0..IMAX { lai += lai_sub(fol, ep.slwmax[s], ep.slwdel[s], i, lai); }
    lai = jmin(lai, ep.maxlai[s]);
    let clp = jmin(lai / ep.maxlai[s], 1.0);
    ((1.0 - fbg) * tb + fol) * clp
}

/// plugin.jl `_tb_at_peak`
fn tb_at_peak(mut a: f64, mut b: f64, ep: &EcoParams, s: usize) -> f64 {
    let g = 0.6180339887498949;
    let mut c = b - g * (b - a); let mut d = a + g * (b - a);
    let mut fc = reported_of_tb(c, ep, s); let mut fd = reported_of_tb(d, ep, s);
    for _ in 0..80 {
        if fc >= fd { b = d; d = c; fd = fc; c = b - g * (b - a); fc = reported_of_tb(c, ep, s); }
        else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = reported_of_tb(d, ep, s); }
        if b - a < 1e-3 * jmax(1.0, a) { break; }
    }
    0.5 * (a + b)
}

/// plugin.jl `solve_total_biomass` -> (TotalBiomass, unreachable: the target is above the peak, counted in Julia's UNREACHABLE_INIT)
pub fn solve_total_biomass(target: f64, ep: &EcoParams, s: usize) -> (f64, bool) {
    if target <= 0.0 { return (1.0, false); }
    let mut lo = 1.0;
    let mut r_lo = reported_of_tb(lo, ep, s);
    if r_lo >= target { return (lo, false); }
    let mut hi = 2.0;
    loop {
        let r_hi = reported_of_tb(hi, ep, s);
        if r_hi >= target { break; }
        if r_hi <= r_lo || hi > 1e7 { return (tb_at_peak(jmax(1.0, 0.5 * lo), hi, ep, s), true); }
        lo = hi; r_lo = r_hi; hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if reported_of_tb(mid, ep, s) < target { lo = mid; } else { hi = mid; }
        if hi - lo < 1e-4 { break; }
    }
    (0.5 * (lo + hi), false)
}

/// One cohort (plugin.jl's per-cohort CSR fields; Float32 as the Julia stores them). `species` is eco-local, 1-based (Julia `c_species`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Cohort {
    pub species: usize, pub age: f32, pub bio: f32, pub tbio: f32, pub bmax: f32, pub fol: f32, pub nsc: f32, pub clp: f32, pub cgs: f32,
    pub lastlai: f32, pub adjff: f32, pub fradsum: f32, pub fradn: f32, pub growm: i8, pub idx: i8, pub laisum: f32, pub fradm: f32,
    pub gpp_m: f32, pub folresp_m: f32, pub netpsn_m: f32, pub transp_m: f32, pub acc_net: f32, pub acc_maint: f32, pub acc_folsen: f32, pub acc_turn: f32,
}

/// plugin.jl `add_cohort!` without `eco`: a pending cohort (its pools are made from `bio` at the start of the next year)
pub fn new_cohort(species: usize, age: f32, agb: f32) -> Cohort { Cohort { species, age, bio: agb, cgs: 1.0, ..Default::default() } }

/// plugin.jl `materialize_cohort!`; true when the target was unreachable
pub fn materialize_cohort(c: &mut Cohort, ep: &EcoParams, cst: &Const) -> bool {
    let s = c.species - 1;
    let target = c.bio as f64;
    let (tb, unreach) = solve_total_biomass(target, ep, s);
    let fbg = ep.fracbelowg[s];
    let fol_ideal = ep.maxfracfol[s] * (-ep.fractwd[s] * tb).exp() * tb;
    let mut lai = 0.0;
    for i in 0..IMAX { lai += lai_sub(fol_ideal, ep.slwmax[s], ep.slwdel[s], i, lai); }
    lai = jmin(lai, ep.maxlai[s]);
    let clp = jmin(lai / ep.maxlai[s], 1.0);
    let fol = fol_ideal * (1.0 - ep.tofol[s]);
    let factive = (-ep.fractwd[s] * tb).exp();
    c.tbio = tb as f32; c.bmax = tb as f32; c.fol = fol as f32;
    c.nsc = (cst.dnsc * factive * (tb + fol) * cst.cfrac) as f32;
    c.clp = clp as f32; c.cgs = 1.0; c.lastlai = lai as f32; c.adjff = ep.maxfracfol[s] as f32;
    c.fradsum = 0.0; c.fradn = 0.0; c.growm = 0;
    c.bio = (((1.0 - fbg) * tb + fol_ideal) * clp) as f32;
    unreach
}

/// plugin.jl `set_cohort_bio!` (Float32 arithmetic, as the Julia's)
pub fn set_cohort_bio(c: &mut Cohort, newbio: f32) {
    let old = c.bio;
    if c.tbio <= 0.0 || !(old > 0.0) { c.bio = newbio; c.tbio = 0.0; return; }
    if !(newbio > 0.0) { c.bio = newbio; c.tbio = 0.0; return; }
    let sc = newbio / old;
    c.tbio *= sc; c.fol *= sc; c.nsc *= sc;
    c.bmax = jmax32(c.bmax, c.tbio);
    c.bio = newbio;
}

// ---- the sublayer kernel (plugin.jl `sublayer!`, spec 5.1-5.8)

/// plugin.jl `sublayer!`: one sublayer of cohort `c` with `nev` precipitation events
pub fn sublayer(w: &mut MonthWork, c: &mut Cohort, nev: i32, ep: &EcoParams, cst: &Const, spm: &SpMonth) {
    let s = c.species - 1;
    let idx = c.idx as usize;
    let rd = w.rd;
    let mut water = w.water;
    let cfrac = cst.cfrac;
    // 5.1 water inputs
    let melt = w.melt_in;
    if melt > 0.0 {
        let cap = w.por * rd;
        let ro = jmin(melt, jmax(water * rd + melt - cap, 0.0));
        water = jmax(0.0, water + (melt - ro) / rd);
    }
    if nev > 0 && w.pe > 0.0 {
        for _ in 0..nev {
            let cap = w.por * rd;
            let rr = jmin(w.pe, jmax(water * rd + w.pe - cap, 0.0));
            water = jmax(0.0, water + (w.pe - rr) / rd);
            let leak = jmax(cst.leakage_frac * (water - w.fc), 0.0) * rd;
            water = jmax(0.0, water - leak / rd);
        }
    } else if melt > 0.0 {
        let leak = jmax(cst.leakage_frac * (water - w.fc), 0.0) * rd;
        water = jmax(0.0, water - leak / rd);
    }
    let (mut tb, mut fol, mut nsc, mut bmax) = (c.tbio as f64, c.fol as f64, c.nsc as f64, c.bmax as f64);
    let mut age = c.age as f64; let mut growm = c.growm as i32;
    let (fractwd, fbg) = (ep.fractwd[s], ep.fracbelowg[s]);
    // 5.2 maintenance respiration
    let maint = (1.0 / IMAX as f64) * jmin(nsc, spm.maintf * tb * cfrac);
    nsc = jmax(0.0, nsc - maint);
    c.acc_maint = (c.acc_maint as f64 + maint) as f32;
    // 5.3 December (last sublayer)
    if w.month == 12 && idx == IMAX - 1 {
        let factive = (-fractwd * bmax).exp();
        let nscfrac = nsc / (factive * (tb + fol) * cfrac);
        if !(nscfrac > 0.01) { nsc = 0.0; }
        else if cst.init_biomass_death && tb < ep.initbiomass[s] {
            nsc = 0.0; growm = -1;
            c.acc_folsen = (c.acc_folsen as f64 + fol) as f32;
            fol = 0.0;
        }
        let root = jround(fbg * tb); let wood = jround((1.0 - fbg) * tb);
        let sen = root * cst.toroot + wood * ep.towood[s];
        tb -= sen;
        c.acc_turn = (c.acc_turn as f64 + sen) as f32;
        bmax = jmax(bmax, tb);
        let factive = (-fractwd * bmax).exp();
        let alloc = jmax(nsc - cst.dnsc * factive * tb * cfrac, 0.0);
        tb += alloc / cfrac;
        bmax = jmax(bmax, tb);
        nsc = jmax(nsc - alloc, 0.0);
        age += 1.0;
    }
    // 5.4 phenology and foliage (first sublayer)
    if idx == 0 {
        if w.tmin <= ep.leafonmint[s] {
            if growm >= 1 {
                let factive = (-fractwd * bmax).exp();
                let nscfrac = nsc / (factive * (tb + fol) * cfrac);
                let lit = if nscfrac <= 0.01 { fol } else { ep.tofol[s] * fol };
                fol -= lit;
                c.acc_folsen = (c.acc_folsen as f64 + lit) as f32;
            }
            growm = -1;
        } else {
            growm = if growm >= 1 { (growm + 1).min(100) } else { 1 };
        }
        if growm >= 1 && growm != 2 {
            let factive = (-fractwd * bmax).exp();
            let idealfol = c.adjff as f64 * factive * tb;
            let mut folcost = 0.0; let mut foltent = 0.0;
            if growm < 2 {
                if idealfol > fol { folcost = jmax(0.0, jmin(nsc, cfrac * (idealfol - fol))); foltent = folcost / cfrac; }
                c.lastlai = 0.0;
            }
            if foltent > 0.01 { fol += foltent; }
            nsc = jmax(0.0, nsc - folcost);
        }
    }
    // 5.5 light
    let laisum_above = c.laisum as f64;
    let lai_i = lai_sub(fol, ep.slwmax[s], ep.slwdel[s], idx, laisum_above);
    let layerpar = w.par_layer * (-ep.k[s] * laisum_above).exp();
    let frad = 1.0 - (-layerpar * 0.6931471805599453 / ep.halfsat[s]).exp();
    c.laisum = (laisum_above + lai_i) as f32;
    c.fradm = (c.fradm as f64 + frad) as f32;
    // 5.6-5.8 water stress, photosynthesis, transpiration, respiration
    let (mut gpp, mut transp, mut folresp, mut netpsn) = (0.0, 0.0, 0.0, 0.0);
    if growm >= 1 {
        let ph = press_head(water, w.por, w.t_a, w.t_b);
        let fw = fwater_of(ep.h1[s], ep.h2[s], ep.h3[s], ep.h4[s], ph);
        let foln = ep.foln[s];
        let cica = -0.075 * foln + 0.875;
        let ci_elev = w.co2 * cica;
        let ca_ci = w.co2 - ci_elev;
        let delamax = jmax(0.0, (ci_elev - 40.0) / (ci_elev + 80.0) * (350.0 + 80.0) / (350.0 - 40.0));
        let vmol = 8314.47 * (w.tmin + 273.0) / 101.3;
        let jco2 = 0.139 * (ca_ci / vmol) * 1e-6;
        let amax = delamax * (ep.amaxa[s] + ep.amaxb[s] * foln);
        let basefolresp = spm.basefrac * amax;
        let grossamax = amax * cst.amax_frac + basefolresp;
        let refgross = w.dayspan * (grossamax * spm.dvpd * w.dayl * 12.0) / 1e9;
        let fage = jmax(0.0, 1.0 - jpow(age / ep.longevity[s], ep.psnagered[s]));
        let gpp_pot = (1.0 / IMAX as f64) * spm.ftemp * frad * fage * refgross * fol;
        let clp = c.clp as f64;
        let wr = spm.jh2o / jco2;
        let pot_tr = 0.0015 * gpp_pot * wr * clp;
        let wiltpt = jpow(ep.h4[s] * 9.804139432 / w.t_a, 1.0 / -w.t_b);
        let avail = (water - wiltpt) * rd;
        if pot_tr > avail {
            transp = jmax(avail, 0.0);
            gpp = if clp > 0.0 && wr > 0.0 { (transp / 0.0015) / wr / clp } else { 0.0 };
        } else {
            gpp = gpp_pot * fw; transp = pot_tr * fw;
        }
        water = jmax(0.0, water - transp / rd);
        let refresp = basefolresp * spm.q10f * w.dayspan * (3600.0 * 24.0) * 12.0 / 1e9;
        folresp = refresp * fol / IMAX as f64;
        netpsn = gpp - folresp;
        nsc = jmax(0.0, nsc + netpsn);
    }
    // write back
    w.water = water;
    c.tbio = tb as f32; c.fol = fol as f32; c.nsc = nsc as f32; c.bmax = bmax as f32; c.age = age as f32; c.growm = growm as i8;
    c.idx = (idx + 1) as i8;
    c.gpp_m = (c.gpp_m as f64 + gpp) as f32; c.folresp_m = (c.folresp_m as f64 + folresp) as f32;
    c.netpsn_m = (c.netpsn_m as f64 + netpsn) as f32; c.transp_m = (c.transp_m as f64 + transp) as f32;
    c.acc_net = (c.acc_net as f64 + netpsn) as f32;
}

/// plugin.jl `ground_evap!`
#[inline] pub fn ground_evap(w: &mut MonthWork, nev: i32, cst: &Const) {
    if !(w.gpe > 0.0 && w.snowpack == 0.0) { return; }
    let evdepth = jmin(w.rd, cst.evap_depth);
    for _ in 0..nev {
        let ev = jmax(0.0, jmin(w.gpe, (w.water - w.wp) * evdepth));
        w.water = jmax(0.0, w.water - ev / w.rd);
    }
}

/// plugin.jl `layer_post!` over the cohorts `ord[c0..c1]` (0-based, end excluded) -> (PAR below, layer-weighted LAI)
pub fn layer_post(w: &MonthWork, cs: &mut [Cohort], ord: &[usize], ep: &EcoParams, cst: &Const) -> (f64, f64) {
    let par_in = w.par_layer;
    let (mut wsum, mut lwsum, mut agbsum, mut propsum) = (0.0, 0.0, 0.0, 0.0);
    for &k in ord {
        let c = &mut cs[k]; let s = c.species - 1;
        let laisum = c.laisum as f64;
        let mut ll = c.lastlai as f64;
        if c.growm >= 1 && laisum > ll { ll = laisum; c.lastlai = ll as f32; }
        let cp = jmin(ll / ep.maxlai[s], c.cgs as f64);
        wsum += (-ep.k[s] * laisum).exp() * cp;
        lwsum += laisum * cp;
        propsum += cp;
        agbsum += (1.0 - ep.fracbelowg[s]) * c.tbio as f64 + c.fol as f64;
    }
    let crowded = propsum > 1.0;
    let mut prodexp = 0.0;
    for &k in ord {
        let c = &mut cs[k]; let s = c.species - 1;
        let laisum = c.laisum as f64;
        let mut cp = jmin(c.lastlai as f64 / ep.maxlai[s], c.cgs as f64);
        if crowded && c.growm == 1 {
            let adj = cp / propsum;
            cp = (adj - cp) * cst.canopy_sum_scale + cp;
            c.cgs = jmin(c.cgs as f64, cp) as f32;
        }
        c.clp = cp as f32;
        prodexp += -ep.k[s] * laisum * cp;
    }
    if agbsum > 0.0 {
        return (if crowded { par_in * prodexp.exp() } else { par_in * (wsum + (1.0 - propsum)) }, lwsum);
    }
    (par_in, 0.0)
}

// ---- a site and its year

/// One site's PnET state (plugin.jl's scalar arrays, Float32) and its cohorts
#[derive(Clone, Debug)]
pub struct Site {
    /// eco cell, 1-based
    pub eco: usize,
    /// climate series, 0-based (Julia `clim_id` - 1)
    pub clim: usize,
    pub cal_year0: i16, pub lat: f32,
    pub soil_por: f32, pub soil_fc: f32, pub soil_wp: f32, pub soil_a: f32, pub soil_b: f32, pub rooting_depth: f32,
    pub soil_water: f32, pub snowpack: f32, pub canopy_lai_prev: f32, pub subcanopy_par: f32, pub b: f32,
    pub rng: Rng,
    pub c: Vec<Cohort>,
}

/// site_attrs.jl `init_site!`: soil by texture, or the plot's measured curve `theta` (por, fc, wp); returns 1 when that needed repair
pub fn init_site(s: &mut Site, clim: usize, cal_year0: i16, lat: f32, soil: &str, root_depth: f64, theta: Option<[f64; 3]>) -> Result<u32, String> {
    let (v, nrep) = match theta { None => (saxton_rawls(soil)?, 0), Some(t) => saxton_rawls_theta(t[0], t[1], t[2]) };
    s.clim = clim; s.cal_year0 = cal_year0; s.lat = lat;
    s.soil_por = v[0] as f32; s.soil_fc = v[1] as f32; s.soil_wp = v[2] as f32; s.soil_a = v[3] as f32; s.soil_b = v[4] as f32;
    s.rooting_depth = root_depth as f32;
    s.soil_water = v[1] as f32; s.snowpack = 0.0; s.canopy_lai_prev = 0.0; s.subcanopy_par = 0.0; s.b = 0.0;
    Ok(nrep)
}

/// plugin.jl `PnETScratch`: working memory of a site-year, reused
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    ord: Vec<usize>, seq: Vec<usize>, evc: Vec<i32>, spm: Vec<SpMonth>,
    lay_c: [usize; MAXL + 2], lay_p: [usize; MAXL + 2], hr: [f64; 12], ra: [f64; 12], pub w: MonthWork,
    /// cohorts started from a biomass above the peak (Julia `UNREACHABLE_INIT`)
    pub unreachable: usize,
}

/// plugin.jl `build_layers!`: cohorts by BiomassMax (descending, stable), canopy layers, the shuffled order of the sublayers; returns the layer count.
/// Positions are 1-based as in the Julia (`ord`, `seq` hold 0-based cohorts).
fn build_layers(scr: &mut Scratch, cs: &[Cohort], cst: &Const, rng: &mut Rng) -> usize {
    let n = cs.len();
    if scr.ord.len() < n { scr.ord.resize(n, 0); scr.spm.resize(n, SpMonth::default()); }
    if scr.seq.len() < n * IMAX { scr.seq.resize(n * IMAX, 0); scr.evc.resize(n * IMAX, 0); }
    let ord = &mut scr.ord;
    for k in 0..n { ord[k] = k; }
    for a in 1..n {
        let key = ord[a]; let kb = cs[key].bmax;
        let mut b = a as isize - 1;
        while b >= 0 && cs[ord[b as usize]].bmax < kb { ord[b as usize + 1] = ord[b as usize]; b -= 1; }
        ord[(b + 1) as usize] = key;
    }
    let mut nl = 1;
    scr.lay_c[1] = 1;
    let mut rf = cs[ord[0]].bmax;
    for a in 2..=n {
        let b = cs[ord[a - 1]].bmax;
        if ((b / rf) as f64) < cst.layer_thresh && (nl as i32) < cst.max_layers { nl += 1; scr.lay_c[nl] = a; rf = b; }
    }
    scr.lay_c[nl + 1] = n + 1;
    let mut p = 0usize;
    for l in 1..=nl {
        scr.lay_p[l] = p + 1;
        for q in scr.lay_c[l]..scr.lay_c[l + 1] {
            let kk = scr.ord[q - 1];
            for _ in 0..IMAX { p += 1; scr.seq[p - 1] = kk; }
        }
        let lo = scr.lay_p[l];
        let mut a = p;
        while a > lo {
            let b = lo + rng.range(0, (a - lo) as i64) as usize;
            scr.seq.swap(a - 1, b - 1);
            a -= 1;
        }
    }
    scr.lay_p[nl + 1] = p + 1;
    nl
}

/// plugin.jl `site_year!`: one year (12 months) of a site; `cb(month, cohorts, work)` after each month (the Julia's test hook)
pub fn site_year(site: &mut Site, year: i64, ep: &EcoParams, cst: &Const, clim: &Climate, scr: &mut Scratch,
                 cb: &mut dyn FnMut(usize, &[Cohort], &MonthWork)) -> Result<(), String> {
    let n = site.c.len();
    if n == 0 { site.b = 0.0; return Ok(()); }
    for c in site.c.iter_mut() { if c.tbio <= 0.0 && materialize_cohort(c, ep, cst) { scr.unreachable += 1; } }
    for c in site.c.iter_mut() { c.acc_net = 0.0; c.acc_maint = 0.0; c.acc_folsen = 0.0; c.acc_turn = 0.0; }
    let nl = build_layers(scr, &site.c, cst, &mut site.rng);
    let ntot = n * IMAX;
    let cid = site.clim;
    if cid >= clim.ids.len() { return Err(format!("BoundsError: attempt to access the climate of {} L4(s) at index [{}]", clim.ids.len(), cid + 1)); }
    let yi = ((site.cal_year0 as i64 + year).clamp(clim.y1, clim.y2) - clim.y1) as usize;
    let (mut hr, mut ra) = ([0.0; 12], [0.0; 12]);
    daylength_ra(site.lat as f64, &mut hr, &mut ra);
    scr.hr = hr; scr.ra = ra;
    let w = &mut scr.w;
    w.por = site.soil_por as f64; w.fc = site.soil_fc as f64; w.wp = site.soil_wp as f64; w.t_a = site.soil_a as f64; w.t_b = site.soil_b as f64;
    w.rd = site.rooting_depth as f64 * ep.rd_mult;
    w.water = site.soil_water as f64;
    let mut snowpack = site.snowpack as f64;
    let mut canopy_lai_prev = site.canopy_lai_prev as f64;
    let nevents = cst.precip_events;
    for m in 1..=12 {
        let (tmin, tave, tday) = (clim.at(DV_TMIN, m - 1, yi, cid), clim.at(DV_TAVE, m - 1, yi, cid), clim.at(DV_TDAY, m - 1, yi, cid));
        let (prec, co2, vpd, dtr) = (clim.at(DV_PREC, m - 1, yi, cid), clim.at(DV_CO2, m - 1, yi, cid), clim.at(DV_VPD, m - 1, yi, cid), clim.at(DV_DTR, m - 1, yi, cid));
        let dayspan = DAYSPAN[m - 1];
        let h = scr.hr[m - 1];
        let dayl = 3600.0 * h; let nightl = 3600.0 * (24.0 - h);
        let par0 = par_daytime(scr.ra[m - 1], dtr, dayl);
        let w = &mut scr.w;
        w.tmin = tmin; w.tave = tave; w.tday = tday; w.co2 = co2; w.vpd = vpd; w.dayl = dayl; w.nightl = nightl; w.dayspan = dayspan; w.month = m;
        for c in site.c.iter_mut() {
            if m == 1 {
                let s = c.species - 1;
                if c.fradn > 0.0 {
                    let mf = c.fradsum as f64 / c.fradn as f64;
                    c.adjff = (ep.fracfol[s] + (ep.maxfracfol[s] - ep.fracfol[s]) * jpow(mf, ep.fracfolshape[s])) as f32;
                } else { c.adjff = ep.fracfol[s] as f32; }
                c.fradsum = 0.0; c.fradn = 0.0;
            }
            c.idx = 0; c.laisum = 0.0; c.fradm = 0.0; c.gpp_m = 0.0; c.folresp_m = 0.0; c.netpsn_m = 0.0; c.transp_m = 0.0;
        }
        // 6.1 snow, 6.2 throughfall and events
        let maxmelt = 2.74 * jmax(0.0, tave) * dayspan;
        let snowmelt = jmin(snowpack, maxmelt);
        let newsnow = jclamp((tave - 2.0) / (-7.0), 0.0, 1.0) * prec;
        snowpack += newsnow * (1.0 - cst.snow_sublim) - snowmelt;
        let newrain = prec - newsnow;
        let interception = newrain * (1.0 - (-cst.prec_int_const * canopy_lai_prev).exp());
        let surf = newrain - interception;
        let precin = surf * (1.0 - cst.prec_loss_frac);
        let pe = if nevents > 0 { precin / nevents as f64 } else { 0.0 };
        let ret = if tave < 0.0 { 0.0 } else {
            let es = 6.108 * (17.27 * tave / (tave + 237.3)).exp();
            1.2 * 0.165 * 216.7 * (dayl / 3600.0 / 12.0) * (es / (tave + 273.3))
        };
        let gpet = cst.ret_crop * ret * (-cst.et_ext * canopy_lai_prev).exp() * dayspan;
        w.melt_in = snowmelt / ntot as f64; w.pe = pe; w.gpe = if nevents > 0 { gpet / nevents as f64 } else { 0.0 }; w.snowpack = snowpack;
        for p in 0..ntot { scr.evc[p] = 0; }
        for _ in 0..nevents { let p = site.rng.range(1, ntot as i64) as usize; scr.evc[p - 1] += 1; }
        // layers, top to bottom
        scr.w.par_layer = par0;
        let mut lwtot = 0.0;
        for l in 1..=nl {
            for p in scr.lay_p[l]..scr.lay_p[l + 1] {
                let k = scr.seq[p - 1];
                let c = &mut site.c[k];
                if c.idx == 0 { scr.spm[k] = sp_month(ep, cst, c.species - 1, tmin, tave, tday, dayl, nightl, vpd); }
                let nev = scr.evc[p - 1];
                sublayer(&mut scr.w, c, nev, ep, cst, &scr.spm[k]);
                if nev > 0 { ground_evap(&mut scr.w, nev, cst); }
            }
            let (c0, c1) = (scr.lay_c[l] - 1, scr.lay_c[l + 1] - 1);
            let (par_below, lw) = layer_post(&scr.w, &mut site.c, &scr.ord[c0..c1], ep, cst);
            lwtot += lw;
            scr.w.par_layer = par_below;
        }
        canopy_lai_prev = lwtot;
        for c in site.c.iter_mut() { if c.growm >= 1 { c.fradsum += c.fradm / IMAX as f32; c.fradn += 1.0; } }
        cb(m, &site.c, &scr.w);
    }
    // the site's state, the dead cohorts out (NSCfrac <= 0.01), the reported biomass
    site.soil_water = scr.w.water as f32; site.snowpack = snowpack as f32; site.canopy_lai_prev = canopy_lai_prev as f32;
    site.subcanopy_par = scr.w.par_layer as f32;
    let mut last = n; let mut k = 0;
    while k < last {
        let c = &site.c[k]; let s = c.species - 1;
        let factive = (-ep.fractwd[s] * c.bmax as f64).exp();
        let nscfrac = c.nsc as f64 / (factive * (c.tbio as f64 + c.fol as f64) * cst.cfrac);
        if nscfrac > 0.01 && nscfrac.is_finite() && c.tbio > 0.0 { k += 1; } else { site.c.swap(k, last - 1); last -= 1; }
    }
    site.c.truncate(last);
    let mut bsum = 0.0;
    for c in site.c.iter_mut() {
        let s = c.species - 1;
        c.bio = (((1.0 - ep.fracbelowg[s]) * c.tbio as f64 + c.fol as f64) * c.clp as f64) as f32;
        bsum += c.bio as f64;
    }
    site.b = bsum as f32;
    Ok(())
}

// ---- the plugin in the run

/// PnET's sites and context in a scenario run
pub struct Pnet {
    pub sites: Vec<Site>, pub eco: Vec<EcoParams>, pub cst: Const, pub clim: Climate, pub scr: Scratch,
}

impl Pnet {
    /// one year of every site (plugin.jl `process_plugin!`, sites in order)
    pub fn year(&mut self, t: i64) -> Result<(), String> {
        let mut nop = |_: usize, _: &[Cohort], _: &MonthWork| {};
        for site in self.sites.iter_mut() {
            let ep = self.eco.get(site.eco - 1).ok_or("BoundsError: an eco cell outside the parameter set")?;
            site_year(site, t, ep, &self.cst, &self.clim, &mut self.scr, &mut nop)?;
        }
        Ok(())
    }
}

/// src/scenario.jl `_pnet_context` (the request's climate over every plot's L4 for the whole run) and `_pnet_site_attrs` + site_attrs.jl
/// `init_sites!` (climate series, start year, latitude, soil) with the cohorts `add_cohort!` gives (pending). Warnings word for word.
pub fn build(st: &crate::data::State, params: &Params, climate: Option<&Value>, horizon: i64, seed: i64, sites: &[SiteInit],
             warnings: &mut Vec<String>) -> Result<Pnet, String> {
    let cst = Const::default();
    let eco = eco_params(params, &cst)?;
    // _pnet_context
    let mut l4s: Vec<String> = sites.iter().filter(|s| !s.l4.is_empty()).map(|s| s.l4.clone()).collect();
    l4s.sort(); l4s.dedup();
    let y1 = sites.iter().map(|s| s.year0).min().ok_or("ArgumentError: reducing over an empty collection is not allowed")?;
    let y2 = sites.iter().map(|s| s.year0).max().unwrap_or(y1) + horizon + 1;
    let (years, cl, co2) = crate::climate::scenario_climate(st, &l4s, y1, y2, climate)?;
    let series: Vec<&crate::climate::Clim> = l4s.iter().map(|l| &cl[l]).collect();
    let clim = build_climate(l4s.clone(), &years, |c, v, y, m| series[c].v[v][y * 12 + m], &co2);
    // _pnet_site_attrs
    let mut nfb = 0; let mut nloc = 0; let mut nls = 0;
    let mut out = vec![];
    for si in sites {
        let cid = match clim.ids.iter().position(|x| *x == si.l4) {
            Some(p) => p,
            None => { nfb += 1; let pre = format!("{}.", si.l3); clim.ids.iter().position(|x| x.starts_with(&pre)).unwrap_or(0) }
        };
        if si.lon.is_finite() { nloc += 1; if si.soil.is_some() { nls += 1; } }
        let mut s = Site { eco: si.eco, clim: cid, cal_year0: si.year0 as i16, lat: if si.lat.is_nan() { 33.0 } else { si.lat as f32 },
                           soil_por: 0.0, soil_fc: 0.0, soil_wp: 0.0, soil_a: 0.0, soil_b: 0.0, rooting_depth: 0.0, soil_water: 0.0, snowpack: 0.0,
                           canopy_lai_prev: 0.0, subcanopy_par: 0.0, b: 0.0,
                           rng: Rng::keyed(&[&seed.to_string(), &si.plot_id.to_string(), "site"]),
                           c: si.cohorts.iter().map(|&(esp, age, agb)| new_cohort(esp, age as f32, agb as f32)).collect() };
        let (lat, cy) = (s.lat, s.cal_year0);
        // init_sites!: the plot's soil where all four numbers are finite, else the loam texture at the base rooting depth
        match si.soil {
            Some(v) if v.iter().all(|x| x.is_finite()) => { init_site(&mut s, cid, cy, lat, "LOAM", v[3], Some([v[0], v[1], v[2]]))?; }
            _ => { init_site(&mut s, cid, cy, lat, "LOAM", cst.root_depth_base, None)?; }
        }
        out.push(s);
    }
    if nfb > 0 { warnings.push(format!("PnET: {nfb} plots have an L4 outside the climate cache; an L4 of the same L3 was used")); }
    if nloc > nls { warnings.push(format!("PnET: {} of {nloc} located plots have no SOLUS soil data at their location; the FIA plot's soil (or a loam default) was used", nloc - nls)); }
    Ok(Pnet { sites: out, eco, cst, clim, scr: Scratch::default() })
}

/// The roster's PnET fields convert (Julia `params_from_yaml` converts them on load)
pub fn check(set: &crate::params::SoaSet) -> Result<(), String> { Params::from_doc(&set.doc).map(|_| ()) }

impl SoaPlugin for Pnet {
    fn new(cx: &RunCtx, sites: &[SiteInit], warnings: &mut Vec<String>) -> Result<Self, String> {
        let set = cx.ps.soa.as_ref().ok_or("PnET: the parameter set is not a PnET roster")?;
        let params = Params::from_doc(&set.doc)?;
        build(cx.st, &params, cx.climate, cx.horizon, cx.seed, sites, warnings)
    }
    fn step(&mut self, t: i64) -> Result<(), String> { self.year(t) }
    fn n_sites(&self) -> usize { self.sites.len() }
    fn eco(&self, i: usize) -> usize { self.sites[i].eco }
    fn live(&self, i: usize) -> usize { self.sites[i].c.len() }
    fn cohort(&self, i: usize, k: usize) -> (usize, f64, f64) { let c = &self.sites[i].c[k]; (c.species, c.age as f64, c.bio as f64) }
    /// Julia `_remove_cohort!`: the last cohort into slot k
    fn remove(&mut self, i: usize, k: usize) { self.sites[i].c.swap_remove(k); }
    fn set_bio(&mut self, i: usize, k: usize, bio: f64) { set_cohort_bio(&mut self.sites[i].c[k], bio as f32); }
    fn add(&mut self, i: usize, esp: usize, age: f64, bio: f64) { self.sites[i].c.push(new_cohort(esp, age as f32, bio as f32)); }
    /// Julia `_apply_removal!`'s last loop: `site.B = FloatType(sum(Float64.(c_bio)))`
    fn refresh(&mut self, i: usize) { let s = &mut self.sites[i]; s.b = s.c.iter().map(|c| c.bio as f64).sum::<f64>() as f32; }
}
