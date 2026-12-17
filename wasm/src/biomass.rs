//! Biomass Succession (LANDIS-II): src/plugins/BiomassSuccession/plugin.jl (`succession_step!`, `reproduction_check_step!`, `reproduction_commit_step!`,
//! `add_cohort!`, `calculate_initial_biomass`) and params.jl (`generate_eco_params`), as the scenario run drives it (sites.jl `_make_sites`, no spinup).
//! Float32 throughout, as Julia's `FloatType`: the same operations in the same order, Julia's own Float32 `exp` and `^` (jlf32.rs).
use crate::jlf32;
use crate::params::{Field, SoaSet};
use crate::rng::Rng;
use crate::run_soa::{RunCtx, SiteInit, SoaPlugin};
use serde_json::Value;

/// Julia `BiomassSuccessionEcoParams` of one eco cell (eco-local species vectors)
struct EcoP {
    spinup: f32, d: Vec<f32>, s: Vec<f32>, longevity: Vec<f32>, shade_tol: Vec<u32>, maturity: Vec<f32>, prob_resprout: Vec<f32>,
    anpp: Vec<f32>, bmax: Vec<f32>, bmax_eco: f32, prob_mort: Vec<f32>, prob_estab: Vec<f32>, min_rel: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Coh { sp: u32, age: f32, bio: f32, m_tot: f32, comp: f32 }

/// One site (Julia: the BaseSite and BiomassSuccession columns of one `SiteView`)
struct Site {
    eco: usize, rng: Rng, active: bool, no_establish: bool, old: usize,
    b: f32, agnpp: f32, hcr: f32, gr: f32, pym: f32, shade: u32,
    c: Vec<Coh>, mature: Vec<bool>, sprout: Vec<bool>, plant: Vec<bool>, serotiny: Vec<bool>, seed: Vec<bool>,
}

pub struct Biomass { eco: Vec<EcoP>, light: Vec<Vec<f32>>, sites: Vec<Site> }

// ---------------------------------------------------------------- the roster (Julia `_conv` of `params_from_yaml`)
fn f32of(v: &Value, what: &str) -> Result<f32, String> { Ok(SoaSet::num(v, what)? as f32) }
fn u32of(v: &Value, what: &str) -> Result<u32, String> {
    let x = SoaSet::num(v, what)?.round_ties_even();
    if !(x >= 0.0 && x <= u32::MAX as f64) { return Err(format!("InexactError: UInt32({})", crate::types::jl_float(x))); }
    Ok(x as u32)
}
/// a vector field's elements (Julia `_conv(Vector{T}, x)`)
fn items(f: &Field, what: &str) -> Result<Vec<Value>, String> {
    match f {
        Field::Global(Value::Array(a)) => Ok(a.clone()),
        Field::Global(v) => Err(format!("MethodError: {what} is {v}, not a list")),
        Field::Species(v) | Field::Eco(v) => Ok(v.clone()),
        Field::EcoSpecies(v) => Ok(v.iter().map(|r| Value::Array(r.clone())).collect()),
    }
}
fn list<T>(v: &Value, what: &str, f: fn(&Value, &str) -> Result<T, String>) -> Result<Vec<T>, String> {
    v.as_array().ok_or(format!("MethodError: {what} is {v}, not a list"))?.iter().map(|x| f(x, what)).collect()
}
fn field<'a>(set: &'a SoaSet, k: &str) -> Result<&'a Field, String> {
    set.fields.get(k).ok_or(format!("parameter '{k}' missing from the roster (expected under global, species, ecoregions or ecoregions[].species)"))
}
fn sp_vec(set: &SoaSet, k: &str) -> Result<Vec<f32>, String> { items(field(set, k)?, k)?.iter().map(|x| f32of(x, k)).collect() }
fn eco_vec(set: &SoaSet, k: &str) -> Result<Vec<Vec<f32>>, String> { items(field(set, k)?, k)?.iter().map(|x| list(x, k, f32of)).collect() }
fn at<T: Copy>(v: &[T], i: usize, what: &str) -> Result<T, String> {
    v.get(i).copied().ok_or(format!("BoundsError: attempt to access {}-element {what} at index [{}]", v.len(), i + 1))
}

/// Julia `BiomassSuccessionParams` (as `params_from_yaml` builds it) -> `generate_eco_params`, and the light table
fn eco_params(set: &SoaSet) -> Result<(Vec<EcoP>, Vec<Vec<f32>>), String> {
    let spinup = match field(set, "SPINUP_MORTALITY_FRACTION")? { Field::Global(v) => f32of(v, "SPINUP_MORTALITY_FRACTION")?, _ => return Err("MethodError: SPINUP_MORTALITY_FRACTION is no number".into()) };
    let light = eco_vec(set, "SUFFICIENT_LIGHT")?;
    let min_rel = eco_vec(set, "MIN_REL_BIOMASS")?;
    let (d, lon, mat, rsp) = (sp_vec(set, "D")?, sp_vec(set, "LONGEVITY")?, sp_vec(set, "MATURITY")?, sp_vec(set, "PROB_RESPROUT")?);
    let shade: Vec<u32> = items(field(set, "SHADE_TOL")?, "SHADE_TOL")?.iter().map(|x| u32of(x, "SHADE_TOL")).collect::<Result<_, _>>()?;
    let (s, bmax, anpp, pm, pe) = (eco_vec(set, "S")?, eco_vec(set, "B_MAX_SPP")?, eco_vec(set, "ANPP_MAX_SPP")?, eco_vec(set, "PROB_MORT_SPP")?, eco_vec(set, "PROB_ESTAB_SPP")?);
    let mut out = Vec::with_capacity(set.esi.len());
    for (e, ids) in set.esi.iter().enumerate() {
        let sl = |v: &[f32], w: &str| -> Result<Vec<f32>, String> { ids.iter().map(|&g| at(v, g - 1, w)).collect() };
        let ev = |v: &[Vec<f32>], w: &str| -> Result<Vec<f32>, String> { v.get(e).cloned().ok_or(format!("BoundsError: attempt to access {}-element {w} at index [{}]", v.len(), e + 1)) };
        let bm = ev(&bmax, "B_MAX_SPP")?;
        if bm.is_empty() { return Err("MethodError: reducing over an empty collection is not allowed; consider supplying `init` to the reducer".into()); }
        // Julia `maximum` (a NaN wins)
        let bmax_eco = bm.iter().copied().fold(f32::NEG_INFINITY, |m, x| if x.is_nan() || m.is_nan() { f32::NAN } else { m.max(x) });
        out.push(EcoP { spinup, d: sl(&d, "D")?, s: ev(&s, "S")?, longevity: sl(&lon, "LONGEVITY")?, shade_tol: ids.iter().map(|&g| at(&shade, g - 1, "SHADE_TOL")).collect::<Result<_, _>>()?,
            maturity: sl(&mat, "MATURITY")?, prob_resprout: sl(&rsp, "PROB_RESPROUT")?, anpp: ev(&anpp, "ANPP_MAX_SPP")?, bmax: bm, bmax_eco,
            prob_mort: ev(&pm, "PROB_MORT_SPP")?, prob_estab: ev(&pe, "PROB_ESTAB_SPP")?, min_rel: ev(&min_rel, "MIN_REL_BIOMASS")? });
    }
    Ok((out, light))
}

/// the roster's parameters as Julia converts them at load (errors there, as `params_from_yaml`)
pub fn check(set: &SoaSet) -> Result<(), String> { eco_params(set).map(|_| ()) }

// ---------------------------------------------------------------- the kernel
/// Julia `calculate_initial_biomass`
#[inline]
fn initial_biomass(anpp_max: f32, site_b: f32, bmax_eco: f32) -> f32 {
    let mut b = jlf32::exp(-1.6f32 * site_b / bmax_eco);
    if b > 1.0 { b = 1.0; }
    b *= anpp_max;
    if b < 2.0 { b = 2.0; }
    b
}

impl Site {
    /// Julia `add_cohort!` (BiomassSuccession)
    #[inline]
    fn add(&mut self, sp: u32, age: f32, bio: f32) {
        if age > 1.0 { self.old += 1; }
        self.c.push(Coh { sp, age, bio: bio.trunc(), m_tot: 0.0, comp: 0.0 });
    }

    /// Julia `succession_step!`
    fn succession(&mut self, t: i64, p: &EcoP) -> Result<(), String> {
        if !self.active { return Ok(()); }
        let (mut b, mut c) = (0.0f32, 0.0f32);
        let cap = 1.0f32 - self.hcr;
        for x in self.c.iter_mut() {
            x.age += 1.0;
            let age = x.age; let sp = x.sp as usize - 1; let bio = x.bio;
            b += bio;
            let mut comp = jlf32::pow(bio, 0.95f32);
            if comp < 1.0 { comp = 1.0; }
            c += comp;
            x.comp = comp;
            x.m_tot = bio;
            let max_age = at(&p.longevity, sp, "LONGEVITY")?;
            if age < max_age {
                let mut f = jlf32::exp(p.d[sp] * (age / max_age - 1.0));
                if t <= 0 { f += p.spinup; }
                if f < 1.0 { x.m_tot *= f; }
            }
        }
        let (mut new_b, mut agnpp, mut b_act) = (0.0f32, 0.0f32, 0.0f32);
        self.mature.iter_mut().for_each(|m| *m = false);
        let mut last = self.c.len(); let mut i = 0;
        while i < last {
            let Coh { age, bio, sp, .. } = self.c[i]; let sp = sp as usize - 1;
            let b_max = at(&p.bmax, sp, "B_MAX_SPP")? * cap;
            let mut b_pot = b_max - b + bio;
            if b_pot < 1.0 { b_pot = 1.0; }
            if cap >= 1.0 && b_pot < self.pym { b_pot = self.pym; }
            let b_ap = bio / b_pot;
            let b_ap_s = jlf32::pow(b_ap, at(&p.s, sp, "S")?);
            let mut anpp_act = b_ap_s * jlf32::exp(1.0 - b_ap_s);
            if anpp_act > 1.0 { anpp_act = 1.0; }
            self.c[i].comp /= c;
            let anpp_max_c = at(&p.anpp, sp, "ANPP_MAX_SPP")? * self.c[i].comp;
            anpp_act *= anpp_max_c;
            if self.gr > 0.0 { anpp_act *= 1.0 - self.gr; }
            agnpp += anpp_act;
            let mut m_bio = anpp_max_c;
            if b_ap <= 1.0 { m_bio *= (2.0f32 * b_ap) / (1.0 + b_ap); }
            if m_bio > bio { m_bio = bio; }
            if m_bio > anpp_max_c { m_bio = anpp_max_c; }
            if self.gr > 0.0 { m_bio *= 1.0 - self.gr; }
            let m_age = self.c[i].m_tot;
            anpp_act -= m_age;
            let mut anpp_act2 = anpp_act;
            if anpp_act2 < 0.0 { anpp_act2 = 0.0; }
            if anpp_act < 1.0 { anpp_act = 1.0; }
            m_bio -= m_age;
            if m_bio < 0.0 { m_bio = 0.0; }
            if m_bio > anpp_act { m_bio = anpp_act; }
            let mut m_tot = m_age + m_bio;
            if m_tot > bio { m_tot = bio; }
            if t > 0 && self.rng.f32() < at(&p.prob_mort, sp, "PROB_MORT_SPP")? { m_tot = bio; }
            self.c[i].m_tot = m_tot;
            let nbio = bio + anpp_act2 - m_tot;
            self.c[i].bio = nbio;
            if !(nbio <= 1.0e-8f32 || age >= p.longevity[sp]) {
                new_b += nbio;
                if age > 5.0 { b_act += nbio; }
                if age >= at(&p.maturity, sp, "MATURITY")? { self.mature[sp] = true; }
                i += 1;
            } else {
                if i != last - 1 { self.c.swap(i, last - 1); }
                last -= 1;
            }
        }
        self.c.truncate(last);
        let site_b_pot = p.bmax_eco - self.pym;
        if b_act > site_b_pot { b_act = site_b_pot; }
        let b_am = b_act / p.bmax_eco;
        let mut shade = 0u32;
        for &th in &p.min_rel { if b_am > th { shade += 1; } else { break; } }
        self.old = self.c.len(); self.b = new_b; self.agnpp = agnpp; self.pym = 0.0; self.shade = shade;
        Ok(())
    }

    /// Julia `sufficient_light`
    #[inline]
    fn light(&mut self, sp: usize, probs: &[f32], p: &EcoP) -> Result<bool, String> {
        let st = p.shade_tol[sp] as usize;
        let lp = st.checked_sub(1).and_then(|k| probs.get(k)).copied().ok_or(format!("BoundsError: attempt to access {}-element Vector{{Float32}} at index [{st}]", probs.len()))?;
        if lp == 0.0 { return Ok(false); }
        Ok(lp >= self.rng.f32())
    }
    /// Julia `prob_eco_establish` (= `serotiny_establish`)
    #[inline]
    fn establish(&mut self, sp: usize, p: &EcoP) -> bool { p.prob_estab[sp] == 1.0 || p.prob_estab[sp] >= self.rng.f32() }

    /// Julia `reproduction_check_step!` (seeding: `NoDispersal`)
    fn check(&mut self, p: &EcoP, light: &[Vec<f32>]) -> Result<(), String> {
        if !self.active || self.no_establish { return Ok(()); }
        let n = self.mature.len();
        let mut planting = false;
        for sp in 0..n {
            if !self.plant[sp] { continue; }
            self.plant[sp] = at(&p.prob_estab, sp, "PROB_ESTAB_SPP")? > 0.0;
            planting |= self.plant[sp];
        }
        let probs = light.get(self.shade as usize).ok_or(format!("BoundsError: attempt to access {}-element SUFFICIENT_LIGHT at index [{}]", light.len(), self.shade + 1))?;
        let mut serotiny = false;
        if !planting {
            for sp in 0..n {
                if !self.serotiny[sp] { continue; }
                self.serotiny[sp] = self.light(sp, probs, p)? && self.establish(sp, p);
                serotiny |= self.serotiny[sp];
            }
        }
        let mut resprout = false;
        if serotiny {
            self.sprout.copy_from_slice(&self.serotiny);
        } else {
            for sp in 0..n {
                if !self.sprout[sp] { continue; }
                self.sprout[sp] = self.light(sp, probs, p)? && (p.prob_resprout[sp] == 1.0 || p.prob_resprout[sp] >= self.rng.f32());
                resprout |= self.sprout[sp];
            }
            if planting { for sp in 0..n { self.sprout[sp] |= self.plant[sp]; } }
        }
        if !(planting || serotiny || resprout) {
            for sp in 0..n {
                if self.mature[sp] { self.seed[sp] = self.light(sp, probs, p)? && self.establish(sp, p); }
            }
            self.sprout.copy_from_slice(&self.seed);
        }
        Ok(())
    }

    /// Julia `reproduction_commit_step!`
    fn commit(&mut self, p: &EcoP) -> Result<(), String> {
        let b = self.b; let mut new_b = 0.0f32;
        for sp in 0..self.sprout.len() {
            if self.sprout[sp] {
                let nbio = initial_biomass(at(&p.anpp, sp, "ANPP_MAX_SPP")?, b, p.bmax_eco);
                self.add(sp as u32 + 1, 1.0, nbio);
                new_b += nbio;
            }
        }
        self.b += new_b;
        for v in [&mut self.sprout, &mut self.plant, &mut self.serotiny, &mut self.seed] { v.iter_mut().for_each(|x| *x = false); }
        Ok(())
    }
}

impl SoaPlugin for Biomass {
    fn new(cx: &RunCtx, sites: &[SiteInit], _warnings: &mut Vec<String>) -> Result<Self, String> {
        let set = cx.ps.soa.as_ref().ok_or("not a Biomass Succession parameter set")?;
        let (eco, light) = eco_params(set)?;
        let mut out = Vec::with_capacity(sites.len());
        for s in sites {
            let n = set.esi.get(s.eco - 1).map_or(0, |v| v.len());
            let mut x = Site { eco: s.eco, rng: Rng::keyed(&[&cx.seed.to_string(), &s.plot_id.to_string(), "site"]), active: true, no_establish: !cx.establishment, old: 0,
                b: 0.0, agnpp: 0.0, hcr: 0.0, gr: 0.0, pym: 0.0, shade: 1, c: Vec::with_capacity(s.cohorts.len() + n),
                mature: vec![false; n], sprout: vec![false; n], plant: vec![false; n], serotiny: vec![false; n], seed: vec![false; n] };
            for &(esp, age, agb) in &s.cohorts { x.add(esp as u32, age as f32, agb as f32); }
            out.push(x);
        }
        Ok(Biomass { eco, light, sites: out })
    }
    fn step(&mut self, t: i64) -> Result<(), String> {
        for s in self.sites.iter_mut() {
            let p = &self.eco[s.eco - 1];
            s.succession(t, p)?;
            s.check(p, &self.light)?;
            s.commit(p)?;
        }
        Ok(())
    }
    fn n_sites(&self) -> usize { self.sites.len() }
    fn eco(&self, i: usize) -> usize { self.sites[i].eco }
    fn live(&self, i: usize) -> usize { self.sites[i].c.len() }
    fn cohort(&self, i: usize, k: usize) -> (usize, f64, f64) { let c = self.sites[i].c[k]; (c.sp as usize, c.age as f64, c.bio as f64) }
    fn remove(&mut self, i: usize, k: usize) { let s = &mut self.sites[i]; s.c.swap_remove(k); s.old = s.old.min(s.c.len()); }
    fn set_bio(&mut self, i: usize, k: usize, bio: f64) { self.sites[i].c[k].bio = bio as f32; }
    fn add(&mut self, i: usize, esp: usize, age: f64, bio: f64) { self.sites[i].add(esp as u32, age as f32, bio as f32); }
    fn refresh(&mut self, i: usize) { let s = &mut self.sites[i]; s.b = s.c.iter().fold(0.0f64, |a, c| a + c.bio as f64) as f32; }
}
