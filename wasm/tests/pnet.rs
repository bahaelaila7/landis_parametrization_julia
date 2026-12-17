//! PnET-Succession piece by piece against the Julia (wasm/golden/make_pnet.jl -> wasm/golden/pnet/*.json.gz): soils, the set's parameters,
//! the equations, the cohort start from a biomass, the climate array, and whole years of stands with cuts, plantings and removals.
//! Accepted: every number within a relative 1e-6 (absolute under 1), the same words.
//!   wasm/build.sh test --test pnet -- --nocapture
use pan_engine::pnet::{self, Cohort, MonthWork, Site};
use pan_engine::rng::Rng;
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};

fn root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("..") }
fn golden(name: &str) -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("golden").join("pnet").join(format!("{name}.json.gz"));
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut s = String::new(); flate2::read::GzDecoder::new(&b[..]).read_to_string(&mut s).expect("gzip");
    serde_json::from_str(&s).expect("json")
}
/// a number of the golden file ("NaN", "Inf" as text)
fn f(v: &Value) -> f64 {
    match v { Value::Number(n) => n.as_f64().unwrap_or(f64::NAN), Value::String(s) if s == "Inf" => f64::INFINITY, Value::String(s) if s == "-Inf" => f64::NEG_INFINITY,
              Value::Bool(b) => if *b { 1.0 } else { 0.0 }, _ => f64::NAN }
}
fn fs(v: &Value) -> Vec<f64> { v.as_array().map(|a| a.iter().map(f).collect()).unwrap_or_default() }

#[derive(Default)]
struct Cmp { n: usize, worst: f64, at: String, errs: Vec<String> }
impl Cmp {
    fn num(&mut self, ours: f64, want: f64, at: &str) {
        self.n += 1;
        let d = if ours == want || (ours.is_nan() && want.is_nan()) { 0.0 } else if ours.is_finite() && want.is_finite() { (ours - want).abs() / want.abs().max(1.0) } else { f64::INFINITY };
        if d > self.worst { self.worst = d; self.at = format!("{at} (Rust {ours}, Julia {want})"); }
        if d > 1e-6 && self.errs.len() < 40 { self.errs.push(format!("{at}: Rust {ours}, Julia {want}")); }
    }
    fn nums(&mut self, ours: &[f64], want: &Value, at: &str) {
        let w = fs(want);
        if ours.len() != w.len() { self.errs.push(format!("{at}: {} numbers, Julia {}", ours.len(), w.len())); return; }
        for (i, (a, b)) in ours.iter().zip(&w).enumerate() { self.num(*a, *b, &format!("{at}[{i}]")); }
    }
    fn word(&mut self, ours: &str, want: &Value, at: &str) {
        self.n += 1;
        if want.as_str() != Some(ours) { self.errs.push(format!("{at}: Rust «{ours}», Julia {want}")); }
    }
    fn done(&self, what: &str) {
        println!("{what}: {} numbers and words, largest difference {:.3e} ({})", self.n, self.worst, self.at);
        assert!(self.errs.is_empty(), "{} differences:\n{}", self.errs.len(), self.errs.join("\n"));
    }
}

#[test]
fn soils() {
    let g = golden("soils"); let mut c = Cmp::default();
    for t in g["textures"].as_array().expect("textures") { c.nums(&pnet::saxton_rawls(t[0].as_str().unwrap()).expect("texture"), &t[1], t[0].as_str().unwrap()); }
    c.nums(&pnet::saxton_rawls("loam").expect("loam"), &g["lower"], "loam");
    c.word(&pnet::saxton_rawls("peat").err().unwrap_or_default(), &g["unknown"], "peat");
    for t in g["theta"].as_array().expect("theta") {
        let x = fs(&t[0]); let (v, r) = pnet::saxton_rawls_theta(x[0], x[1], x[2]);
        let mut o = v.to_vec(); o.push(r as f64); c.nums(&o, &t[1], &format!("theta {x:?}"));
    }
    c.done("soils");
}

fn yaml_doc(text: &str) -> Value {
    let y = yaml_rust2::YamlLoader::load_from_str(text).expect("yaml");
    pan_engine::params::yaml_to_json(&y[0])
}
fn params() -> (pnet::Params, Vec<pnet::EcoParams>) {
    let text = std::fs::read_to_string(root().join("results/params_yaml/r4_pnet_v1.yaml")).expect("yaml file");
    let p = pnet::Params::from_doc(&yaml_doc(&text)).expect("params");
    let e = pnet::eco_params(&p, &pnet::Const::default()).expect("eco params");
    (p, e)
}
fn ep_vec(e: &pnet::EcoParams, k: &str) -> Vec<f64> {
    match k { "folN" => e.foln.clone(), "maxfracfol" => e.maxfracfol.clone(), "fracfol" => e.fracfol.clone(), "fracfolshape" => e.fracfolshape.clone(),
        "fractwd" => e.fractwd.clone(), "slwmax" => e.slwmax.clone(), "slwdel" => e.slwdel.clone(), "tofol" => e.tofol.clone(), "towood" => e.towood.clone(),
        "amaxa" => e.amaxa.clone(), "amaxb" => e.amaxb.clone(), "halfsat" => e.halfsat.clone(), "k" => e.k.clone(), "psnagered" => e.psnagered.clone(),
        "psntmin" => e.psntmin.clone(), "psntopt" => e.psntopt.clone(), "psntmax" => e.psntmax.clone(), "leafonmint" => e.leafonmint.clone(),
        "h1" => e.h1.clone(), "h2" => e.h2.clone(), "h3" => e.h3.clone(), "h4" => e.h4.clone(), "fracbelowg" => e.fracbelowg.clone(),
        "longevity" => e.longevity.clone(), "maxlai" => e.maxlai.clone(), "initbiomass" => e.initbiomass.clone(), "rd_mult" => vec![e.rd_mult],
        _ => panic!("field {k}") }
}

#[test]
fn set_parameters() {
    let g = golden("params"); let mut c = Cmp::default();
    let (p, eps) = params();
    assert_eq!(json!(p.species_list), g["species"]); assert_eq!(json!(p.eco_list), g["ecos"]); assert_eq!(json!(p.eco_species_ids), g["esi"]);
    let v = |x: &Vec<f32>| x.iter().map(|&y| y as f64).collect::<Vec<_>>();
    c.nums(&p.pft.iter().map(|&x| x as f64).collect::<Vec<_>>(), &g["pft"], "PFT");
    for (k, x) in [("longevity", &p.longevity), ("maxfracfol", &p.maxfracfol), ("fractwd", &p.fractwd), ("slwmax", &p.slwmax), ("towood", &p.towood),
                   ("psnagered", &p.psnagered), ("rd_mult", &p.rd_mult)] { c.nums(&v(x), &g[k], k); }
    for (e, row) in p.foln.iter().enumerate() { c.nums(&v(row), &g["foln"][e], &format!("FolN {e}")); }
    for (e, ep) in eps.iter().enumerate() {
        for (k, want) in g["eco"][e].as_object().expect("eco") { let o = ep_vec(ep, k); if want.is_array() { c.nums(&o, want, &format!("eco {e} {k}")); } else { c.num(o[0], f(want), &format!("eco {e} {k}")); } }
    }
    for m in g["max_lai"].as_array().expect("max_lai") { let x = fs(m); c.num(pnet::max_lai(x[0], x[1], x[2], x[3]), x[4], "max_lai"); }
    let text = std::fs::read_to_string(root().join("results/params_yaml/r4_pnet_v1.yaml")).expect("yaml file");
    for e in g["errors"].as_array().expect("errors") {
        let t = text.replacen(e[0].as_str().unwrap(), e[1].as_str().unwrap(), 1);
        assert_ne!(t, text, "the edit {} finds nothing", e[0]);
        let ours = pnet::Params::from_doc(&yaml_doc(&t)).err();
        match e[2].as_str() { None => assert!(ours.is_none(), "Rust refuses «{ours:?}», the Julia takes it ({})", e[1]),
                              Some(w) => c.word(&ours.unwrap_or_default(), &json!(w), &format!("roster with {}", e[1])) }
    }
    c.done("the set's parameters, the eco cells' resolved ones, refused rosters");
}

#[test]
fn equations() {
    let g = golden("equations"); let mut c = Cmp::default();
    let (_, eps) = params(); let ep = &eps[g["eco"].as_u64().unwrap() as usize - 1]; let cst = pnet::Const::default();
    for r in g["dtemp"].as_array().unwrap() { let x = fs(r); c.num(pnet::dtemp_response(x[0], x[1], x[2], x[3]), x[4], "dtemp"); }
    for r in g["sp_month"].as_array().unwrap() {
        let x = fs(&Value::Array(r.as_array().unwrap()[..7].to_vec()));
        let m = pnet::sp_month(ep, &cst, x[0] as usize - 1, x[1], x[2], x[3], x[4], x[5], x[6]);
        c.nums(&[m.ftemp, m.dvpd, m.jh2o, m.basefrac, m.q10f, m.maintf], &r[7], &format!("sp_month {x:?}"));
    }
    for r in g["lai_sub"].as_array().unwrap() { let x = fs(r); c.num(pnet::lai_sub(x[0], x[1], x[2], x[3] as usize, x[4]), x[5], &format!("lai_sub {x:?}")); }
    for r in g["press_head"].as_array().unwrap() { let x = fs(r); c.num(pnet::press_head(x[0], 0.45, 2.1, 5.3), x[1], "press_head"); }
    for r in g["fwater"].as_array().unwrap() { let x = fs(r); c.num(pnet::fwater_of(0.0, 4.0, 111.0, 152.0, x[0]), x[1], "fwater"); }
    for r in g["vpd"].as_array().unwrap() { let x = fs(r); c.num(pan_engine::climate::vpd_kpa(x[0], x[1]), x[2], "vpd"); }
    for r in g["daylength"].as_array().unwrap() {
        let (mut hr, mut ra) = ([0.0; 12], [0.0; 12]); pnet::daylength_ra(f(&r[0]), &mut hr, &mut ra);
        c.nums(&hr, &r[1], "daylength"); c.nums(&ra, &r[2], "radiation");
    }
    for r in g["par"].as_array().unwrap() { let x = fs(r); c.num(pnet::par_daytime(x[0], x[1], x[2]), x[3], "par"); }
    let mut exact = 0; let mut n = 0;
    for r in g["pow"].as_array().unwrap() { let x = fs(r); let o = pnet::jpow(x[0], x[1]); c.num(o, x[2], &format!("pow {} ^ {}", x[0], x[1])); n += 1; if o == x[2] { exact += 1; } }
    println!("x^y: {exact} of {n} to the bit");
    c.done("the equations");
}

#[test]
fn cohort_starts() {
    let g = golden("starts"); let mut c = Cmp::default();
    let (_, eps) = params(); let ep = &eps[g["eco"].as_u64().unwrap() as usize - 1];
    for r in g["starts"].as_array().unwrap() {
        let x = fs(r); let (tb, un) = pnet::solve_total_biomass(x[1], ep, x[0] as usize - 1);
        c.num(tb, x[2], &format!("species {} target {}", x[0], x[1])); c.num(un as i32 as f64, x[3], "unreachable");
        c.num(pnet::reported_of_tb(tb, ep, x[0] as usize - 1), x[4], "reported");
    }
    c.done("the cohort start from a biomass");
}

fn climate() -> pnet::Climate {
    let g = golden("climate");
    let years: Vec<i64> = g["years"].as_array().unwrap().iter().map(|y| y.as_i64().unwrap()).collect();
    let raw = &g["raw"];
    pnet::build_climate(g["ids"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect(), &years,
                        |cl, v, y, m| f(&raw[cl][v][y][m]), &fs(&g["co2"]))
}

#[test]
fn climate_array() {
    let g = golden("climate"); let mut c = Cmp::default(); let cl = climate();
    for cc in 0..2 { for y in 0..cl.ny { for m in 0..12 {
        let o: Vec<f64> = (0..pnet::N_DV).map(|v| cl.at(v, m, y, cc)).collect();
        c.nums(&o, &g["D"][cc][y][m], &format!("D clim {cc} year {y} month {}", m + 1));
    } } }
    c.done("the climate array");
}

fn cohort_row(k: &Cohort) -> Vec<f64> {
    vec![k.species as f64, k.age as f64, k.bio as f64, k.tbio as f64, k.bmax as f64, k.fol as f64, k.nsc as f64, k.clp as f64, k.cgs as f64, k.lastlai as f64,
         k.adjff as f64, k.fradsum as f64, k.fradn as f64, k.growm as f64, k.idx as f64, k.laisum as f64, k.fradm as f64, k.gpp_m as f64, k.folresp_m as f64,
         k.netpsn_m as f64, k.transp_m as f64, k.acc_net as f64, k.acc_maint as f64, k.acc_folsen as f64, k.acc_turn as f64]
}
fn scalars(s: &Site) -> Vec<f64> {
    vec![s.b as f64, s.soil_water as f64, s.snowpack as f64, s.canopy_lai_prev as f64, s.subcanopy_par as f64, (s.clim + 1) as f64, s.cal_year0 as f64, s.lat as f64,
         s.soil_por as f64, s.soil_fc as f64, s.soil_wp as f64, s.soil_a as f64, s.soil_b as f64, s.rooting_depth as f64]
}
fn site_cmp(c: &mut Cmp, s: &Site, want: &Value, at: &str) {
    c.nums(&scalars(s), &want["scalars"], &format!("{at} scalars"));
    let wc = want["cohorts"].as_array().unwrap();
    if wc.len() != s.c.len() { c.errs.push(format!("{at}: {} cohorts, Julia {}", s.c.len(), wc.len())); return; }
    for (k, (a, b)) in s.c.iter().zip(wc).enumerate() { c.nums(&cohort_row(a), b, &format!("{at} cohort {}", k + 1)); }
}

#[test]
fn stands() {
    let g = golden("stands"); let mut c = Cmp::default();
    let (_, eps) = params(); let cst = pnet::Const::default(); let cl = climate();
    let seed = g["seed"].as_i64().unwrap();
    let mut sites: Vec<Site> = vec![];
    for (inp, st) in g["input"].as_array().unwrap().iter().zip(g["start"].as_array().unwrap()) {
        let pid = inp["plot_id"].as_i64().unwrap();
        let mut s = Site { eco: inp["eco"].as_u64().unwrap() as usize, clim: 0, cal_year0: 0, lat: 0.0, soil_por: 0.0, soil_fc: 0.0, soil_wp: 0.0, soil_a: 0.0, soil_b: 0.0,
                           rooting_depth: 0.0, soil_water: 0.0, snowpack: 0.0, canopy_lai_prev: 0.0, subcanopy_par: 0.0, b: 0.0,
                           rng: Rng::keyed(&[&seed.to_string(), &pid.to_string(), "site"]),
                           // make_sites' order (age descending, species, biomass): as the Julia put them
                           c: st["cohorts"].as_array().unwrap().iter().map(|r| { let x = fs(r); pnet::new_cohort(x[0] as usize, x[1] as f32, x[2] as f32) }).collect() };
        let lat = f(&inp["lat"]); let lat = if lat.is_nan() { 33.0 } else { lat as f32 };
        let cid = inp["clim"].as_u64().unwrap() as usize - 1; let y0 = inp["year0"].as_i64().unwrap() as i16;
        match inp["soil"].as_array() {
            Some(_) => { let v = fs(&inp["soil"]); pnet::init_site(&mut s, cid, y0, lat, "LOAM", v[3], Some([v[0], v[1], v[2]])).unwrap(); }
            None => { pnet::init_site(&mut s, cid, y0, lat, "LOAM", cst.root_depth_base, None).unwrap(); }
        }
        site_cmp(&mut c, &s, st, &format!("start site {pid}"));
        sites.push(s);
    }
    let ops = g["ops"].as_array().unwrap();
    let months = g["months"].as_array().unwrap(); let mut mi = 0;
    let mut scr = pnet::Scratch::default();
    for (t0, want) in g["years"].as_array().unwrap().iter().enumerate() {
        let t = t0 as i64 + 1;
        for op in ops.iter().filter(|o| o[0].as_i64() == Some(t)) {
            let s = &mut sites[op[2].as_u64().unwrap() as usize - 1];
            let k = if op[3].as_i64() == Some(-1) { s.c.len() } else { op[3].as_u64().unwrap() as usize };
            match op[1].as_str().unwrap() {
                "remove" => { s.c.swap_remove(k - 1); }
                "set_bio" => { let b = (s.c[k - 1].bio as f64 * f(&op[4])) as f32; pnet::set_cohort_bio(&mut s.c[k - 1], b); }
                _ => s.c.push(pnet::new_cohort(op[3].as_u64().unwrap() as usize, f(&op[4]) as f32, f(&op[5]) as f32)),
            }
        }
        for (i, s) in sites.iter_mut().enumerate() {
            let ep = &eps[s.eco - 1];
            let mut got: Vec<(usize, Vec<Vec<f64>>, Vec<f64>)> = vec![];
            let mut cb = |m: usize, cs: &[Cohort], w: &MonthWork| {
                if t <= 2 { got.push((m, cs.iter().map(cohort_row).collect(), vec![w.water, w.par_layer, w.snowpack, w.melt_in, w.pe, w.gpe])); }
            };
            pnet::site_year(s, t, ep, &cst, &cl, &mut scr, &mut cb).unwrap();
            for (m, rows, w) in got {
                let wm = &months[mi]; mi += 1;
                assert_eq!((wm[0].as_i64(), wm[1].as_u64(), wm[2].as_u64()), (Some(t), Some(i as u64 + 1), Some(m as u64)), "the months' order");
                let at = format!("year {t} site {} month {m}", i + 1);
                let wc = wm[3].as_array().unwrap();
                if wc.len() != rows.len() { c.errs.push(format!("{at}: {} cohorts, Julia {}", rows.len(), wc.len())); continue; }
                for (k, (a, b)) in rows.iter().zip(wc).enumerate() { c.nums(a, b, &format!("{at} cohort {}", k + 1)); }
                c.nums(&w, &wm[4], &format!("{at} water, light, snow"));
            }
            site_cmp(&mut c, s, &want[i], &format!("year {t} site {}", i + 1));
        }
    }
    assert_eq!(mi, months.len(), "months compared");
    c.num(scr.unreachable as f64, f(&g["unreachable"]), "cohorts started above the peak");
    c.done("whole years of five stands (cuts, plantings, removals; the months of the first two years)");
}
