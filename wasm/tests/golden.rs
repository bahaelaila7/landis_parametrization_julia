//! The golden cases (wasm/golden/make.jl): every request run here and its answer compared with the Julia's. Accepted: every metric and dist row
//! within a relative 1e-6 (absolute 1e-6 under 1), the same statuses, messages, warnings and errors. Prints the largest difference per metric.
//!   wasm/build.sh test --test golden -- --nocapture          (GOLDEN_CASE=<name> for one case; GOLDEN_ANSWERS=<dir>: the .wasm's answers, tests/node_run.mjs)
use pan_engine::data::State;
use pan_engine::handle;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

const TOL: f64 = 1e-6;
const METRICS: [&str; 11] = ["ba", "tpa", "qmd", "tcuft", "bdft", "rem_tcuft", "rem_bdft", "carbon_total", "carbon_live_ag", "carbon_removed", "agb"];

fn golden() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("golden") }
fn read(p: &Path) -> Vec<u8> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    if p.extension().is_some_and(|x| x == "gz") { let mut o = Vec::new(); flate2::read::GzDecoder::new(&b[..]).read_to_end(&mut o).expect("gzip"); o } else { b }
}
fn walk(d: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() { let p = e.path(); if p.is_dir() { walk(&p, out) } else { out.push(p) } }
}
pub fn load_tables(st: &mut State) {
    let t = golden().join("tables"); let mut fs = Vec::new(); walk(&t, &mut fs); fs.sort();
    for f in fs {
        let name = f.strip_prefix(&t).unwrap().to_string_lossy().replace('\\', "/"); let name = name.strip_suffix(".gz").unwrap_or(&name).to_string();
        st.load(&name, &read(&f)).unwrap_or_else(|e| panic!("table {name}: {e}"));
    }
}

/// a number of the Julia's answer ("NaN" / "Inf" written as text) or of the Rust's (NaN is null there)
fn num(v: &Value) -> Option<f64> {
    match v { Value::Number(n) => n.as_f64(), Value::String(s) if s == "NaN" => Some(f64::NAN), Value::String(s) if s == "Inf" => Some(f64::INFINITY),
        Value::String(s) if s == "-Inf" => Some(f64::NEG_INFINITY), Value::Null => Some(f64::NAN), _ => None }
}
/// relative difference (absolute under 1); 0 when equal (NaN = NaN)
fn rdiff(a: f64, b: f64) -> f64 { if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else if a.is_finite() && b.is_finite() { (a - b).abs() / a.abs().max(1.0) } else { f64::INFINITY } }

#[derive(Default)]
struct Report { worst: BTreeMap<String, (f64, String)>, faults: Vec<String> }
impl Report {
    fn see(&mut self, what: &str, d: f64, at: String) {
        let e = self.worst.entry(what.to_string()).or_insert((0.0, String::new()));
        if d > e.0 { *e = (d, at.clone()); }
        if d > TOL { self.faults.push(format!("{at}: {what} differs by {d:.3e}")); }
    }
    fn fault(&mut self, s: String) { self.faults.push(s); }
}

/// any JSON, numbers within the tolerance (key "what" of the report)
fn close(a: &Value, b: &Value, at: &str, what: &str, r: &mut Report) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for (k, v) in x { match y.get(k) { Some(w) => close(v, w, &format!("{at}.{k}"), what, r), None => if !v.is_null() { r.fault(format!("{at}.{k}: missing in the Rust answer")) } } }
            for k in y.keys() { if !x.contains_key(k) && !y[k].is_null() { r.fault(format!("{at}.{k}: only in the Rust answer")); } }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() { r.fault(format!("{at}: {} items, Rust {}", x.len(), y.len())); return; }
            for (i, (v, w)) in x.iter().zip(y).enumerate() { close(v, w, &format!("{at}[{i}]"), what, r); }
        }
        _ => match (num(a), num(b)) {
            (Some(p), Some(q)) if !(a.is_string() && b.is_string()) => r.see(what, rdiff(p, q), at.to_string()),
            _ => if a != b { r.fault(format!("{at}: Julia {a}, Rust {b}")); },
        },
    }
}

/// errors: the same words, but for Julia's own exceptions on types (those name Julia's types)
fn same_error(j: &str, rs: &str) -> bool {
    j == rs || ["MethodError", "KeyError", "TypeError", "InexactError", "BoundsError"].iter().any(|p| j.starts_with(p))
}

fn compare_simulate(name: &str, ja: &Value, ra: &Value, r: &mut Report) {
    let jp = ja["plots"].as_object().cloned().unwrap_or_default(); let rp = ra["plots"].as_object().cloned().unwrap_or_default();
    if jp.len() != rp.len() { r.fault(format!("{name}: {} plots, Rust {}", jp.len(), rp.len())); }
    let rsym = &ra["spsym"];
    for (cn, j) in &jp {
        let at = format!("{name} {cn}");
        let Some(x) = rp.get(cn) else { r.fault(format!("{at}: missing")); continue };
        for k in ["status", "message"] { if j[k] != x[k] { r.fault(format!("{at}: {k} Julia {}, Rust {}", j[k], x[k])); } }
        if let Some(sym) = j["spsym"].as_object() { for (k, v) in sym { if &rsym[k] != v { r.fault(format!("{at}: spsym {k} Julia {v}, Rust {}", rsym[k])); } } }
        let jm = j["metrics"].as_array().cloned().unwrap_or_default(); let xm = x["metrics"].as_array().cloned().unwrap_or_default();
        if jm.len() != xm.len() { r.fault(format!("{at}: {} metric rows, Rust {}", jm.len(), xm.len())); continue; }
        for (a, b) in jm.iter().zip(&xm) {
            if a["year"] != b["year"] { r.fault(format!("{at}: year {} vs {}", a["year"], b["year"])); }
            for m in METRICS { r.see(m, rdiff(num(&a[m]).unwrap_or(f64::NAN), num(&b[m]).unwrap_or(f64::NAN)), format!("{at} {} {m} (Julia {} Rust {})", a["year"], a[m], b[m])); }
        }
        let jd = j["dist"].as_object().cloned().unwrap_or_default(); let xd = x["dist"].as_object().cloned().unwrap_or_default();
        if jd.len() != xd.len() { r.fault(format!("{at}: dist of {} years, Rust {}", jd.len(), xd.len())); }
        for (y, rows) in &jd {
            let key = |v: &Value| (v[0].as_f64().unwrap_or(f64::NAN) as i64, v[1].as_f64().unwrap_or(f64::NAN) as i64);   // (Julia writes the row as floats)
            let mut a: BTreeMap<(i64, i64), (f64, f64)> = BTreeMap::new(); for v in rows.as_array().into_iter().flatten() { a.insert(key(v), (num(&v[2]).unwrap_or(f64::NAN), num(&v[3]).unwrap_or(f64::NAN))); }
            let mut b: BTreeMap<(i64, i64), (f64, f64)> = BTreeMap::new(); for v in xd.get(y).and_then(|v| v.as_array()).into_iter().flatten() { b.insert(key(v), (num(&v[2]).unwrap_or(f64::NAN), num(&v[3]).unwrap_or(f64::NAN))); }
            let ka: Vec<_> = a.keys().collect(); let kb: Vec<_> = b.keys().collect();
            if ka != kb {
                // a row of next to nothing on one side only is a rounding at a class edge: count it by its size
                for k in a.keys().chain(b.keys()) {
                    let (p, q) = (a.get(k).copied().unwrap_or((0.0, 0.0)), b.get(k).copied().unwrap_or((0.0, 0.0)));
                    r.see("dist", rdiff(p.0, q.0).max(rdiff(p.1, q.1)), format!("{at} {y} dist {k:?} (Julia {p:?} Rust {q:?})"));
                }
                continue;
            }
            for (k, p) in &a { let q = b[k]; r.see("dist", rdiff(p.0, q.0).max(rdiff(p.1, q.1)), format!("{at} {y} dist {k:?}")); }
        }
    }
    let jw: Vec<String> = ja["warnings"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect();
    let rw: Vec<String> = ra["warnings"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect();
    if jw != rw { r.fault(format!("{name}: warnings differ\n  Julia {jw:#?}\n  Rust  {rw:#?}")); }
    for k in ["params_name", "plugin"] { if ja["engine_info"][k] != ra["engine_info"][k] { r.fault(format!("{name}: engine_info.{k} Julia {} Rust {}", ja["engine_info"][k], ra["engine_info"][k])); } }
    close(&ja["bau"], &ra["bau"], &format!("{name} bau"), "bau log", r);
}

#[test]
fn golden_cases() {
    let mut st = State::default(); load_tables(&mut st);
    let mut cases = Vec::new(); walk(&golden().join("cases"), &mut cases); cases.sort();
    let only = std::env::var("GOLDEN_CASE").ok();
    let answers = std::env::var("GOLDEN_ANSWERS").ok();          // the answers of the .wasm under Node (tests/node_run.mjs) in place of the native run
    let mut r = Report::default(); let mut n = 0;
    for f in cases {
        let c: Value = serde_json::from_slice(&read(&f)).expect("case JSON");
        let name = c["name"].as_str().unwrap_or("?").to_string();
        if only.as_ref().is_some_and(|o| *o != name) { continue; }
        n += 1;
        let yaml = String::from_utf8(read(&golden().join("tables").join(c["yaml"].as_str().unwrap()))).unwrap();
        let t0 = std::time::Instant::now();
        let lp = handle(&mut st, &json!({"op": "load_params", "yaml": yaml}));
        let ans = if let Some(d) = &answers {
            serde_json::from_slice(&read(&Path::new(d).join(format!("{name}.json")))).expect("an answer of the .wasm")
        } else {
            match c["op"].as_str().unwrap() {
                "load_params" => lp.clone(),
                _ => {
                    let mut req = c["request"].clone();
                    if let Some(pid) = lp["result"]["params_id"].as_str() { req["params_id"] = json!(pid); }
                    handle(&mut st, &req)
                }
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        match (c.get("error"), ans["ok"].as_bool()) {
            (Some(je), Some(false)) => {
                let (je, re) = (je.as_str().unwrap_or(""), ans["error"].as_str().unwrap_or(""));
                if !same_error(je, re) { r.fault(format!("{name}: error Julia «{je}» Rust «{re}»")); }
                println!("{name:22} error as the Julia's{}", if je == re { "" } else { " (a Julia type error: words differ)" });
            }
            (Some(je), _) => r.fault(format!("{name}: the Julia fails («{je}»), the Rust answers")),
            (None, Some(true)) => {
                let (ja, ra) = (&c["answer"], &ans["result"]);
                match c["op"].as_str().unwrap() {
                    "simulate" => compare_simulate(&name, ja, ra, &mut r),
                    "climate_preview" => close(ja, ra, &name, "preview (rounded)", &mut r),
                    _ => { let mut a = ja.clone(); let mut b = ra.clone(); a["params_id"] = Value::Null; b["params_id"] = Value::Null; close(&a, &b, &name, "describe", &mut r); }
                }
                println!("{name:22} compared ({secs:.2} s)");
            }
            (None, _) => r.fault(format!("{name}: the Rust fails: {}", ans["error"])),
        }
    }
    println!("\n{n} cases. Largest relative difference (absolute under 1):");
    for (k, (d, at)) in &r.worst { println!("  {k:16} {d:.3e}   {at}"); }
    if !r.faults.is_empty() {
        let k = r.faults.len(); for x in r.faults.iter().take(60) { println!("FAULT {x}"); }
        panic!("{k} faults");
    }
}

/// One run of 200 map stands x 50 years (the golden stands, repeated), as tests/node_run.mjs --bench: the best of three.
///   wasm/build.sh test --test golden speed -- --ignored --nocapture
#[test]
#[ignore]
fn speed() {
    let mut st = State::default(); load_tables(&mut st);
    let case = |n: &str| -> Value { serde_json::from_slice(&read(&golden().join("cases").join(format!("{n}.json.gz")))).unwrap() };
    // BENCH_CASES as in tests/node_run.mjs ("bs_grow_fl,bs_grow_ga" for Biomass Succession)
    let names = std::env::var("BENCH_CASES").unwrap_or_else(|_| "grow_fl,grow_ga_warm".into()); let (an, bn) = names.split_once(',').expect("BENCH_CASES: two names");
    let (a, b) = (case(an), case(bn));
    let yaml = String::from_utf8(read(&golden().join("tables").join(a["yaml"].as_str().unwrap()))).unwrap();
    let lp = handle(&mut st, &json!({"op": "load_params", "yaml": yaml}));
    let base: Vec<Value> = a["request"]["plots"].as_array().unwrap().iter().chain(b["request"]["plots"].as_array().unwrap())
        .filter(|p| p["cohorts"].as_array().is_some_and(|c| !c.is_empty())).cloned().collect();
    let plots: Vec<Value> = (0..200).map(|i| { let mut p = base[i % base.len()].clone(); p["cn"] = json!(format!("bench:{i}")); p["stand"] = json!(i.to_string()); p }).collect();
    let req = json!({"op": "simulate", "plugin": a["request"]["plugin"].as_str().unwrap_or("hbad4p"), "params_id": lp["result"]["params_id"], "plots": plots, "plan": {"cycles": 10, "period": 5, "actions": []}, "seed": 1});
    let mut best = f64::INFINITY;
    for _ in 0..3 { let t = std::time::Instant::now(); let r = handle(&mut st, &req); assert!(r["ok"].as_bool() == Some(true), "{}", r["error"]); best = best.min(t.elapsed().as_secs_f64()); }
    println!("200 stands x 50 years (native): {best:.2} s");
}
