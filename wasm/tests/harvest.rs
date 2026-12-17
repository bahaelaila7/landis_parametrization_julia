//! The harvest generators (rx.rs, bau.rs, bau_cycle.rs) against the Julia's numbers: wasm/golden/harvest/*.json, made by wasm/golden/make_harvest.jl.
//! Accepted: every number within a relative 1e-6 (absolute 1e-6 under 1), the same events, the same words.
use pan_engine::bau::{self, XV};
use pan_engine::rx::{self, RxInputs, RxModel, RxSet};
use pan_engine::types::*;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

fn root() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf() }
fn read(p: std::path::PathBuf) -> Vec<u8> { std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())) }
fn golden(name: &str) -> Value { serde_json::from_slice(&read(root().join("golden").join("harvest").join(format!("{name}.json")))).expect("golden json") }
fn data(name: &str) -> Value { serde_json::from_slice(&read(root().join("..").join(name))).expect("data json") }
fn tables() -> pan_engine::data::State {
    let mut s = pan_engine::data::State::default();
    for (k, f) in [("harvest_rx.json", "data/harvest_rx_gafl.json"), ("bau_gafl.json", "data/bau_harvest_gafl.json"), ("bau_r4.json", "data/bau_harvest_r4.json"),
                   ("outline.json", "data/gafl_outline.json"), ("bau_verify.json", "results/bau_verify.json")] {
        s.tables.insert(k.to_string(), read(root().join("..").join(f)));
    }
    s
}

// ---- comparing: numbers within 1e-6 (relative, absolute under 1); NaN, Inf as the golden files write them

/// a number as the golden files write it
fn f(x: f64) -> Value { if x.is_nan() { "NaN".into() } else if x.is_infinite() { (if x > 0.0 { "Inf" } else { "-Inf" }).into() } else { json!(x) } }
fn fnum(v: &Value) -> f64 { match v { Value::String(s) if s == "NaN" => f64::NAN, Value::String(s) if s == "Inf" => f64::INFINITY, Value::String(s) if s == "-Inf" => f64::NEG_INFINITY, Value::Null => f64::NAN, v => v.as_f64().unwrap_or(f64::NAN) } }
fn fv(v: &Value) -> Vec<f64> { v.as_array().map(|a| a.iter().map(fnum).collect()).unwrap_or_default() }

#[derive(Default)]
struct Cmp { n: usize, worst: f64, at: String, errs: Vec<String> }
impl Cmp {
    fn num(&mut self, a: f64, b: f64, path: &str) {
        self.n += 1;
        if a.is_nan() && b.is_nan() || a == b { return; }
        let d = (a - b).abs() / b.abs().max(1.0);
        if d > self.worst { self.worst = d; self.at = path.to_string(); }
        if !(d <= 1e-6) { self.errs.push(format!("{path}: {a} against {b}")); }
    }
    /// `a` ours, `b` the Julia's
    fn val(&mut self, a: &Value, b: &Value, path: &str) {
        let isnum = |v: &Value| v.is_number() || matches!(v, Value::String(s) if s == "NaN" || s == "Inf" || s == "-Inf");
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                let mut kx: Vec<&String> = x.keys().collect(); kx.sort(); let mut ky: Vec<&String> = y.keys().collect(); ky.sort();
                if kx != ky { self.errs.push(format!("{path}: keys {kx:?} against {ky:?}")); return; }
                for (k, v) in x { self.val(v, &y[k], &format!("{path}.{k}")); }
            }
            (Value::Array(x), Value::Array(y)) => {
                if x.len() != y.len() { self.errs.push(format!("{path}: {} items against {}", x.len(), y.len())); return; }
                for (i, (p, q)) in x.iter().zip(y).enumerate() { self.val(p, q, &format!("{path}[{i}]")); }
            }
            (Value::Null, q) if q == "NaN" => self.n += 1,
            (p, q) if isnum(p) && isnum(q) => self.num(fnum(p), fnum(q), path),
            (Value::Bool(p), Value::Number(q)) | (Value::Number(q), Value::Bool(p)) => self.num(if *p { 1.0 } else { 0.0 }, q.as_f64().unwrap_or(f64::NAN), path),
            (p, q) => { self.n += 1; if p != q { self.errs.push(format!("{path}: {p} against {q}")); } }
        }
    }
    fn done(&self, what: &str) {
        println!("{what}: {} numbers and words, largest difference {:.3e}{}", self.n, self.worst, if self.at.is_empty() { String::new() } else { format!(" ({})", self.at) });
        assert!(self.errs.is_empty(), "{what}: {} differences:\n{}", self.errs.len(), self.errs.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
    }
}

// ---- the rules as make_harvest.jl writes them

fn rule_d(r: &rx::RxRule) -> Value {
    let mut ranges: Vec<Value> = r.ranges.iter().map(|&(c, lo, hi)| json!([rx::RX_COLUMNS[c], f(lo), f(hi)])).collect();
    ranges.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
    json!({"name": r.name, "ranges": ranges, "planted": r.planted, "type_in": r.type_in, "type_not": r.type_not, "state_in": r.state_in, "state_not": r.state_not,
           "rate": r.rate, "share": r.share.map(f), "from": r.from, "take": r.take, "edited": r.edited})
}
fn set_d(s: &RxSet, brief: bool) -> Value {
    if brief { return json!({"name": s.name, "kinds": s.kinds, "rules": s.rules.iter().map(|r| json!([r.name, r.edited, r.rate])).collect::<Vec<_>>(), "edited": s.edited}); }
    json!({"name": s.name, "kinds": s.kinds, "rules": s.rules.iter().map(rule_d).collect::<Vec<_>>(), "edited": s.edited,
           "areas": s.areas.iter().map(|(a, t)| (a.clone(), json!(t))).collect::<Map<_, _>>()})
}
fn model_d(m: &RxModel, show: &[String], brief: bool) -> Value {
    json!({"classes": show.iter().map(|o| (o.clone(), json!(m.classes[o].iter().map(|s| set_d(s, brief)).collect::<Vec<_>>()))).collect::<Map<_, _>>(),
           "planting": show.iter().map(|o| (o.clone(), m.planting[o].iter().map(|(b, p)| (b.clone(), json!({"share": p.share, "species": p.species}))).collect::<Map<_, _>>().into())).collect::<Map<_, Value>>(),
           "trees_per_acre": m.trees_per_acre, "survival_percent": m.survival_percent, "none_years": m.none_years, "sizes": m.sizes, "about": m.about})
}
fn strs(v: &Value) -> Vec<String> { v.as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect()).unwrap_or_default() }
fn obj(v: Value) -> Obj { v.as_object().cloned().unwrap_or_default() }

fn walk<'a>(x: &'a mut Value, path: &[Value]) -> &'a mut Value {
    match path.split_first() { None => x, Some((Value::Number(n), rest)) => walk(&mut x[n.as_u64().unwrap_or(0) as usize], rest), Some((k, rest)) => walk(&mut x[k.as_str().unwrap_or_default()], rest) }
}
/// the file with a case's owner classes, format and sizes; the run's own classes (given, or an edit of a file class)
fn case_input(raw: &Value, c: &Value) -> (Value, Option<Value>) {
    let mut j = raw.clone();
    if !c["oc"].is_null() { j["owner_classes"] = c["oc"].clone(); }
    if !c["format"].is_null() { j["format"] = c["format"].clone(); }
    if !c["sizes"].is_null() { j["removal_sizes"] = json!({"lower_edges_in": c["sizes"]}); }
    let mut classes = if c["classes"].is_null() { None } else { Some(c["classes"].clone()) };
    if let Some(e) = c.get("edit").filter(|e| !e.is_null()) {
        let class = e["class"].as_str().unwrap_or_default();
        let mut x = raw["owner_classes"][class].clone();
        for pv in e["set"].as_array().cloned().unwrap_or_default() { *walk(&mut x, pv[0].as_array().map(Vec::as_slice).unwrap_or(&[])) = pv[1].clone(); }
        if !e["perm"].is_null() {
            let p = walk(&mut x, e["perm"][0].as_array().map(Vec::as_slice).unwrap_or(&[])); let old = p.clone();
            *p = Value::Array(e["perm"][1].as_array().cloned().unwrap_or_default().iter().map(|i| old[i.as_u64().unwrap_or(0) as usize].clone()).collect());
        }
        let mut cl = Map::new(); cl.insert(class.to_string(), x); classes = Some(cl.into());
    }
    (j, classes)
}

#[test]
fn rules() {
    let raw = data("data/harvest_rx_gafl.json"); let g = golden("rx_rules"); let mut c = Cmp::default();
    for case in g.as_array().expect("cases") {
        let name = case["name"].as_str().unwrap_or_default();
        let (j, classes) = case_input(&raw, case);
        let ours = match rx::rx_parse(&j, classes.as_ref()) {
            Ok(m) => model_d(&m, &case["answer"]["classes"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(), case["brief"].as_bool().unwrap_or(false)),
            Err(e) => json!({"error": e}),
        };
        c.val(&ours, &case["answer"], name);
    }
    c.done("the rules: the file, edited classes, refused inputs");
}

fn inputs(x: &Value) -> RxInputs {
    RxInputs { cols: [0, 1, 2, 3, 4, 5, 6].map(|i| fnum(&x[rx::RX_COLUMNS[i]])), planted: x["planted"].as_bool().unwrap_or(false),
               forest_type: x["forest_type"].as_str().unwrap_or_default().into(), state: x["state"].as_str().unwrap_or_default().into() }
}

#[test]
fn steps() {
    let raw = data("data/harvest_rx_gafl.json"); let m = rx::rx_parse(&raw, None).expect("the file"); let g = golden("rx_steps"); let mut c = Cmp::default();
    let grid = m.about["grid"].as_object().cloned().unwrap_or_default();
    for (i, k) in g["file"].as_array().expect("cases").iter().enumerate() {
        let sets = &m.classes[k["owner"].as_str().unwrap_or_default()];
        let fac = rx::rx_factors(sets, k["l4"].as_str().unwrap_or_default(), k["site"].as_str().unwrap_or_default());
        let xs = rx::rx_snap(&inputs(&k["x"]), &grid);
        let st = rx::rx_steps(sets, &xs, k["period"].as_i64().unwrap_or(0), fnum(&k["mult"]), m.none_years, &fac);
        let kr: Vec<Value> = (0..4).map(|j| rx::rx_kind_rule(sets, &st[0].0, j).map_or(Value::Null, |r| r.name.clone().into())).collect();
        let ours = json!({"snapped": xs.cols.map(f), "fac": fac, "steps": st.iter().map(|(i, h)| json!([i, h])).collect::<Vec<_>>(), "kind_rules": kr});
        let want = json!({"snapped": k["snapped"], "fac": k["fac"], "steps": k["steps"], "kind_rules": k["kind_rules"]});
        c.val(&ours, &want, &format!("file case {i}"));
    }
    let mut j = raw.clone(); j["owner_classes"] = g["made"]["oc"].clone();
    let ml = rx::rx_parse(&j, None).expect("made");
    let rules = &ml.classes["family"][0].rules;
    for (i, k) in g["made"]["cases"].as_array().expect("cases").iter().enumerate() {
        let x = inputs(&k["x"]);
        let (h, at) = rx::rx_period(rules, &x, k["period"].as_i64().unwrap_or(0), fnum(&k["mult"]), 99.0);
        c.val(&json!({"H": h, "at": at, "match": rx::rx_match(rules, &x)}), &json!({"H": k["H"], "at": k["at"], "match": k["match"]}), &format!("made case {i}"));
    }
    c.done("matching, steps, factors, the grid");
}

#[test]
fn pieces() {
    let g = golden("rx_pieces"); let mut c = Cmp::default();
    for (i, k) in g["fill"].as_array().expect("fill").iter().enumerate() {
        let ours = match rx::rx_fill(&fv(&k["metric"]), &fv(&k["weight"]), fnum(&k["target"])) { Ok(v) => json!(v), Err(e) => json!({"error": e}) };
        c.val(&ours, &k["answer"], &format!("fill {i}"));
    }
    for (i, k) in g["weights"].as_array().expect("weights").iter().enumerate() {
        let soft: Vec<bool> = k["soft"].as_array().map(|a| a.iter().map(|x| x.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
        let take: Vec<Vec<f64>> = k["take"].as_array().map(|a| a.iter().map(fv).collect()).unwrap_or_default();
        let ours = match rx::rx_table_weights(&strs(&k["species"]), &soft, &fv(&k["dbh"]), &fv(&k["metric"]), &fv(&k["edges"]), &take) { Ok(v) => json!(v), Err(e) => json!({"error": e}) };
        c.val(&ours, &k["answer"], &format!("weights {i}"));
    }
    for (i, k) in g["draws"].as_array().expect("draws").iter().enumerate() {
        let h: Vec<[f64; 4]> = k["H"].as_array().map(|a| a.iter().map(|x| { let v = fv(x); [v[0], v[1], v[2], v[3]] }).collect()).unwrap_or_default();
        let (u1, u2) = (fnum(&k["u1"]), fnum(&k["u2"]));
        c.val(&json!({"step": rx::rx_draw_step(&h, u1, u2), "one": rx::rx_draw(&h[0], u1, u2)}), &json!({"step": k["step"], "one": k["one"]}), &format!("draw {i}"));
    }
    let mut j = data("data/harvest_rx_gafl.json");
    for (o, v) in g["planting"]["oc"].as_object().expect("oc") { j["owner_classes"][o] = v.clone(); }
    let m = rx::rx_parse(&j, None).expect("planting model");
    for (i, k) in g["planting"]["cases"].as_array().expect("planting").iter().enumerate() {
        let known: Vec<i64> = k["known"].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
        let a = rx::rx_planting(&m, k["owner"].as_str().unwrap_or_default(), k["soft"].as_bool().unwrap_or(false), fnum(&k["u1"]), fnum(&k["u2"]), &|x| known.contains(&x));
        c.val(&json!(a), &k["answer"], &format!("planting {i}"));
    }
    c.done("which trees, the draws, planting");
}

fn bau_x(x: &Value) -> HashMap<String, XV> {
    x.as_object().expect("x").iter().map(|(k, v)| (k.clone(), match v {
        Value::Bool(b) => XV::B(*b), Value::String(s) if !["NaN", "Inf", "-Inf"].contains(&s.as_str()) => XV::S(s.clone()), v => XV::N(fnum(v)) })).collect()
}

#[test]
fn survival_model() {
    let g = golden("bau_pieces"); let t = tables(); let mut c = Cmp::default();
    let verify: Value = serde_json::from_slice(&t.tables["bau_verify.json"]).expect("verify");
    for (name, file) in [("r4", "bau_r4.json"), ("gafl", "bau_gafl.json")] {
        let k = &g[name];
        let m = bau::load_bau_model(&serde_json::from_slice(&t.tables[file]).expect("model"), file).expect("model");
        let st = bau::bau_selftest(&m).expect("self-test");
        assert!(st < 1e-8, "{name}: the file's test rows: {st}");
        c.num(st, fnum(&k["selftest"]), &format!("{name} self-test"));
        c.val(&json!(m.about), &k["about"], &format!("{name} about"));
        c.val(&json!(m.order), &k["order"], &format!("{name} order"));
        c.val(&json!(bau::bau_said(&m, if k["verify_file"].as_bool() == Some(true) { Some(&verify) } else { None })), &k["said"], &format!("{name} said"));
        c.val(&json!(m.edges), &k["edges"], name);
        c.val(&json!(m.takes.iter().map(|(o, ks)| (o.clone(), ks.iter().map(|(kk, w)| (kk.clone(), json!({"shares": w.shares, "take": w.take}))).collect::<Map<_, _>>().into())).collect::<Map<_, Value>>()), &k["takes"], &format!("{name} takes"));
        c.val(&json!(m.removal), &k["removal"], &format!("{name} removal"));
        c.val(&json!(m.planted_share), &k["planted_share"], &format!("{name} planted share"));
        c.val(&json!([m.species_region, m.trees_per_acre, m.survival_percent]), &json!([k["species_region"], k["trees_per_acre"], k["survival_percent"]]), name);
        for (i, cs) in k["cases"].as_array().expect("cases").iter().enumerate() {
            let x = bau_x(&cs["x"]); let (age, year) = (fnum(&cs["age"]), cs["year"].as_i64().unwrap_or(0));
            let (lvl, lm) = (cs["level"].as_str().unwrap_or_default(), fnum(&cs["logmult"]));
            let per = |fun: &dyn Fn(&bau::BauKind) -> f64| m.order.iter().map(|kk| (kk.clone(), f(fun(&m.kinds[kk])))).collect::<Map<_, _>>();
            let k0 = &m.kinds[&m.order[0]];
            let ours = json!({"static": per(&|kk| bau::bau_static(kk, &x).expect("static")), "log_rate": per(&|kk| bau::bau_log_rate(kk, &x, age, year).expect("rate")),
                "year_part": per(&|kk| bau::bau_year(kk, Some(year), lvl, lm)), "year_none": per(&|kk| bau::bau_year(kk, None, lvl, lm)),
                "field": bau::bau_field(k0, fnum(&cs["x"]["lat"]), fnum(&cs["x"]["lon"])), "along_age": bau::bau_along(&k0.age, age)});
            let want = json!({"static": cs["static"], "log_rate": cs["log_rate"], "year_part": cs["year_part"], "year_none": cs["year_none"], "field": cs["field"], "along_age": cs["along_age"]});
            c.val(&ours, &want, &format!("{name} case {i}"));
        }
    }
    let rings = bau::outline(&t).expect("outline");
    for (i, p) in g["covered"].as_array().expect("covered").iter().enumerate() {
        c.val(&json!(bau::bau_covered(&rings, fnum(&p["lat"]), fnum(&p["lon"]))), &p["answer"], &format!("covered {i}"));
    }
    for (i, p) in g["groups"].as_array().expect("groups").iter().enumerate() {
        let (code, soft, sym) = (p["code"].as_i64().unwrap_or(0), p["soft"].as_bool().unwrap_or(false), p["sym"].as_str().unwrap_or_default());
        c.val(&json!([bau::bau_group(code, soft), bau::bau_group_sym(code, soft, sym)]), &json!([p["group"], p["group_sym"]]), &format!("group {i}"));
    }
    for (i, p) in g["leading"].as_array().expect("leading").iter().enumerate() {
        let gs = strs(&p["groups"]); let gr: Vec<&str> = gs.iter().map(String::as_str).collect();
        let l = bau::bau_leading(&gr, &fv(&p["w"]), &fv(&p["h"]), fnum(&p["ba"]));
        c.val(&json!({"leading": l.leading, "leading_share": f(l.leading_share), "leading_ba": f(l.leading_ba), "leading_height": f(l.leading_height)}), &p["answer"], &format!("leading {i}"));
    }
    for (i, p) in g["all_trees"].as_array().expect("all trees").iter().enumerate() {
        let a: Vec<(f64, f64, f64, bool)> = p["A"].as_array().map(|a| a.iter().map(|x| (fnum(&x[0]), fnum(&x[1]), fnum(&x[2]), x[3].as_bool().unwrap_or(false))).collect()).unwrap_or_default();
        let (d, h, s) = bau::bau_all_trees(&a);
        c.val(&json!({"all_dia": f(d), "all_height": f(h), "all_softwood": f(s)}), &p["answer"], &format!("all trees {i}"));
    }
    c.done("the survival model's pieces");
}

// ---- the runs' parts: stand-in stands with fixed states that record every cut and planting

struct Fixed { rx: Vec<rx::RxState>, bau: Vec<bau::BauState>, calls: Vec<Value> }
impl Stands for Fixed {
    fn rx_state(&self, u: usize) -> rx::RxState { self.rx[u] }
    fn bau_state(&self, u: usize) -> bau::BauState { self.bau[u].clone() }
    fn cut(&mut self, u: usize, a: &Obj) -> Result<(), String> { self.calls.push(json!(["cut", u, a])); Ok(()) }
    fn plant(&mut self, u: usize, a: &Obj, _w: &mut Vec<String>) -> Result<(), String> { self.calls.push(json!(["plant", u, a])); Ok(()) }
}
fn plot(p: &Value) -> Plot {
    let s = |k: &str| p[k].as_str().map(str::to_string);
    let v = |k: &str| p.get(k).cloned();
    Plot { cn: s("cn").unwrap_or_default(), acres: fnum(&p["acres"]), l4: s("l4").unwrap_or_default(), site_class: p["site_class"].as_i64(), stand: s("stand"), owner: s("owner"),
           reserved: v("reserved"), state: s("state"), planted: v("planted"), planted_chance: p["planted_chance"].as_f64(), forest_type: v("forest_type"),
           stand_age: p["stand_age"].as_f64(), ..Default::default() }
}
fn meta(m: &Value) -> UnitMeta {
    let s = |k: &str| m[k].as_str().unwrap_or_default().to_string();
    UnitMeta { cn: s("cn"), key: s("key"), l3: s("l3"), l4: s("l4"), lon: fnum(&m["lon"]), lat: fnum(&m["lat"]), site_class: m["siteclcd"].as_i64().unwrap_or(0), map_stand: true, rec: None }
}
fn rx_st(v: &Value) -> rx::RxState {
    rx::RxState { ba: fnum(&v["ba"]), qmd: fnum(&v["qmd"]), height: fnum(&v["height"]), softwood_share: fnum(&v["softwood_share"]), big_ba: fnum(&v["big_ba"]), mean_age: fnum(&v["mean_age"]) }
}
fn bau_st(v: &Value) -> bau::BauState {
    bau::BauState { ba: fnum(&v["ba"]), tree_dia: fnum(&v["tree_dia"]), tree_height: fnum(&v["tree_height"]), softwood_share: fnum(&v["softwood_share"]), big_ba: fnum(&v["big_ba"]),
        mean_age: fnum(&v["mean_age"]), all_dia: fnum(&v["all_dia"]), all_height: fnum(&v["all_height"]), all_soft: fnum(&v["all_softwood"]), leading: v["leading"].as_str().unwrap_or_default().into(),
        leading_share: fnum(&v["leading_share"]), leading_ba: fnum(&v["leading_ba"]), leading_height: fnum(&v["leading_height"]) }
}
fn rx_unit_d(b: &rx::RxUnit) -> Value {
    json!({"age": f(b.age), "since": b.since, "planted": b.planted, "forest_type": b.forest_type, "state": b.state, "owner": b.owner, "reserved": b.reserved,
           "cut0": f(b.cut0), "dstrb0": f(b.dstrb0), "cut_at": b.cut_at, "l4": b.l4, "site": b.site})
}
fn bau_unit_d(b: &bau::BauUnit) -> Value {
    json!({"age": f(b.age), "since": b.since, "planted": b.planted, "forest_type": b.forest_type, "cut_before": b.cut_before, "disturbed_before": b.disturbed_before,
           "owner": b.owner, "reserved": b.reserved, "site_class": f(b.site_class), "lat": f(b.lat), "lon": f(b.lon), "taker": b.taker})
}
struct Case { plots: Vec<Plot>, meta: Vec<UnitMeta>, acres: Vec<f64>, cns: Vec<String>, act: Obj, period: i64 }
fn case_of(k: &Value) -> Case {
    let plots: Vec<Plot> = k["plots"].as_array().map(|a| a.iter().map(plot).collect()).unwrap_or_default();
    let meta: Vec<UnitMeta> = k["meta"].as_array().map(|a| a.iter().map(meta).collect()).unwrap_or_default();
    Case { acres: plots.iter().map(|p| p.acres).collect(), cns: meta.iter().map(|m| m.cn.clone()).collect(), plots, meta, act: obj(k["act"].clone()),
           period: k["period"].as_i64().unwrap_or(5) }
}
fn rx_tables(k: &Value) -> pan_engine::data::State {
    let mut t = tables();
    if k["drop_unknown"].as_bool() == Some(true) {
        let mut j = data("data/harvest_rx_gafl.json");
        if let Some(o) = j["owner_classes"].as_object_mut() { o.remove("unknown"); }
        t.tables.insert("harvest_rx.json".into(), serde_json::to_vec(&j).expect("json"));
    }
    t
}
fn known_of(k: &Value) -> HashMap<i64, String> {
    k["known"].as_object().map(|o| o.iter().map(|(a, b)| (a.parse().unwrap_or(0), b.as_str().unwrap_or_default().to_string())).collect()).unwrap_or_default()
}
/// a case of rx_runs.json run here with `seed`: (the run, the cycles' answers as the golden file writes them)
fn rx_go(k: &Value, seed: i64, c: &mut Cmp, name: &str) -> Option<(Value, Vec<Value>)> {
    let cs = case_of(k); let t = rx_tables(k);
    let mut st = Fixed { rx: k["states"].as_array().map(|a| a.iter().map(rx_st).collect()).unwrap_or_default(), bau: vec![], calls: vec![] };
    let mut w = vec![];
    let r = rx::rx_model(&t, &cs.act).and_then(|m| rx::RxRun::start(m, known_of(k), &cs.act, &cs.meta, &cs.plots, &st, &mut w, seed));
    let mut run = match r { Ok(r) => r, Err(e) => { c.val(&json!(e), &k["error"], &format!("{name} error")); return None; } };
    c.val(&json!(run.units.iter().map(rx_unit_d).collect::<Vec<_>>()), &k["units0"], &format!("{name} units"));
    c.val(&json!(w), &k["warnings0"], &format!("{name} warnings"));
    c.val(&json!(run.groups), &k["groups"], &format!("{name} groups"));
    let mut out = vec![];
    for (ci, want) in k["cycles"].as_array().map(Vec::as_slice).unwrap_or(&[]).iter().enumerate() {
        st.calls.clear(); let mut wc = vec![];
        if let Err(e) = run.cycle(&mut st, &cs.act, ci as i64, cs.period, seed, &cs.acres, &mut wc) { c.errs.push(format!("{name} cycle {ci}: {e}")); return None; }
        let (_, r) = &run.cycles[ci];
        out.push(json!({"events": r.events.iter().map(|e| e.as_ref().map(|e| json!({"kind": e.kind, "share": e.share, "planted": e.planted, "rule": e.rule}))).collect::<Vec<_>>(),
            "H": r.h, "at": r.at, "calls": st.calls, "warnings": wc,
            "units": if want["units"].is_null() { Value::Null } else { json!(run.units.iter().map(rx_unit_d).collect::<Vec<_>>()) }}));
        if ci == 0 && cs.meta.len() > 2 { run.reserve(2); }
    }
    Some((run.log(&cs.cns, &cs.acres, cs.period), out))
}

#[test]
fn prescriptions_runs() {
    let g = golden("rx_runs"); let mut c = Cmp::default(); let mut events = 0;
    for k in g.as_array().expect("runs") {
        let name = k["name"].as_str().unwrap_or_default();
        let Some((log, cycles)) = rx_go(k, k["seed"].as_i64().unwrap_or(1), &mut c, name) else { continue };
        events += cycles.iter().map(|x| x["events"].as_array().map_or(0, |a| a.iter().filter(|e| !e.is_null()).count())).sum::<usize>();
        c.val(&json!(cycles), &k["cycles"], &format!("{name} cycles"));
        c.val(&log, &k["log"], &format!("{name} log"));
    }
    println!("prescriptions: {events} cuttings");
    assert!(events > 50, "too few cuttings to test on");
    c.done("the prescriptions' runs: units, cycles, cuttings, plantings, logs");
}

fn bau_go(k: &Value, seed: i64, c: &mut Cmp, name: &str) -> Option<(Value, Vec<Value>)> {
    let cs = case_of(k); let t = tables();
    let y0: Vec<i64> = k["year0"].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
    let mut st = Fixed { rx: vec![], bau: k["states"].as_array().map(|a| a.iter().map(bau_st).collect()).unwrap_or_default(), calls: vec![] };
    let mut w = vec![];
    let mut run = match bau::BauRun::start(&t, &cs.act, &cs.meta, &cs.plots, &st, &mut w, seed) { Ok(r) => r, Err(e) => { c.val(&json!(e), &k["error"], &format!("{name} error")); return None; } };
    let ncyc = k["cycles"].as_array().map_or(1, Vec::len);
    if !k["error"].is_null() {
        let mut wc = vec![];
        let e = run.cycle(&mut st, &cs.act, 0, cs.period, seed, &cs.acres, &y0, &mut wc).err().unwrap_or_default();
        c.val(&json!(e), &k["error"], &format!("{name} error")); return None;
    }
    c.val(&json!(run.model.about["states"]), &k["model"], &format!("{name} model"));
    c.val(&json!(run.units.iter().map(bau_unit_d).collect::<Vec<_>>()), &k["units0"], &format!("{name} units"));
    c.val(&json!(w), &k["warnings0"], &format!("{name} warnings"));
    c.val(&json!(run.groups), &k["groups"], &format!("{name} groups"));
    let mut out = vec![];
    for ci in 0..ncyc {
        st.calls.clear(); let mut wc = vec![];
        if let Err(e) = run.cycle(&mut st, &cs.act, ci as i64, cs.period, seed, &cs.acres, &y0, &mut wc) { c.errs.push(format!("{name} cycle {ci}: {e}")); return None; }
        let (_, ev, h) = &run.cycles[ci];
        out.push(json!({"events": ev.iter().map(|e| e.as_ref().map(|e| json!({"kind": e.kind, "share": e.share, "planted": e.planted}))).collect::<Vec<_>>(),
            "H": h, "calls": st.calls, "units": if ci + 1 == ncyc { json!(run.units.iter().map(bau_unit_d).collect::<Vec<_>>()) } else { Value::Null }}));
    }
    Some((run.log(&cs.cns, &cs.acres, cs.period), out))
}

#[test]
fn survival_model_runs() {
    let g = golden("bau_runs"); let mut c = Cmp::default(); let mut events = 0;
    for k in g.as_array().expect("runs") {
        let name = k["name"].as_str().unwrap_or_default();
        let Some((log, cycles)) = bau_go(k, k["seed"].as_i64().unwrap_or(1), &mut c, name) else { continue };
        events += cycles.iter().map(|x| x["events"].as_array().map_or(0, |a| a.iter().filter(|e| !e.is_null()).count())).sum::<usize>();
        c.val(&json!(cycles), &k["cycles"], &format!("{name} cycles"));
        if !k["log"].is_null() { c.val(&log, &k["log"], &format!("{name} log")); }
    }
    println!("survival model: {events} cuttings");
    assert!(events > 50, "too few cuttings to test on");
    c.done("the survival model's runs: units, cycles, cuttings, plantings, logs");
}

#[test]
fn runs_as_one() {
    let g = golden("runs_misc"); let mut c = Cmp::default();
    let (rxr, baur) = (golden("rx_runs"), golden("bau_runs"));
    for s in g["summary"].as_array().expect("summary") {
        let i = s["case"].as_u64().unwrap_or(0) as usize;
        let logs: Vec<Value> = s["seeds"].as_array().expect("seeds").iter().filter_map(|sd| {
            let mut quiet = Cmp::default(); let sd = sd.as_i64().unwrap_or(1);
            if s["generator"] == "rx" { rx_go(&rxr[i], sd, &mut quiet, "summary").map(|x| x.0) } else { bau_go(&baur[i], sd, &mut quiet, "summary").map(|x| x.0) }
        }).collect();
        c.val(&bau::summary(logs), &s["answer"], &format!("summary {} {i}", s["generator"]));
    }
    // several runs' rows as their mean
    let runs: Vec<RunOut> = g["mean"]["runs"].as_array().expect("runs").iter().map(|r| RunOut {
        plots: r.as_object().expect("plots").iter().map(|(cn, p)| (cn.clone(), PlotResult { status: p["status"].as_str().unwrap_or_default().into(), message: p["message"].as_str().unwrap_or_default().into(),
            metrics: p["metrics"].as_array().map(|a| a.iter().map(|m| Metrics { year: m["year"].as_i64().unwrap_or(0), ba: fnum(&m["ba"]), tpa: fnum(&m["tpa"]), qmd: fnum(&m["qmd"]), tcuft: fnum(&m["tcuft"]),
                bdft: fnum(&m["bdft"]), rem_tcuft: fnum(&m["rem_tcuft"]), rem_bdft: fnum(&m["rem_bdft"]), carbon_total: fnum(&m["carbon_total"]), carbon_live_ag: fnum(&m["carbon_live_ag"]),
                carbon_removed: fnum(&m["carbon_removed"]), agb: fnum(&m["agb"]) }).collect()).unwrap_or_default(),
            dist: p["dist"].as_object().map(|o| o.iter().map(|(y, d)| (y.parse().unwrap_or(0), d.as_array().map(|a| a.iter().map(|e| ((e[0].as_i64().unwrap_or(0), e[1].as_i64().unwrap_or(0)), (fnum(&e[2]), fnum(&e[3])))).collect()).unwrap_or_default())).collect()).unwrap_or_default() })).collect(),
        spsym: vec![(131, "PITA".into())], warnings: vec!["w".into()], bau: None }).collect();
    let m = bau::mean_runs(runs);
    let ours: Map<String, Value> = m.plots.iter().map(|(cn, p)| (cn.clone(), json!({"status": p.status, "message": p.message,
        "metrics": p.metrics.iter().map(|x| json!({"year": x.year, "ba": x.ba, "tpa": x.tpa, "qmd": x.qmd, "tcuft": x.tcuft, "bdft": x.bdft, "rem_tcuft": x.rem_tcuft, "rem_bdft": x.rem_bdft,
            "carbon_total": x.carbon_total, "carbon_live_ag": x.carbon_live_ag, "carbon_removed": x.carbon_removed, "agb": x.agb})).collect::<Vec<_>>(),
        "dist": p.dist.iter().map(|(y, d)| (y.to_string(), json!(d.iter().map(|(k, v)| json!([k.0, k.1, v.0, v.1])).collect::<Vec<_>>()))).collect::<Map<_, _>>()}))).collect();
    c.val(&Value::Object(ours), &g["mean"]["answer"], "the runs' mean");
    assert_eq!(m.warnings, vec!["w".to_string()]);
    for (i, a) in g["actions"].as_array().expect("actions").iter().enumerate() {
        let ours = match bau::action_of(&a["plan"]) { Ok(x) => json!(x), Err(e) => json!({"error": e}) };
        c.val(&ours, &a["answer"], &format!("action {i}"));
    }
    for (i, p) in g["planted"].as_array().expect("planted").iter().enumerate() {
        let ours = match bau::unit_planted(&plot(&p["plot"]), p["seed"].as_i64().unwrap_or(1)) { Ok(x) => json!(x), Err(e) => json!({"error": e}) };
        c.val(&ours, &p["answer"], &format!("planted {i}"));
    }
    c.done("several runs as one, the plan's generator, a stand's origin");
}
