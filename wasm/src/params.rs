//! Parameter sets: the worker's `load_params {yaml}` (tools/pan_worker.jl `_load` / `_describe`) and the set a `simulate` names. HBAD4P rosters
//! (src/scenario_hbad4p.jl `_hbad4p_paramset`), Biomass Succession and PnET rosters (src/config/params_yaml.jl `params_from_yaml`, src/scenario.jl
//! `load_paramset`); hbad, hbad2 and hbad3p sets are not translated.
use crate::data::{State, VolEq};
use crate::hbad4p::{self, GlobP4, SpP4};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

/// Julia `HBAD4PSet`
#[derive(Clone, Debug)]
pub struct H4Set {
    pub keys: Vec<String>, pub p: Vec<SpP4>, pub g: GlobP4, pub lanemode: String,
    pub wn_median: f64, pub t_median: f64, pub calibrated: bool, pub l3: HashSet<String>, pub ceiling: f64,
}

/// Julia `ParamSet` (what the scenario run reads of it)
#[derive(Clone, Debug)]
pub struct ParamSet {
    pub id: String, pub plugin: String, pub name: String, pub description: String,
    pub region: Value, pub provenance: Value, pub warnings: Vec<String>,
    pub species: Vec<String>, pub ecos: Vec<String>,
    pub sp_index: HashMap<String, usize>,
    /// parameter species -> FIA SPCD (groups: negative synthetic codes)
    pub spcd: BTreeMap<String, i64>,
    pub h4: Option<H4Set>,
    /// a Biomass Succession or PnET roster
    pub soa: Option<SoaSet>,
    /// (tcuft, bdft) equations per species of the list (Julia `volume_eqs(ps)`; None where the table has none)
    pub voleq: Vec<(Option<VolEq>, Option<VolEq>)>,
}

impl ParamSet {
    pub fn is_hbad4p(&self) -> bool { self.h4.is_some() }
    pub fn name(&self) -> &str { &self.name }
    pub fn plugin(&self) -> &str { &self.plugin }
    pub fn id(&self) -> &str { &self.id }
    /// Julia `get(ps.spcd, sym, 0)`
    pub fn spcd(&self, sym: &str) -> i64 { self.spcd.get(sym).copied().unwrap_or(0) }
    pub fn symbols_with_codes(&self) -> Vec<(String, i64)> { self.spcd.iter().map(|(k, v)| (k.clone(), *v)).collect() }
    /// Julia `_describe`
    pub fn describe(&self) -> Value {
        json!({"params_id": self.id, "plugin": self.plugin, "name": self.name, "description": self.description, "n_species": self.species.len(),
               "n_ecos": self.ecos.len(), "region": self.region, "provenance": self.provenance, "species": self.species, "ecos": self.ecos, "warnings": self.warnings})
    }
}

/// the worker's default sets (tools/pan_worker.jl DEFAULTS), given as tables `params/<file>`
const DEFAULTS: [(&str, &str); 6] = [("biomass", "r4_biomass_v1.yaml"), ("pnet", "r4_pnet_v1.yaml"), ("hbad", "r4_hbad_v1.yaml"), ("hbad2", "r4_hbad2_v2j.yaml"),
    ("hbad3p", "r4_hbad3p_gafl.yaml"), ("hbad4p", "gafl_hbad4p.yaml")];

/// op `load_params {yaml}`
pub fn load(state: &mut State, req: &Value) -> Result<Value, String> {
    let y = req.get("yaml").and_then(|v| v.as_str()).ok_or("KeyError: key \"yaml\" not found")?;
    let ps = load_text(state, y)?; let d = ps.describe();
    state.params.insert(ps.id.clone(), Rc::new(ps));
    Ok(d)
}

/// The set a `simulate` request names (`params_id`), else the plugin's default (op_simulate)
pub fn of_request(state: &mut State, req: &Value) -> Result<Rc<ParamSet>, String> {
    let ps = match req.get("params_id").filter(|v| !v.is_null()) {
        Some(pid) => {
            let pid = pid.as_str().map(|s| s.to_string()).unwrap_or_else(|| pid.to_string());
            state.params.get(&pid).cloned().ok_or(format!("unknown params_id {pid} — upload the parameter file again (worker restarted?)"))?
        }
        None => {
            let plugin = req.get("plugin").and_then(|v| v.as_str()).unwrap_or("biomass").to_string();
            let f = DEFAULTS.iter().find(|(p, _)| *p == plugin.to_lowercase()).map(|x| x.1).unwrap_or("");
            let name = format!("params/{f}");
            let bytes = state.tables.get(&name).filter(|_| !f.is_empty()).ok_or(format!("no default parameter set for plugin '{plugin}' ({name})"))?;
            let text = String::from_utf8(bytes.clone()).map_err(|_| format!("{name} is no text"))?;
            let ps = Rc::new(load_text(state, &text)?); state.params.insert(ps.id.clone(), ps.clone()); ps
        }
    };
    if let Some(want) = req.get("plugin").filter(|v| !v.is_null()) {
        let w = want.as_str().map(|s| s.to_string()).unwrap_or_else(|| want.to_string());
        if w != ps.plugin { return Err(format!("the parameter set '{}' is for plugin '{}', but the selected engine is '{}'", ps.name, ps.plugin, w)); }
    }
    Ok(ps)
}

/// Julia `load_paramset`
pub fn load_text(state: &State, text: &str) -> Result<ParamSet, String> {
    if is_hbad4p_yaml(text) { return hbad4p_paramset(state, text); }
    soa_paramset(state, text)
}

/// One parameter of a roster, where `params_from_yaml` found it (Julia `_field_role`): the values as the YAML gives them
#[derive(Clone, Debug)]
pub enum Field { Global(Value), Species(Vec<Value>), Eco(Vec<Value>), EcoSpecies(Vec<Vec<Value>>) }

/// A Biomass Succession or PnET roster (Julia `p` of `params_from_yaml` and the `ParamSet` fields made of it). Species and ecos 1-based as Julia's.
#[derive(Clone, Debug)]
pub struct SoaSet {
    /// the whole roster, the YAML as JSON (keys as text)
    pub doc: Value,
    /// per eco: its species (global ids, 1-based) = Julia `ECO_SPECIES_IDS`
    pub esi: Vec<Vec<usize>>,
    /// per eco: global species -> eco-local index (both 1-based) = Julia `local_index`
    pub local: Vec<HashMap<usize, usize>>,
    /// eco name -> eco (1-based)
    pub eco_index: HashMap<String, usize>,
    pub species_map: HashMap<String, String>,
    pub eco_mapping: Value,
    /// the plugin's parameters by name (the struct's fields but the three id fields)
    pub fields: HashMap<String, Field>,
    /// the HBAD v1 translation per global species (0-based), Julia `ps.hb.priors.sp`
    pub prior: Vec<crate::data::Prior>,
}

impl SoaSet {
    /// Julia `_gsp(ps, eco, esp)`: the global species (1-based) of eco-local species `esp` of eco `eco`
    #[inline] pub fn gsp(&self, eco: usize, esp: usize) -> usize { self.esi[eco - 1][esp - 1] }
    /// a parameter's values as f64 numbers, per Julia `_conv` (text numbers parsed); `what` names it in errors
    pub fn num(v: &Value, what: &str) -> Result<f64, String> {
        match v { Value::Number(n) => n.as_f64().ok_or(format!("{what}: no number")), Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Value::String(s) => num(v).or_else(|| s.trim().parse::<f64>().ok()).ok_or(format!("ArgumentError: cannot parse \"{s}\" as Float64")),
            _ => Err(format!("MethodError: {what} is {v}, not a number")) }
    }
}

/// The fields of each roster's struct, in their order (src/plugins/*/params.jl: `BiomassSuccessionParams`, `PnETParams`), but the id fields
const BS_FIELDS: [&str; 13] = ["SPINUP_MORTALITY_FRACTION", "SUFFICIENT_LIGHT", "MIN_REL_BIOMASS", "D", "LONGEVITY", "SHADE_TOL", "MATURITY", "PROB_RESPROUT",
    "S", "B_MAX_SPP", "ANPP_MAX_SPP", "PROB_MORT_SPP", "PROB_ESTAB_SPP"];
const PNET_FIELDS: [&str; 9] = ["PFT", "LONGEVITY", "MaxFracFol", "FrActWd", "SLWmax", "TOwood", "PsnAgeRed", "FolN", "RD_MULT"];

fn jstr(v: &Value) -> String { v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()) }

/// Julia `load_paramset` for a biomass or pnet roster (`params_from_yaml`, then the set's indexes, the HBAD translation and the species codes)
fn soa_paramset(state: &State, text: &str) -> Result<ParamSet, String> {
    let docs = yaml_rust2::YamlLoader::load_from_str(text).map_err(|e| format!("YAML: {e}"))?;
    let doc = docs.first().map(yaml_to_json).unwrap_or(Value::Null);
    let h = doc.get("pan_params").ok_or("not a Pan parameter file: missing the `pan_params` header")?;
    let pl = h.get("plugin").map(jstr).unwrap_or_default(); let low = pl.to_lowercase();
    let plugin = if ["biomass", "biomasssuccession", "bs"].contains(&low.as_str()) { "biomass" } else if ["pnet", "pnet-succession"].contains(&low.as_str()) { "pnet" }
        else if ["hbad", "hbad-succession", "hbad2", "hbad-v2", "hbad3p", "hbad-3p"].contains(&low.as_str()) {
            return Err(format!("the plugin '{pl}' does not run in the browser: only HBAD4P, Biomass Succession and PnET parameter sets do"));
        } else { return Err(format!("unknown plugin '{pl}' in pan_params header (biomass | pnet | hbad | hbad2 | hbad3p)")); };
    let fv = h.get("format_version").map(|v| num(v).unwrap_or(f64::NAN)).unwrap_or(1.0);
    if !(fv <= 1.0) { return Err(format!("format_version {} is newer than this Pan (1)", fv as i64)); }
    let spe = doc.get("species").and_then(|v| v.as_array()).ok_or("KeyError: key \"species\" not found")?;
    let ecos = doc.get("ecoregions").and_then(|v| v.as_array()).ok_or("KeyError: key \"ecoregions\" not found")?;
    let empty = json!({}); let glob = doc.get("global").filter(|v| !v.is_null()).unwrap_or(&empty);
    let species: Vec<String> = spe.iter().map(|s| s.get("name").map(jstr).ok_or("KeyError: key \"name\" not found")).collect::<Result<_, _>>()?;
    let mut spidx: HashMap<String, usize> = HashMap::new(); for (k, s) in species.iter().enumerate() { spidx.insert(s.clone(), k + 1); }
    let eco_list: Vec<String> = ecos.iter().map(|e| e.get("name").map(jstr).ok_or("KeyError: key \"name\" not found")).collect::<Result<_, _>>()?;
    let rows = |e: &Value| -> Vec<Value> { e.get("species").and_then(|v| v.as_array()).cloned().unwrap_or_default() };
    let mut esi = Vec::new();
    for e in ecos {
        let mut ids = Vec::new();
        for r in rows(e) { let n = r.get("species").map(jstr).ok_or("KeyError: key \"species\" not found")?; ids.push(*spidx.get(&n).ok_or(format!("KeyError: key \"{n}\" not found"))?); }
        esi.push(ids);
    }
    let names: &[&str] = if plugin == "biomass" { &BS_FIELDS } else { &PNET_FIELDS };
    let mut fields = HashMap::new(); let mut missing: Option<&str> = None;
    for &f in names {
        let has = |d: &Value| d.get(f).is_some();
        let v = if let Some(g) = glob.get(f) { Field::Global(g.clone()) }
            else if !spe.is_empty() && spe.iter().all(has) { Field::Species(spe.iter().map(|s| s[f].clone()).collect()) }
            else if !ecos.is_empty() && ecos.iter().all(has) { Field::Eco(ecos.iter().map(|e| e[f].clone()).collect()) }
            else if ecos.iter().all(|e| rows(e).iter().all(has)) { Field::EcoSpecies(ecos.iter().map(|e| rows(e).iter().map(|r| r[f].clone()).collect()).collect()) }
            else { if missing.is_none() { missing = Some(f); } continue; };
        fields.insert(f.to_string(), v);
    }
    if let Some(f) = missing { return Err(format!("parameter '{f}' missing from the roster (expected under global, species, ecoregions or ecoregions[].species)")); }
    let mut warnings = Vec::new();
    if let Some(Field::Global(sl)) = fields.get("SUFFICIENT_LIGHT") {
        let a = sl.as_array().cloned().unwrap_or_default();
        if !(a.len() == 6 && a.iter().all(|r| r.as_array().is_some_and(|x| x.len() == 5))) { warnings.push("SUFFICIENT_LIGHT should be 6 shade classes × 5 tolerance classes".into()); }
        let c = a.last().and_then(|r| r.as_array()).and_then(|r| r.last()).map(|x| SoaSet::num(x, "SUFFICIENT_LIGHT")).transpose()?.ok_or("BoundsError: SUFFICIENT_LIGHT is empty")? as f32;
        if c != 0.5 { warnings.push(format!("SUFFICIENT_LIGHT corner (tolerance 5, shade class 5) is {c}; the recommended value is 0.5 (no growing space under the deepest shade)")); }
    }
    let mut species_map = HashMap::new();
    if let Some(m) = doc.get("species_map").and_then(|v| v.as_object()) {
        for (k, v) in m { species_map.insert(k.clone(), jstr(v)); }
        for (k, v) in m { let v = jstr(v); if !spidx.contains_key(&v) { warnings.push(format!("species_map: {k} → {v}, but {v} is not a parameter species")); } }
    }
    let tr = state.trans.as_ref().ok_or("the table hbad_translation.json is not loaded (the cohorts' trees per ha, QMD and height)")?;
    let prior = species.iter().map(|s| tr.prior(s)).collect::<Result<Vec<_>, _>>()?;
    let mut spcd = BTreeMap::new(); let mut k = 0;
    for s in &species { let c = state.code_of(s); spcd.insert(s.clone(), if c > 0 { c } else { k -= 1; k }); }
    let sp_index: HashMap<String, usize> = species.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
    let eco_index: HashMap<String, usize> = eco_list.iter().enumerate().map(|(i, s)| (s.clone(), i + 1)).collect();
    let local = esi.iter().map(|ids| ids.iter().enumerate().map(|(j, &g)| (g, j + 1)).collect()).collect();
    let voleq = species.iter().map(|s| (crate::volume::voleq_for(state, s, spcd[s], "tcuft"), crate::volume::voleq_for(state, s, spcd[s], "bdft"))).collect();
    let st = |k: &str| h.get(k).map(jstr).unwrap_or_default();
    let set = SoaSet { doc: doc.clone(), esi, local, eco_index, species_map, eco_mapping: doc.get("eco_mapping").filter(|v| !v.is_null()).cloned().unwrap_or(json!({})), fields, prior };
    if plugin == "biomass" { crate::biomass::check(&set)?; }
    if plugin == "pnet" { crate::pnet::check(&set)?; }
    Ok(ParamSet { id: format!("{:016x}", crate::rng::key64(&[text])), plugin: plugin.into(), name: st("name"), description: st("description"),
        region: h.get("region").cloned().unwrap_or(json!({})), provenance: h.get("provenance").cloned().unwrap_or(json!({})), warnings, species, ecos: eco_list,
        sp_index, spcd, h4: None, soa: Some(set), voleq })
}

/// Julia `_hbad4p_yaml`: a line `plugin: hbad4p` (quoted or not)
fn is_hbad4p_yaml(text: &str) -> bool {
    text.lines().any(|l| {
        let t = l.trim();
        t.strip_prefix("plugin:").map(|r| { let r = r.trim(); r == "hbad4p" || r == "\"hbad4p\"" || r == "hbad4p\"" || r == "\"hbad4p" }).unwrap_or(false)
    })
}

/// YAML as JSON (keys as text)
pub fn yaml_to_json(y: &yaml_rust2::Yaml) -> Value {
    use yaml_rust2::Yaml;
    match y {
        Yaml::Real(s) => match y.as_f64() { Some(x) => json_f64(x), None => Value::String(s.clone()) },
        Yaml::Integer(i) => Value::from(*i),
        Yaml::String(s) => Value::String(s.clone()),
        Yaml::Boolean(b) => Value::Bool(*b),
        Yaml::Array(a) => Value::Array(a.iter().map(yaml_to_json).collect()),
        Yaml::Hash(h) => {
            let mut m = Map::new();
            for (k, v) in h {
                let key = match k { Yaml::String(s) | Yaml::Real(s) => s.clone(), Yaml::Integer(i) => i.to_string(), Yaml::Boolean(b) => b.to_string(), _ => format!("{k:?}") };
                m.insert(key, yaml_to_json(v));
            }
            Value::Object(m)
        }
        _ => Value::Null,
    }
}
/// a float as JSON (not finite: kept as text, JSON has no such number)
fn json_f64(x: f64) -> Value { serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::String(format!("{x}"))) }

fn num(v: &Value) -> Option<f64> {
    match v { Value::Number(n) => n.as_f64(), Value::String(s) => match s.as_str() { ".inf" | ".Inf" | "+.inf" => Some(f64::INFINITY), "-.inf" | "-.Inf" => Some(f64::NEG_INFINITY), ".nan" | ".NaN" => Some(f64::NAN), _ => None }, _ => None }
}

/// Julia `_hbad4p_paramset`
fn hbad4p_paramset(state: &State, text: &str) -> Result<ParamSet, String> {
    let docs = yaml_rust2::YamlLoader::load_from_str(text).map_err(|e| format!("YAML: {e}"))?;
    let doc = docs.first().map(yaml_to_json).unwrap_or(Value::Null);
    let h = doc.get("pan_params").ok_or("KeyError: key \"pan_params\" not found")?;
    let fv = h.get("format_version").map(|v| num(v).unwrap_or(f64::NAN)).unwrap_or(1.0);
    if !(fv <= 1.0) { return Err(format!("format_version {} is newer than this Pan (1)", fv as i64)); }
    let rows = doc.get("keys").and_then(|v| v.as_array()).ok_or("KeyError: key \"keys\" not found")?;
    let mut keys = Vec::new();
    for r in rows { keys.push(r.get("name").map(|v| v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string())).ok_or("KeyError: key \"name\" not found")?); }
    if keys.iter().collect::<HashSet<_>>().len() != keys.len() { return Err("hbad4p roster: a key is listed twice".into()); }
    let need = |d: &Value, f: &str, what: &str| -> Result<f64, String> {
        match d.get(f) { Some(v) => num(v).ok_or(format!("hbad4p roster: {what} has no number for {f}")), None => Err(format!("hbad4p roster: {what} has no value for {f}")) }
    };
    let mut p = Vec::new();
    for r in rows {
        let what = format!("key {}", r.get("name").and_then(|v| v.as_str()).unwrap_or(""));
        let v: Vec<f64> = hbad4p::SPP4_FIELDS.iter().map(|f| need(r, f, &what)).collect::<Result<_, _>>()?;
        p.push(SpP4 { ln_eps: v[0], ln_f: v[1], hmax: v[2], st: v[3], longevity: v[4], tref: v[5] });
    }
    let glob = doc.get("global").cloned().unwrap_or(Value::Null);
    if doc.get("global").is_none() { return Err("KeyError: key \"global\" not found".into()); }
    let mut gv = Vec::new();
    for f in hbad4p::GLOB_FIELDS.iter() {
        gv.push(if (*f == "βS" || *f == "βSm") && glob.get(*f).is_none() { 0.0 } else { need(&glob, f, "global")? });
    }
    let g = GlobP4::from_vec(&gv);
    if !(keys.iter().any(|k| k == "_S") && keys.iter().any(|k| k == "_H")) {
        return Err("hbad4p roster: the group keys _S and _H are needed (every species without its own key goes to one of them)".into());
    }
    let w = doc.get("water").filter(|v| !v.is_null()).cloned().unwrap_or(json!({}));
    let region = h.get("region").cloned().unwrap_or(json!({}));
    let lanemode = doc.get("lanes").map(|v| v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string())).unwrap_or("sym".into());
    let getf = |d: &Value, k: &str, def: f64| -> Result<f64, String> { match d.get(k) { None => Ok(def), Some(v) => num(v).ok_or(format!("{k} is no number")) } };
    let getb = |d: &Value, k: &str| -> bool { d.get(k).and_then(|v| v.as_bool()).unwrap_or(false) };
    let ceiling = match doc.get("density_ceiling").filter(|v| !v.is_null()).and_then(|d| d.get("sdi")).filter(|v| !v.is_null()) {
        None => f64::INFINITY, Some(c) => num(c).ok_or("density_ceiling.sdi is no number")?,
    };
    let l3: HashSet<String> = region.get("l3").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_str().map(|s| s.to_string()).unwrap_or_else(|| x.to_string())).collect()).unwrap_or_default();
    let set = H4Set { keys: keys.clone(), p, g, lanemode: lanemode.clone(), wn_median: getf(&w, "wn_median", 0.9)?, t_median: getf(&w, "t_median", 18.0)?,
        calibrated: getb(h, "calibrated"), l3, ceiling };
    if !(set.ceiling > 0.0) { return Err(format!("hbad4p roster: density_ceiling.sdi is {}: not a density", crate::types::jl_float(set.ceiling))); }
    hbad4p::lanes(&lanemode)?;
    let mut warnings = Vec::new();
    if !set.calibrated {
        warnings.push(if getb(h, "fitted") {
            format!("HBAD4P: this parameter set is a fit that was not accepted as a calibration (its optimizer seeds do not reach the same fit); it is not a calibration. It was fitted to changes over 5 to 10 years; over longer spans its stands grow past the basal area that stands hold ({}), so read levels beyond thirty years as high and compare runs rather than read one",
                if set.ceiling.is_finite() { format!("its density ceiling, SDI {}, holds only the densest", crate::types::jl_float(set.ceiling)) } else { "it has no density ceiling".to_string() })
        } else { "HBAD4P: this parameter set is a warm start from HBAD3P, not a calibration; its projections are for testing the engine only".to_string() });
    }
    let mut spcd = BTreeMap::new(); let mut k = 0;
    for s in &keys { let c = state.code_of(s); spcd.insert(s.clone(), if c > 0 { c } else { k -= 1; k }); }
    let sp_index: HashMap<String, usize> = keys.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
    let voleq = keys.iter().map(|s| (crate::volume::voleq_for(state, s, spcd[s], "tcuft"), crate::volume::voleq_for(state, s, spcd[s], "bdft"))).collect();
    let st = |k: &str| h.get(k).map(|v| v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string())).unwrap_or_default();
    Ok(ParamSet { id: format!("{:016x}", crate::rng::key64(&[text])), plugin: "hbad4p".into(), name: st("name"), description: st("description"),
        region, provenance: h.get("provenance").cloned().unwrap_or(json!({})), warnings, species: keys.clone(), ecos: vec!["GAFL".into()], sp_index, spcd, h4: Some(set), soa: None, voleq })
}
