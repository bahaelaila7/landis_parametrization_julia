//! Pan's scenario engines for the browser: Biomass Succession, PnET-Succession and HBAD4P+S behind one door.
//! The door is the JSON of `tools/pan_worker.jl`: a request `{"op": ..., ...}` in, `{"ok": true, "result": ...}` or `{"ok": false, "error": "..."}` out.
//! The engine reads no file and no network: the caller gives the tables once (`load`, see data.rs) and every request carries its plots' own data.
pub mod bau;
pub mod bau_cycle;
pub mod biomass;
pub mod climate;
pub mod data;
pub mod hbad4p;
pub mod jlf32;
pub mod params;
pub mod plan;
pub mod pnet;
pub mod rng;
pub mod run_hbad4p;
pub mod run_soa;
pub mod rx;
pub mod types;
pub mod volume;
pub mod water;

use serde_json::{json, Value};

/// One request, answered. Every error is an answer, never a trap.
pub fn handle(state: &mut data::State, req: &Value) -> Value {
    let r = match req["op"].as_str().unwrap_or("") {
        "ping" => Ok(json!({"version": "pan-wasm/1", "plugins": ["biomass", "pnet", "hbad4p"]})),
        "load_params" => params::load(state, req),
        "simulate" => simulate(state, req),
        "climate_preview" => climate::preview(state, req),
        x => Err(format!("unknown op '{x}'")),
    };
    match r {
        Ok(v) => json!({"ok": true, "result": v}),
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn simulate(state: &mut data::State, req: &Value) -> Result<Value, String> {
    let ps = params::of_request(state, req)?;
    let out = if ps.is_hbad4p() { run_hbad4p::run(state, &ps, req)? } else { run_soa::run(state, &ps, req)? };
    Ok(types::answer(&ps, out))
}

// ---- the C side: the page writes the request's bytes at `pan_alloc(n)`, calls, and reads `pan_len()` bytes at the returned address ----
use std::cell::RefCell;
thread_local! {
    static STATE: RefCell<data::State> = RefCell::new(data::State::default());
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}
fn put(v: Vec<u8>) -> *const u8 {
    OUT.with(|o| { *o.borrow_mut() = v; o.borrow().as_ptr() })
}

#[no_mangle]
pub extern "C" fn pan_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}
/// # Safety
/// `p` came from `pan_alloc(n)` with the same `n`.
#[no_mangle]
pub unsafe extern "C" fn pan_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n.max(1)));
}
#[no_mangle]
pub extern "C" fn pan_len() -> usize {
    OUT.with(|o| o.borrow().len())
}
/// # Safety
/// `p` holds `n` bytes of JSON.
#[no_mangle]
pub unsafe extern "C" fn pan_call(p: *const u8, n: usize) -> *const u8 {
    let ans = match serde_json::from_slice::<Value>(std::slice::from_raw_parts(p, n)) {
        Ok(req) => STATE.with(|s| handle(&mut s.borrow_mut(), &req)),
        Err(e) => json!({"ok": false, "error": format!("the request is no JSON: {e}")}),
    };
    put(serde_json::to_vec(&ans).unwrap_or_default())
}
/// Give the engine one of its tables (data.rs): `name` and the file's bytes. Answer as `pan_call`.
/// # Safety
/// both ranges hold the bytes they say.
#[no_mangle]
pub unsafe extern "C" fn pan_load(np: *const u8, nn: usize, p: *const u8, n: usize) -> *const u8 {
    let name = String::from_utf8_lossy(std::slice::from_raw_parts(np, nn)).to_string();
    let r = STATE.with(|s| s.borrow_mut().load(&name, std::slice::from_raw_parts(p, n)));
    put(serde_json::to_vec(&match r { Ok(()) => json!({"ok": true}), Err(e) => json!({"ok": false, "error": e}) }).unwrap_or_default())
}
