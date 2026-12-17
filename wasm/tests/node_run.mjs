// The golden cases run on the .wasm itself under Node: every case's answer written to <out>/<name>.json, which `GOLDEN_ANSWERS=<out>` makes
// tests/golden.rs compare (the same comparison as the native run). With --bench: one run of 200 map stands x 50 years, timed.
//   node wasm/tests/node_run.mjs <pan_engine.wasm> <out dir> [--bench]
import fs from "node:fs"; import path from "node:path"; import zlib from "node:zlib"; import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url)); const golden = path.join(here, "..", "golden");
const [wasmFile, out, flag] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmFile), {});
const X = instance.exports; const enc = new TextEncoder(); const dec = new TextDecoder();
const put = (bytes) => { const p = X.pan_alloc(bytes.length); new Uint8Array(X.memory.buffer, p, bytes.length).set(bytes); return p; };
const answer = (p) => JSON.parse(dec.decode(new Uint8Array(X.memory.buffer, p, X.pan_len())));
const call = (req) => { const b = enc.encode(JSON.stringify(req)); const p = put(b); const a = answer(X.pan_call(p, b.length)); X.pan_free(p, b.length); return a; };
const load = (name, bytes) => { const n = enc.encode(name); const pn = put(n); const pb = put(bytes); const a = answer(X.pan_load(pn, n.length, pb, bytes.length)); X.pan_free(pn, n.length); X.pan_free(pb, bytes.length); return a; };
const read = (f) => f.endsWith(".gz") ? zlib.gunzipSync(fs.readFileSync(f)) : fs.readFileSync(f);
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]);
const tdir = path.join(golden, "tables");
for (const f of walk(tdir).sort()) { const name = path.relative(tdir, f).replace(/\\/g, "/").replace(/\.gz$/, ""); const a = load(name, read(f)); if (!a.ok) throw new Error(`${name}: ${a.error}`); }
fs.mkdirSync(out, { recursive: true });
const cases = walk(path.join(golden, "cases")).sort().map((f) => JSON.parse(read(f).toString()));
const loadParams = (c) => call({ op: "load_params", yaml: read(path.join(tdir, c.yaml)).toString() });
if (flag === "--bench") {
  // BENCH_CASES: the two cases whose stands are run (default HBAD4P's; "bs_grow_fl,bs_grow_ga" for Biomass Succession), with the first one's parameter set
  const [cn, gn] = (process.env.BENCH_CASES || "grow_fl,grow_ga_warm").split(",");
  const c = cases.find((x) => x.name === cn); const g = cases.find((x) => x.name === gn); const lp = loadParams(c);
  const base = [...c.request.plots, ...g.request.plots].filter((p) => p.cohorts && p.cohorts.length > 0); const plots = [];
  const NS = Number(process.env.BENCH_STANDS || 200);
  for (let i = 0; plots.length < NS; i++) plots.push({ ...base[i % base.length], cn: `bench:${i}`, stand: `${i}` });
  const req = { op: "simulate", plugin: c.request.plugin || "hbad4p", params_id: lp.result.params_id, plots, plan: { cycles: 10, period: 5, actions: [] }, seed: 1 };
  let best = Infinity;
  for (let k = 0; k < Number(process.env.BENCH_RUNS || 2); k++) {
    const t0 = performance.now(); const a = call(req); const t = (performance.now() - t0) / 1000;
    if (!a.ok) throw new Error(a.error);
    best = Math.min(best, t); console.log(`${NS} stands x 50 years: ${t.toFixed(2)} s (${Object.keys(a.result.plots).length} stands answered)`);
  }
  console.log(`best ${best.toFixed(2)} s; for 200 stands ${(best * 200 / NS).toFixed(2)} s`);
  console.log(`wasm size ${fs.statSync(wasmFile).size} bytes`);
} else {
  for (const c of cases) {
    const lp = loadParams(c); const t0 = performance.now();
    const a = c.op === "load_params" ? lp : call({ ...c.request, ...(lp.ok ? { params_id: lp.result.params_id } : {}) });
    fs.writeFileSync(path.join(out, c.name + ".json"), JSON.stringify(a));
    console.log(`${c.name.padEnd(22)} ${a.ok ? "ok" : "error"} ${((performance.now() - t0) / 1000).toFixed(2)} s`);
  }
}
