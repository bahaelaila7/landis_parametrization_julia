# The scenario engines in the browser (WebAssembly)

The user's word (2026-12-17): Biomass Succession, PnET and HBAD4P+S translated to WebAssembly, and Forest Explorer's simulations and reports run from
GitHub Pages, with no server; all of the local Explorer but the engines FVSjl and HBAD 1 to 3. **One engine first, then the rest of the Explorer's
functions, then the other two.** First: HBAD4P+S.

## Why HBAD4P+S first
One kernel file (589 lines) with its own path (473). It starts from the stands' own tree tables, which is what the page opens on, and needs no inventory
plot. PnET: about 1,400 lines, starts from the plots' cohorts, and has no establishment.

## Why Rust
No garbage collector, 64-bit floats and speed near the native one; the compiler makes `.wasm` with no other tool. Compiling the Julia itself
to WebAssembly is not ready for code of this size. The compiler is in `<workspace>/.tools/rust`; `wasm/build.sh` builds, `wasm/build.sh test` tests.

## The parts
| Part | Where | Who |
|---|---|---|
| the door, the draws, the shared types | `wasm/src/{lib,rng,types}.rs` | set |
| tables, parameter sets, climate, water, volumes, kernel, run | `wasm/src/{data,params,plan,climate,water,volume,hbad4p,run_hbad4p}.rs` | engine part |
| the harvest generators | `wasm/src/{rx,bau,bau_cycle}.rs` | harvest part |
| the data bundles and the page | Forest Explorer, branch `forest-explorer-stream` | page part |
| Biomass Succession, PnET | `wasm/src/{biomass,pnet,run_soa}.rs` | after the page works |

## Rules of the translation
1. **The Julia is the truth**: same formulas, same order of operations, same defaults, same warnings' words. A fault found in the Julia is reported, not mended quietly.
2. **The engine reads no file.** Tables come once through `pan_load`; what belongs to a place (soil, site class, owner, ecoregion) comes with each plot.
3. **Draws by a key** (`src/keyed_draws.jl` = `wasm/src/rng.rs`): Julia's `hash` changes between its versions, so it cannot be repeated here. The
   Julia of this branch draws by the same key, so that the two can be compared draw by draw. This changes the draws of the local engines, not their
   chances; it reaches the local Explorer only if this branch is merged.
   Keys, words joined by "|": prescriptions `seed, c, key, rx`; survival model `seed, c, key`; random stands `seed, c, plot_id, stands`; land lost
   `seed, c, plot_id, land_use_change`; origin `origin, key, seed`. A whole number 1..n is `1 + floor(n * rand)`.
4. **No trap**: a bad request is an answer `{"ok": false, "error": ...}`.

## Tables (`pan_load(name, bytes)`)
| Name | Content |
|---|---|
| `volume_eqs.csv` | `data/volume_eqs_r4.csv` |
| `co2.csv` | `data_r4/co2_annual.csv` |
| `species.json` | `{"codes": {symbol: FIA code}, "softwood": [symbols], "mass": {symbol: [a, b]}}`: what the Julia asks of FIADB's species table and of the HBAD mass allometry |
| `harvest_rx.json`, `bau_gafl.json`, `bau_r4.json`, `outline.json` | the files of `data/` |
| `climate/<L4>` | f64 little endian, [tmin, tmax, ppt][year 1895..2150][month 1..12]; not a number where there is none |
| `bau_verify.json` | `results/bau_verify.json` (optional): the survival model's hindcast numbers in the eight States' warning |

PnET needs no table of its own. Its constants and plant-functional-type rows are in `wasm/src/pnet.rs`, as in `src/plugins/PnET/params.jl`. Species and eco-cell values come from the roster. Its climate comes from `climate/<L4>` and `co2.csv`, and its soil from each plot's `soil` (loam texture where it is missing).

## How equality is shown
`wasm/golden/make.jl` runs the Julia of this branch on a set of requests and keeps request, tables and answer; `cargo test` runs the Rust on the same and
compares every number of every row. **Accepted: every metric within a relative 1e-6 (absolute 1e-6 under 1), the same events, the same words.** A larger
difference is explained and mended, not allowed for.
Cases: growth alone; every kind of action, selection and direction; both harvest generators, edited rules, replicates; every climate form; stands without
trees, without soil, outside the region; wrong input. The same tests are then run on the `.wasm` itself under Node.
