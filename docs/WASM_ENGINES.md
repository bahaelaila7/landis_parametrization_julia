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
| `species.json` | `{"codes": {symbol: FIA code}, "softwood": [symbols], "mass": {symbol: [a, b]}, "spgrp": {FIA code: species group}}`: what the Julia asks of FIADB's species table and of the HBAD mass allometry (map stands' AGB) |
| `harvest_rx.json`, `bau_gafl.json`, `bau_r4.json`, `outline.json` | the files of `data/` |
| `climate/<L4>` | f64 little endian, [tmin, tmax, ppt][year 1895..2150][month 1..12]; not a number where there is none |
| `bau_verify.json` | `results/bau_verify.json` (optional): the survival model's hindcast numbers in the eight States' warning |
| `hbad_translation.json` | `{"v_tpa": "V3", "coefs": {key: {"tpa_V3": {term: value}, "mq": {"a", "b", ...}, "hcr": {"a", "b", "c", ...}}}, "group": {symbol: "S" or "H"}}`: `results/hbad/translation_coefs.csv` (the selected TPA model, `mq`, `hcr`) and `species_group.csv`. Biomass Succession and PnET cohorts are turned into trees (trees/ha, QMD, height) with it (`HBADPlugin.load_priors`, `translate`); written by `wasm/golden/make.jl` |
| `plots/<part>` | inventory plots, see below. Every part loaded adds to those loaded before (a CN given twice: the last one) |
| `params/<file>` | a parameter set's YAML (the defaults of `tools/pan_worker.jl`) |

### Inventory plots: `plots/<part>`
A scenario plot without `cohorts` in the request is an inventory plot: its `cn` is a FIA `PLOT.CN`. The engine reads no database, so what the Julia
takes from FIADB for a CN comes in this table. One part is one JSON file (gzip on the wire), for example one county or one AOI tile. Only the parts of
the area in view need loading. `tools/wasm_plot_tables.jl <file of CNs> <out.json>` makes a part from a list of CNs, opening the database read-only
(`plot_table(scen, cns)` in Julia):

```
{"format": 1,
 "plots": {"<CN>": {
    "key": "12_1_3_40",              STATECD_UNITCD_COUNTYCD_PLOT
    "status": "ok" | "no_data",      "no_data": the visit has no curated cohorts
    "measdate": "2023-06-15",        the curated visit nearest the CN's measurement (no_data: the CN's own date); the run starts in its year
    "l3": "8.3.5", "l4": "8.3.5a",   EPA ecoregions of the curated table ("" for no_data)
    "siteclcd": 3,                   COND.SITECLCD of the largest forested condition (0 unknown)
    "lat": 30.1, "lon": -82.3,       PLOT.LAT / PLOT.LON, the published (fuzzed) coordinates, or null
    "soil": [por, fc, wp, rd_mm] | null,   the PnET plot soil by key (PAN_SOIL_CSV), only where all four are numbers above 0
    "cohorts": [["PITA", 25, 1234.5], ...],   curated cohorts: symbol, age (whole years), AGB g/m² (rows of one symbol and age summed; no phantom backfill)
    "record": {"stand_age", "planted", "forest_type", "cut_before", "disturbed_before", "owner", "reserved", "lat", "lon"} | null
                                     the crew's record of the visit (`bau_records`: largest forested condition), read by both harvest generators
 }},
 "donors": {"<CN>": "<donor CN>"}}  TreeMap donors (data/treemap_donors.csv) of plots without curated cohorts, or not in PLOT; the donor's
                                     own record is in "plots" of the same part
```
A CN that is in no loaded part is treated like a CN that is not in PLOT: no data. A plot of the request with `l4`, `lon`, `lat` (its place in
the AOI) takes its ecoregion, latitude and site class (`site_class`, resolved by the page as for map stands) from there, and its PnET soil from the
request's `soil`. Otherwise the plot's own values are used. Nothing here comes from the location posterior.

PnET needs no table of its own. Its constants and plant-functional-type rows are in `wasm/src/pnet.rs`, as in `src/plugins/PnET/params.jl`. Species and eco-cell values come from the roster. Its climate comes from `climate/<L4>` and `co2.csv`, and its soil from each plot's `soil` (loam texture where it is missing).

## How equality is shown
`wasm/golden/make.jl` runs the Julia of this branch on a set of requests and keeps request, tables and answer; `cargo test` runs the Rust on the same and
compares every number of every row. **Accepted: every metric within a relative 1e-6 (absolute 1e-6 under 1), the same events, the same words.** A larger
difference is explained and mended, not allowed for.
Cases: growth alone; every kind of action, selection and direction; both harvest generators, edited rules, replicates; every climate form; stands without
trees, without soil, outside the region; wrong input. The same tests are then run on the `.wasm` itself under Node.
