# Pan scenario engine (branch `scenario-engine`)

Projects FIA plots forward with **Biomass Succession, PnET-Succession, HBAD, HBAD2 or HBAD3P** under a parameter set (YAML), a management
plan (thin / harvest / plant) and — for PnET — a climate scenario. Used by the Forest Explorer fork
(`/workspace/fe_pan`, branch `forest-explorer-pan`) through a worker process. Plan of the campaign:
`docs/scenario_campaign_plan.md`.

## 1. Parameter files (YAML) — `src/params_yaml.jl`
- One self-contained file per parameter set. Header `pan_params: {plugin: biomass|pnet|hbad|hbad2|hbad3p, format_version: 1, name,
  description, created, region, provenance}`; the **plugin named in the header decides which engine the file is for**.
- **Full roster**: every field of the plugin's params struct, mutable or fixed, laid out as
  `global:` (scalars, matrices such as `SUFFICIENT_LIGHT`), `species:` (one row per species), `ecoregions:` (per eco cell,
  with a `species:` list of eco×species values). Exact round trip (verified for all three calibrated sets).
- **Mapping metadata** used to place new plots: `species_map` (every FIA symbol in REF_SPECIES → parameter species, by
  the same tiering rule as training: exact species, else `_GRP_<spgrpcd>_<shade tier>`, else `_S_/_H_<tier>` catch-alls)
  and `eco_mapping` (EPA L3 + 4-cell site class A=SITECLCD 1–3, B=4, C=5, D=6–7 of the dominant forested condition in the
  pine L3s, one cell `X` elsewhere; fallback `NA` cell, then the L3's first cell).
- `SUFFICIENT_LIGHT[shade_class+1][shade_tolerance]` (6 site shade classes × 5 tolerance classes). The corner — the most
  shade-tolerant species under the deepest shade — is **0.5** (the LANDIS default has 1.0 there; in Pan it has been 0.5 since
  the data-derived taper). Import warns if a file sets it otherwise.
- Import is strict about structure; fields missing from a file fall back to the struct's defaults **with a warning**
  (e.g. HBAD files written before establishment existed).
- Export: `tools/export_params_yaml.jl <training config> <params.jld2> <out.yaml> "<name>" ["<description>"] ['<provenance json>']`.
  Shipped sets: `results/params_yaml/gafl_{biomass,pnet,hbad}_v1.yaml` (GA+FL calibrations).

## 2. Scenario runner — `src/scenario.jl`
- **Plots = vegetation only**: FIA `PLOT.CN` (what TreeMap pixels resolve to) → plot key + visit → curated cohorts of that
  visit (`curated_cohorts_landis_stdorg` in the national FIADB, phantom backfill excluded), summed over subplots per
  (species, age) — the same per-plot cohorts as training.
- **Site = the AOI location** (`src/scenario_site.jl`, 2026-10-14). TreeMap imputes plots from anywhere (e.g. Oklahoma plots
  in a Georgia AOI), so everything that belongs to the place comes from where the pixels are: the caller (Forest Explorer)
  sends per plot the majority EPA L4 of its AOI pixels and their centroid (`l4`, `lon`, `lat`); then
  - EPA L3/L4 → parameter eco cell and PnET climate (L4 series);
  - site class (eco-cell split) = the plot's own `site_class` (1 to 7) when the caller gives one (Forest Explorer reads it from the
    vegetation map's site raster, standmap G62: it scores better on unseen plots than the vote); else the inverse-distance vote of the
    7 nearest FIA plots of the same L3 (actual plot coordinates);
  - PnET soils = SOLUS100 rooting-zone hydraulics at the centroid (same procedure as `tools/build_plot_soil.jl`; `PAN_SOLUS`),
    falling back to the FIA plot's soil row, then loam.
  Without a location (older callers) the FIA plot's own L3/L4, site class and soil are used, with a warning.
- **Plots without curated cohorts** (8,541 of 65,043 TreeMap plots, mostly pre-2008 visits) take the cohorts of a TreeMap
  **donor**: same forest type, nearest in BA/QMD/height/TPA/canopy/softwood share (+ geography), from
  `data/treemap_donors.csv` (`tools/build_treemap_donors.py`, `docs/treemap_donors.md`; `PAN_DONORS`). Remaining
  failures: `out_of_region` = the location's L3 is not in the parameter set; `no_data` = no cohorts and no donor.
  Cohorts of species the eco cell cannot represent fall back to the `_H*`/`_S*` catch-alls, else are dropped (AGB share reported).
- **Run**: annual steps of the plugin (establishment on for Biomass Succession and HBAD; PnET has none). Records every
  `period` years, at elapsed 0, P, 2P, … (start-of-cycle state, before that cycle's management — FVS `.sum` convention);
  management removals are reported on the row of the cycle they happen in.
- **Outputs per plot and record** (FE `CycleMetrics`): BA ft²/ac, TPA, QMD in, total cubic ft³/ac, board feet, removed volume,
  carbon (t C/ha: `carbon_live_ag` = 0.5 × AGB; `carbon_total` = live above + belowground with roots 0.25 × AG; removed),
  plus AGB g/m², and a species × 2-inch-DBH tally. Tree structure (TPA, QMD, height) comes from HBAD's state for HBAD and
  from the empirical translation (species, age, AGB) → (TPA, QMD, H) for Biomass Succession and PnET. **Volumes**
  (`src/scenario_volume.jl`): FIA Region-4 per-tree equations v = cf·exp(b0)·ba^b1·H^b2 by species (→ FIA species group →
  softwood/hardwood), evaluated at each cohort's QMD and height × TPA: total-stem cubic ft (VOLTSGRS) and board feet
  **International ¼-inch** (VOLBFGRS — the Scribner column is empty in this FIADB) for cohorts with QMD ≥ 9 in (softwood) /
  11 in (hardwood) × a fitted sawtimber-qualifying probability. Held-out FIA plots: cubic plot R² 0.997, bias −0.02 %
  (old BA × H × 0.42: +6 %); board feet plot R² 0.93, total bias +1.4 % (old 4 × cubic: +14 %). `docs/volume_equations.md`,
  `data/volume_eqs_r4.csv` (`PAN_VOLUME_EQS`). No dead-wood pools.

## 3. Management (LANDIS Biomass-Harvest style, FE vocabulary)
Plan actions (FE plan JSON): `thin` (FE/FVS form: residual BA/TPA/SDI, from below/above, DBH range, species — mapped to a
harvest), `plant` (species, trees/ac, survival %), and `harvest`:
```json
{"kind":"harvest","cycle":2,"repeat_every":0,
 "selection":{"species":"all|PITA,QUNI","age_lo":0,"age_hi":999,"dbh_lo":0,"dbh_hi":999},
 "removal":{"type":"percent_biomass|residual_ba|residual_tpa|residual_sdi|clearcut","value":50,"direction":"below|above|proportional"},
 "stands":{"rank":"all|max_biomass|oldest|random","area_pct":100},
 "plant_after":{"species":"PITA","tpa":600,"survival":80}}
```
- Cohort selection by species (FIA symbols or parameter species), age and DBH (cohort QMD).
- Removal: `percent_biomass` (that % of each selected cohort's biomass, LANDIS cohort-removal %), `clearcut`, or residual
  targets: `below` removes smallest-QMD cohorts first, `above` largest first, `proportional` the same fraction from every
  selected cohort; partial cohorts lose trees at constant size (biomass ∝ trees). Residual metrics use the translated
  structure, so BA/TPA/SDI specifications act on Biomass Succession and PnET biomass cohorts too.
- Stand selection (LANDIS site selection): `rank` + `area_pct` of the AOI acres (top-ranked plots until the area is met).
- Planting / `plant_after`: new cohort, age 1, QMD 1 cm, trees/ha = TPA × 2.471 × survival; biomass from the allometry.

## 3b. Business as usual: harvest at the inventory's rates — `src/scenario_bau.jl`
A plan action that cuts stands **at random, at the yearly rates of a survival model** fitted to FIA remeasurements (CONV:
`conv/python/harvest_data.ipynb` section 17, `conv/DECISIONS.md` C18). It is a baseline of "what owners of such stands usually do",
not a prescription. **Experimental**: see "Checks" below.
```json
{"kind":"bau_harvest", "owner":"private|national forest|other federal|state and local|recorded", "reserved":false,
 "level":"recent|long_run", "multiplier":1.0, "year_effects":"level|calendar", "replicates":1, "diagnostics":false}
```
- **Two model files (2026-12-16, `conv/DECISIONS.md` C42).** A run whose stands all lie in Georgia or Florida (a stand without a place counts as there)
  uses `data/bau_harvest_gafl.json` (a copy of `conv/results/survival_sim_gafl.json`, `conv/tools/export_survival_joint.py`): **four** kinds of cutting
  (clearcut, thinning, partial, other cut) fitted together; cut trees without a treatment on record count as cuttings; its diameter, height and softwood share are those of the trees of **1 inch and more** (`bau_all_trees`; the eight
  States' file: 5 inches and more); added inputs: the leading species
  group of the trees of 5 inches and more, its share, basal area and height, from the cohorts. A thinning, partial or other cut takes one of ten equally
  likely shares of the basal area and picks the trees by the prescriptions' table of the stand's owner class (family, corporate, timber investment kept
  apart here; land known only as private: the table of every owner together). Any other run uses the eight States' file, described from here on; the run's
  warnings and log name the model used. Held-out readings are made without a growth model (`conv/tools/survival_joint.py`); `tools/bau_verify.jl` reads the
  eight States' file only; `tools/bau_inputs_gafl.jl` checks this file's inputs against the fit's own table (722 visits: the chance of any cutting in five years, correlation 0.99, mean 0.96 of the inventory's). A species a parameter set lumps
  (`_H`, `_S`) leads as other hardwood or other softwood: with the 12-species eight-State sets the leading group is the inventory's in 74 % of the stands. Where a stand lies is read from the two States' outline (`data/gafl_outline.json`).
- **The model file**: `data/bau_harvest_r4.json` (a copy of `conv/results/survival_sim_r4.json`; `PAN_BAU_MODEL` names another). For each of
  three kinds of cutting (clearcut, thinning, other cutting) the log yearly rate of a stand is a sum of tables: level + age + basal area +
  the trees' diameter, height and softwood share + site class + forest type group, planted, cut before, disturbed before + owner, reserved +
  a smooth field over the place + the calendar year. The file also holds how much a cutting removes and what follows a clearcut.
- **What the engine gives the model.** Stand age, origin, forest type group, cut / disturbed before: the crew's record of the visit the
  vegetation comes from (the plot's largest forested condition), then what was simulated: age counts on and restarts at a clearcut; a
  planted clearcut is a planted stand of the planted pine's type. Basal area and the trees' descriptors: from the cohorts, with the
  inventory's definitions (trees of 5 inches and more: quadratic mean diameter, the height 80 % are below, softwood share of basal area).
  Site class: the engine's. Owner / reserved: the action's, or a plot's own when the request gives one (`owner`, `reserved` per plot), or
  `recorded` = the inventory's for that plot (the owner of the plot the vegetation was taken from, not of the place simulated).
  The place: the plot's AOI location, else the plot's own coordinates. Units without an inventory record (generative stands): the mean age
  of their trees, forest type unknown to the model.
- **A cycle.** At the start of every cycle (elapsed 0, P, 2P, …, not the last row) the three kinds' rates are summed over the cycle's
  years (age moving on, the rest as at its start) to H; the unit is cut with probability 1 − exp(−ΣH) and the kind drawn in proportion.
  A clearcut removes everything; with the inventory's share for its owner and softwood / hardwood it is planted (the species most
  planted in that one-degree cell, 600 trees/ac × 80 %: an assumption), else left to the plugin's establishment (PnET has none: warned).
  A thinning or other cutting removes a share of the basal area of the trees of 5 inches and more, drawn from the inventory's deciles
  for the kind: thinning from below, other cutting from above. The cutting is applied at the start of the cycle (half a cycle early on average).
- **Years.** `year_effects: level` (default): every simulated year takes `level`: `recent` = the mean of the last five fitted years,
  `long_run` = the mean of all. `calendar`: the fitted effect of each calendar year (from the plot's measurement year on), the level beyond
  them; this is for hindcasts. `multiplier` scales every rate.
- **Stands.** Plots of a request that carry the same `stand` are decided together (one draw from their area-weighted mean H, one kind,
  one share, planted together). The Forest Explorer sets it for delineated stands.
- **Draws.** Seeded by (seed, cycle, stand or plot): the same request gives the same cuttings. `replicates: R` runs R seeds and returns the
  **mean** of every metric; `run_scenario(...; bau_out=Dict())` (the worker's `bau`) receives per cycle and kind the acres cut: mean, least,
  most and each run's (`acres_runs`), with the model's provenance and settings; with `diagnostics` also every cutting and each unit's
  starting inputs and H.
- **Checks** (`conv/DECISIONS.md` C18; `test/unit_scenario_bau.jl`, `tools/bau_verify.jl` → `results/bau_verify.json`): the reader reproduces
  the file's test rows (B1); the engine's inputs against the inventory's for the same visits (B2); a 15-year hindcast on FIA plots (B3).
  Their readings are in `results/bau_verify.json` and in C18's amendments; they are reported with every run as a warning.
  **Read on 2026-12-02** (model file of that day: 123,056 intervals of the eight States; HBAD v2 `r4_hbad2_v2j`):
  - B1 holds (test rows to 1e-8). B2 holds: 2,364 visits, probability of any cutting in five years 0.114 from the engine's state against
    0.117 from the inventory's record (ratio 0.98, correlation 0.995).
  - B3 **missed on thinning**: 2,365 plots followed 15.2 years, 10 runs; plots with a clearcut 17.5 % simulated against 17.7 % recorded
    (0.99), with a thinning 14.4 % against 18.6 % (0.77; 0.80 asked), with any cutting 34.0 % against 37.7 % (0.90), private 0.89, not
    private 1.20. Why thinning falls short is not established (candidates: one cutting per unit and cycle, applied at its start; the
    simulated stand's basal area and diameters after five and ten years against the real ones). The scenario stays experimental.
  - Of the model's own checks (C18), X2 is missed for "other cutting" forward in time (no better than one constant rate there).

## 3c. Harvest prescriptions: rules a person can read and change — `src/scenario_rx.jl`, `src/scenario_rx_rules.jl`

The other harvest generator (CONV C34), beside business as usual; a plan holds one or the other. Experimental.

```json
{"kind":"rx_harvest", "owner":"family|corporate|timber investment|state and local|national forest|other federal|recorded|map", "private_class":"family|corporate|timber investment",
 "federal_class":"national forest|other federal", "reserved":false, "multiplier":1.0, "replicates":1, "state":"Georgia",
 "rules": {"family": {"sets": {"harvest": {"kinds":["clearcut"], "rules":[...], "areas":{"l4":{...}, "site_class":{...}}}, "thinning": {...}}, "planting":{...}}}}
```

- **The rules file**: `data/harvest_rx_gafl.json` (a copy of `conv/results/harvest_rx/prescriptions_GAFL.json`, format `conv-harvest-rx/4`, CONV C35; since C39 am. 1 a removal also says WHICH trees go: `take`, a weight per part of the stand (leading species, other softwoods, other hardwoods) and diameter class, applied by `rx_fill` (a tree is cut in the share min(1, L x its cell's weight), one L per stand so that the rule's basal area goes; a group of lumped species never leads); a /3 file, without tables, still reads and cuts by `from`; since C38 am. 4 a cutting is a treatment on record or, where none is on record, cut trees; `PAN_RX_RULES`
  names another). Per owner class two ordered lists of rules: `harvest` (a clearcut) and `thinning` (thinning, partial, other cut).
  **A stand takes the first rule whose conditions it meets in each list** (as LANDIS-II Biomass Harvest: a stand qualifies, then cohorts are
  removed, then it may be planted); a step cuts it once at most, the kind drawn in proportion to the lists' rates. **A list's rates are
  multiplied by its factors of the stand's level IV ecoregion and site class** (`areas`; an area not in the table, or not known: 1; as
  LANDIS-II management areas). The plot's own `l4` and `site_class` go before the unit's record. A class given as `rules` alone (the format
  before) is one list of every kind without factors. Conditions: ranges (`over` < x <= `up_to`) on stand age, basal
  area, mean diameter and height of the trees of 5 in and more, softwood share, years since a disturbance, years since a cutting; planted or not;
  forest-type group and State in / not in. Action: per kind (clearcut, thinning, partial, other cut) the per cent of such stands cut in a year and
  what the cutting removes (share of the basal area of the trees of 5 in and more; from below, across, from above). A class's planting step:
  after a clearcut, the share planted and the species, by what stood before (softwood / hardwood); 600 trees an acre at 80 % survival (assumed).
- **`owner: "map"`**: the caller gives each plot its owner class as the plot's `owner` (Forest Explorer reads it from the Forest Service's
  ownership maps: family, corporate, timber investment (corporate about 2022 and TIMO / REIT about 2017), federal, state and local). `federal_class` says which federal rules apply. A plot without a
  class, or of one the rules do not know (no owner data, tribal land), takes the rules of the class `unknown`: every owner's plots together,
  fitted as one class (CONV C34 am. 4); with a rules file that has no such class it is not cut. A warning counts them. `owner: "unknown"`
  gives every plot those rules. The log's `acres_by_owner` holds the acres by class.
- **A stand without an inventory record** (a map stand): the plot's own `stand_age` goes before the mean age of its trees, and its
  `planted_chance` (0 to 1) is its chance of being planted: every run draws the stand's origin once from it, the same for a seed and a stand
  whatever the order of the plots, so replicates draw their own (`_unit_planted`, both generators; a plot's `planted` goes before the chance;
  the plots of one `stand` draw together). HBAD4P's kernel grows the stand by the same word or draw, with or without a harvest generator,
  and a clearcut that leaves no tree of 1 inch ends it, however the action is written (the stand is planted again only by a planting;
  seedings on their way are dropped). The HBAD2 and HBAD3P kernels do not take the drawn origin yet (open). With replicates
  the log's `acres_by_rule_at_start` is the runs' mean and `start` is the first run's (`start_of`). Under the survival model with
  `owner: "map"`, a stand whose owner the model does not know (no owner data, tribal) is cut at the model's rates without an owner's
  effect and counted in a warning; the prescriptions give such stands the rules of their class `unknown`.
  Without either the stand counts as not planted and the planted rules, the most cut, do not reach it. From the vegetation map (standmap G57):
  the age is a bank-weighted mean and too old for young plantations in about half of the cases on held-out plots, so they are clearcut too
  often and thinned too seldom; the chance is honest in total and at each of its levels, and not sharp.
- **`rules`** (optional): a run's own classes in place of the file's (the page's edited rules). A rule whose numbers or conditions differ from
  its `fitted` copy is reported as edited (`model.edited` of the log); a changed order, a rule taken out or added, and a changed planting step
  are reported in `model.changed`. Refused: two rules of one name in a class, a forest-type condition that names nothing or a group the file
  does not list (`forest_types`), a share outside 0 to 1.
- **A cycle**: at its start each stand's rule is read (and again every 5 years of the cycle, with the stand older; the stand's values rounded to
  the grid the rules were fitted on); the stand is cut in the cycle with probability 1 - exp(-sum of the yearly rates); the draw gives the 5-year
  step and the kind by their rates' shares. The plots of one stand are decided together (area-weighted mean of the rates of the plots that can
  be cut); each plot is then cut by the rule it meets at that step (the leading plot's where its own has no such cutting). A clearcut takes every
  cohort (whatever share the rule records), resets the stand's age and may be planted (one draw a stand); any other cutting leaves a residual
  basal area. Reserved plots and plots of an owner the rules do not know are never cut, also inside a stand that is. The years since a cutting
  are the run's own (at most one short of "none on record").
- **A rate** (`cut_a_year_pct`) is a yearly chance, fitted as one (C34 amendment 2): the rules file and the engine mean the same number.
- **The stand's state** is read from the cohorts (`_rx_state`); age, origin, forest type and earlier cutting from the crew's record where the
  unit is an inventory plot, else the cohorts' mean age, not planted, forest type unknown (a plot's own `planted`, `forest_type`, `state` from
  the caller go first). The rules file is read again when it changes on disk.
- **The log** (the worker's `bau`): `generator: "prescriptions"`, `kinds`, per cycle the acres and units cut by kind (mean, least, most over
  replicates), `cut_by_rule`, `acres_by_rule_at_start`.
- **Known gap**: a run of the fitted rules removes about 0.78 (Florida) and 0.76 (Georgia) of the volume FIADB reports as cut (C34 amendment 2, check R4);
  `multiplier` scales every rate.
- **Checks**: `tools/rx_selftest.jl` (the rules alone, no model: 27 checks), `test/unit_scenario_rx.jl` (a cycle with stand-in stands, mixed
  stands, runs on 60 plots, edited rules, replicates: 1,214 checks) and `test/worker_rx.py` (the worker as Forest Explorer drives it). HBAD4P takes this action and `bau_harvest` (`_h4_harvest_state` reads the stand table as the generators' columns; a cell, species key x 2-inch class, counts as a tree of 5 in and more
  when its mean diameter is; a planting after a clearcut is a seeding event, section 9; `test/unit_scenario_hbad4p.jl`).

## 4. Climate scenarios (PnET) — `src/climate_scenario.jl` (+ data in `/workspace/pan_climate`)
PRISM monthly by EPA L4: observed 1895–2024, baseline extrapolation 2025–2150 (`pan_climate.duckdb`, benchmark and method
choice in `/workspace/pan_climate/BENCHMARK.md`: AutoETS temperatures without trend, 1995–2024 precipitation climatology).
Scenario object:
```json
{"baseline":{"mode":"forecast|repeat|average","T":30,"K":3},
 "co2":{"mode":"constant|linear|ssp245|ssp585","rate_ppm_per_yr":2.0},
 "changes":[{"var":"tmean|tmin|tmax|ppt","kind":"add|mul","value":2.0,"shape":"step|ramp","start_year":2030,"end_year":2080,"months":null}]}
```
`repeat` = the last T observed years repeated cyclically; `average` = mean of the corresponding year across the last K
windows of T years; `mul` values are percent changes (−25 = 25 % less); `step` applies the full change from `start_year` on;
`ramp` grows linearly from 0 at `start_year` to the full value at `end_year` and holds; `tmean` shifts tmin and tmax.
Every PnET run builds its climate for the plots' L4s over its whole horizon (no scenario ⇒ forecast baseline + constant CO₂).

## 5. Worker — `tools/pan_worker.jl`
JSON lines on stdin/stdout (`ping`, `load_params {yaml}`, `default_params {plugin}`, `list_params`,
`simulate {params_id|plugin, plots:[{cn, acres}], plan, climate}`, `climate_preview {plots, climate, start_year, years}`,
`shutdown`); progress lines during `simulate`; Pan's own printing goes to stderr. Parameter sets are cached by a hash of
their text; the FE adapter re-sends uploaded YAML if the worker restarted.

## 6. Verification (2026-10-14)
- YAML round trip exact for the three calibrated sets; older HBAD file loads with defaults + warning.
- 25 GA/FL plots × 5–8 cycles: all three plugins run, thin/clearcut/plant/harvest act as specified (removed volume and
  carbon on the management row, regeneration after clearcut); PnET responds to climate (hot-dry SSP5-8.5 lowers late-century
  biomass below the baseline after CO₂ fertilization early on).
- Worker protocol test (ping, params, simulate with progress, unknown plot → `no_data`, climate preview, error handling).
- HBAD unit tests 428/428 and the regression gate IDENTICAL after merging HBAD establishment.

## 7. HBAD2 (HBAD v2, model v2g) in the scenario engine (stage 2)
`succession_plugin: hbad2`; docs of the plugin: `docs/hbad2_plugin.md`. Same plan JSON, same `SCMetrics` fields, same worker (`default_params {plugin: "hbad2"}` -> `results/params_yaml/r4_hbad2_v2g.yaml`).
- **Roster** (`params_to_yaml(::HBAD2Params)` / `_hbad2_from_yaml`): `global` (mD2 mA pH pD pM form mSD sigma_v), `species` = one row per v2 KEY (the 10 own species + `_H`, `_S`) with the 15 per-key parameters and rho0 rhoS rhoL D0 H0 A0,
  `ecoregions` (the 29 eco cells of the Region-4 sets, each listing all keys in order: the parameters do not depend on the cell, the cells only carry `eco_mapping`), `species_map` (every REF_SPECIES symbol -> its own key, else `_S`/`_H` by
  SFTWD_HRDWD). Unknown globals / species parameters, missing ones, bad `species_map` targets or ecoregions with another species list are errors. Equal (exactly) to the parameters built from `results/hbad2/*.csv`.
  Produced by `tools/export_params_yaml.jl --hbad2 <base roster> <params_dir> <out> "<name>"`.
- **Initial state = the trees** of the plot visit (not the curated cohort table): for each requested CN, `Data.load_tree_cohorts` on the scenario's `fia_db` (table `curated_trees`, READ_ONLY, bound parameters, `ORDER BY` the full
  key) with the visit (state, unit, county, plot, measdate) of the plot (or of its TreeMap donor), species -> key by `species_map`. **Each FIA plot = its 4 SUBPLOT sites** (per-ha densities: subplot trees x 4 as in the loader; empty subplots
  are empty sites). All 4 sites share the plot's ecoregion, acres, management and plot id (`mapcode`). A visit without a live measured tree with estimated age starts empty on the 4 sites (regeneration only, warning);
  a plot without curated cohorts takes its donor exactly as for the other plugins (status `no_data`/`out_of_region` unchanged).
- **Metrics** (`_plot_summary`): per-site summary from the native state (tph, dq, h of every cohort incl. vigour sub-cohorts) -> per-ha MEAN over the plot's 4 sites; BA, TPA, QMD (from mean BA and TPA), volumes by `cohort_volume` at each
  cohort's (tph, dq, h), the species x 2-inch DBH tally (divided by 4 sites), AGB and carbon from the plugin's reported allometric `c_bio` (reporting only). The volume equation is that of the cohort's KEY: the 10 own species use their species
  equation, every other species shares `_H` / `_S` and gets the hardwood / softwood equation; the tally reports `_H`/`_S` with synthetic codes -1/-2 (`spsym`).
- **Management** acts on the STAND = the plot's 4 sites together: stand selection (rank/area) per plot; cohort selection (species, age, DBH) over all 4 sites; residual BA / TPA / SDI targets are plot means (the removal order `below` /
  `above` runs over all cohorts of the 4 sites by QMD, `proportional` takes the same fraction everywhere), so the target is met exactly by the plot mean (tests: 1e-9 relative). `percent_biomass` scales every selected cohort by (1 - value);
  `clearcut` empties the sites. Removal is by trees at constant size: `c_tph` x keep, dq/h/age unchanged, reported AGB recomputed; a cohort leaves only when ALL its trees are removed (no 0.999 / 1 g/m2 rule). Removed volume and carbon
  are plot means. A species filter that names a species mapped to a group key (e.g. QUAL -> `_H`) selects the whole group key.
- **Planting** (`plant` and `plant_after`): `tpa x survival / 0.4047` trees/ha on EACH of the 4 sites -> 3 vigour sub-cohorts (D 2.54 cm, H 3 m, age 1, shares 1/6, 2/3, 1/6), merging into existing planted sub-cohorts of the same species
  and age. **Planted-stand rule:** applying a plant action to a plot sets `planted = true` on its 4 sites; from then on the v2g planted multipliers (pH, pD, pM) act on ALL cohorts of those sites (the flag is a stand attribute in the model,
  not per cohort), also on the pre-existing trees. It is never reset.
- **Cleanup**: the negligible-cohort cleanup (`hbad2_cleanup`, default 1e-3 trees/ha in scenario runs, 0 = off) is described in `docs/hbad2_plugin.md`.
- **Determinism**: no random numbers; the annual step is independent of the thread count (`tools/scenario_plugin_check.jl` prints the hash for `r4_hbad2_v2g`; identical at 1 and 2 threads).
- Limits: stage 1 has no calibration (fixed v2g parameters; the single-species-key volume equations above); carbon/volume are reporting quantities of the cohort state, not dynamics; cost grows with the cohort count (see the cleanup table).

## 8. HBAD3P (process-grounded HBAD3, fit P3_GAFL) in the scenario engine
`succession_plugin: hbad3p`; docs of the plugin: `docs/hbad3p_plugin.md`. Same plan JSON, `SCMetrics` fields and worker (`default_params {plugin: "hbad3p"}` -> `results/params_yaml/r4_hbad3p_gafl.yaml`). Started from the TREES of the plot visit like HBAD2
(4 subplot sites per plot, `Data.load_tree_cohorts3p`, `_hbad3p_sites`) but with 5 vigour nodes, crown ratio, diameter classes closed below at 5 / 12.7 / 25 / 40 cm, the forest-area convention (densities x 4 / a, a = max(forested fraction of the subplot, 0.25), the fractions
from SUBP_COND x COND of the scenario's FIA database) and the plot-normal water index (W = Wn: no drought anomaly in projections; plots without a normal take the regional median, with a warning). Plot metrics = mean of the 4 sites x a. Removal at constant size, planting (density per
forested ha), `hbad2_cleanup` as for HBAD2. Roster: `params_to_yaml(::HBAD3PParams)`; export: `tools/hbad3p_export_params.jl`.

## 9. HBAD4P: planting is a seeding event ("HBAD4P+S") — `src/scenario_hbad4p.jl`
HBAD4P's stand table starts at 1 inch, so a planting cannot put trees in it at once. A `plant` action (alone or as a harvest's `plant_after`) is
an event: its trees enter the 1-inch class `lag` years later (default 4; `lag: 0` = at once, the earlier behaviour), in the year they are due, also
inside a cycle (the cycle's growth is split there). The stand counts as planted from the event on; the kernel's own recruitment goes on beside it.
- `tpa` × `survival` = the trees an acre that reach 1 inch. Without `tpa`: loblolly 480, slash 395, longleaf 260, another species 480.
- Without `species`: slash on the Southern Coastal Plain (8.5.3), loblolly elsewhere.
- Where the numbers come from: FIA's planted stands of Georgia + Florida (landis_hbad4 `tools/hbad4/planted_stands.py`, decisions H30).
- A seeding still on its way when the run ends does not show. No event in the plan: the engine's output is unchanged.
- Tests: `test/unit_scenario_hbad4p.jl`, set "seeding" (8 checks).

## 9b. HBAD4P: threats that are no harvest — a mortality pulse and forest land lost (2026-12-16)
Two plan actions for scenarios of threat (a pest, a storm; development), HBAD4P only (the other engines leave them out and say so):
```json
{"kind":"disturb","cycle":2,"repeat_every":0,"mortality_pct":40,
 "selection":{"species":"PITA,PIEL","dbh_lo":0,"dbh_hi":999,"age_lo":0,"age_hi":999},"stands":{"rank":"all|random|max_biomass|oldest","area_pct":100,"min_host_ba":0}}
{"kind":"land_use_change","rate_pct_per_year":0.5}
```
- `disturb`: that share of the selected trees dies in the chosen stands (the harvest's own selection of trees and of stands). Nothing is counted as
  removed for use; the stand grows on with the room the dead left. The row of the event's year is the state before it, as for a harvest.
- Stand filters of `disturb` and of `harvest` alike (HBAD4P; after an adversarial reading, the same day):
  `stands.min_host_ba`: only stands that hold NOW at least that basal area (ft²/ac) of the selected trees (the selection's species and diameter
  range; `stands.host_species` names the host apart from the trees the action takes, e.g. a thinning of all species in stands heavy with pine).
  The filter comes BEFORE the ranking: a stand cut earlier in the cycle takes no place. `stands.area_pct` is a share of ALL the area (a capacity:
  the default), or with `stands.area_pct_of: "eligible"` a share of the stands that pass (a quarter of the susceptible stands). Stands that
  left forest are never chosen. The random order is fixed by (seed, cycle, stand), the seed and the cycle hashed apart (before, `seed + cycle`
  gave one replicate's cycle 3 the stands of another replicate's cycle 1; mended in the other engines' selection too).
  `stands.host_dbh_lo` / `host_dbh_hi` (in): the host's sizes, where they differ from the trees the action takes. An unknown `rank` is an error.
  `max_biomass` ranks by the stand's above-ground biomass of all species at the start of the cycle (before the cycle's earlier actions); the area
  share is reached with the stand that passes it (exact where stands are of one size). The other engines do not know these filters and say so.
- Within a cycle the actions run in the PLAN'S ORDER (the engine does not sort them by kind): a thinning listed before a pest takes its stands out
  of the pest's reach in that cycle, and the other way round it does not (tested). The PERSEUS runner lists rules, thinning, pest, land lost.
- `until_cycle` on a repeated action: the last cycle it runs at (default: the last row, where a cut is counted and nothing grows after); on an
  action that does not repeat, or before its first cycle, it is an error.
- The cycle's water index is the mean over the cycle's own years, as its temperature and CO2 (mended 2026-12-16: it was read one year behind).
- The random order and the land-use draws use Julia's `hash`: the same seed gives the same land within one Julia version.
- `land_use_change`: at the start of every cycle each stand still forest leaves it with the chance of the cycle's years at the yearly rate
  (`1 − (1 − rate)^period`; the draw is fixed by the run's seed, the cycle and the stand). Its trees go with it and are not counted as a harvest;
  from then on the stand has no trees, no recruits, no cutting and no planting (the prescriptions list it with the reserved land; the survival
  model's draws may still name it, and nothing is cut there). Its result row says the year, and a warning gives the stands and acres lost.
- Read per acre of the area at the start: a stand that left forest counts as zero.
- Known, and said where the scenarios are described: the fitted harvest rules do not see a `disturb` as a recent disturbance nor a plan's
  `harvest` as a recent cutting; carbon rows are tonnes of carbon per hectare.
- Tests: `test/unit_scenario_hbad4p.jl`, set "threats" (21 checks; stands of two densities tell the host's own basal area, the size range, the
  host named apart, the share of the eligible, the replicates' independence and `until_cycle`): the host loses its trees and the other species none, no volume is removed,
  a share of 0 changes nothing; land lost at 2 % a year over 20 years is 15 of 40 stands (a third expected), the same land for the same seed, the
  other stands as without it, no planting and no cutting on land that left.

## 9c. HBAD4P: the site term and a density ceiling (2026-12-16)
- **Site term.** The kernel is the calibration's (landis_hbad4 H32: growth x exp(βS q)); a stand's q is ln of its site class's middle over class
  5's (`h4_site_q`, the numbers of landis_hbad4 `tools/hbad4/site_table.py`; 0 for class 5 and where no class is known). The class is the
  caller's `site_class`, else the vote of the nearest FIA plots. A roster written before the term has no `βS` and runs without it.
- **Density ceiling.** A roster may carry `density_ceiling: {sdi: 963.0}` (metric stand density index). The kernel's self-thinning then holds a
  stand at min(sdimax, ceiling) (the excess is taken from the cells in proportion to their density and their suppression: the suppressed lose most;
  recruits and seedings come after it in the year, so a stand can end a year slightly above); `sdimax` stays the scale the fitted terms read, so the fit is untouched
  and a roster without the key runs as before. Decision, value and what it does and does not mend: landis_hbad4 `docs/hbad4p_decisions.md` H34.
- Tests: sets "the site term" (5) and "a density ceiling" (5).

## 9d. The four futures of the PERSEUS manuscript (tools/perseus_scenarios.jl, tools/perseus/scenarios.json)
One runner, one definitions file (every number of a scenario is in the file, with what it stands for and its sources). It runs a sample of
micro-stands drawn by area (standmap `scripts/g46_scenario_sample.py`: Georgia's family forest land, each stand with its ecoregion, site class,
chance of being planted and stand age) through HBAD4P+S: `left alone`, `reference`, and the four futures (threat low / high x response low /
high). Output: per scenario the rows by year (means per acre of the land forest at the start; low and high over the replicates), the roster's
name and sha256, its site slope and ceiling. The runner refuses a roster without a site slope or without a ceiling (`PERSEUS_PLAIN_ROSTER=1` lets one
through, for a comparison): its default roster path is the engine's, which has neither until a calibration is accepted. `--only <name>`, `--stands N`, `--out file`; env `PERSEUS_PARAMS` (the roster), `PERSEUS_SAMPLE`.
