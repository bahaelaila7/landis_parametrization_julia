# HBAD4P in the scenario engine

HBAD4P is the stand-level process cohort model of branch `hbad4p` (worktree `landis_hbad4`; design `docs/hbad4p_design.md` there). Its state is a stand
table: species key x FIA 2-inch class x three vigour lanes, each cell a few diameter atoms (trees per forested ha at a diameter), a mean height and a
mean age.

## How it is wired

| Piece | Where | Note |
|---|---|---|
| kernel | `src/plugins/HBAD4P/HBAD4P.jl` | the file of the hbad4p branch, unchanged (copy it again when the kernel changes) |
| path through `run_scenario` | `src/scenario_hbad4p.jl` | its own path: the model is not a Pan SoA plugin |
| roster | `results/params_yaml/gafl_hbad4p.yaml` | plugin `hbad4p`; written by `landis_hbad4/tools/hbad4/export_yaml4.jl` |
| worker | `tools/pan_worker.jl` | plugin `hbad4p`, default roster above |
| Forest Explorer | engine `pan-hbad4p` | `apps/forest-explorer/src/PanEngine.jl` |
| checks | `test/unit_scenario_hbad4p.jl` | 72 checks in 8 sets (2026-12-16: + threats, docs/scenario_engine.md 9b) |

## What a run does

1. **Start.** A stand's cohort table (sym, tph, qmd_cm, ht_m, age) becomes cells by key and by the 2-inch class of the cohort's QMD. A species without
   its own key goes to the softwood or hardwood group key. The trees of a cell are merged to the kernel's atoms (trees and basal area conserved) and split
   over the lanes by their weights. A cohort without a height takes the key's allometric height. Cohorts below 1 inch are not part of the table.
2. **Growth.** Cycle by cycle with the kernel's annual step. The climate of a cycle is its mean, as in the fit (interval means): the HBAD3P water index
   and its normal at the stand's location, the mean annual temperature of the stand's L4, CO2. A key has a seed source in a cycle if the stand holds at
   least 1 tree per ha of it of 12.7 cm and more at the cycle's start.
3. **Management.** The engine's harvest (clearcut, percent, residual basal area / trees / SDI from below, from above, in proportion; selection by
   species, age, DBH; stands by rank and area) and planting (trees of 1 inch in class 1; the stand is then a planted one). A cohort is a cell (key x
   class); the lanes are cut alike.
4. **Outputs.** The engine's rows (basal area, trees, QMD, cubic and board feet, carbon, removals) and the species x 2-inch tally.

## Decisions

- **Own path, not an SoA plugin.** Options: (a) port the kernel to Pan's SoA plugin interface; (b) call the kernel as it is from a path of its own.
  Chosen (b): the kernel is the one that was audited and is being calibrated, and it runs unchanged; (a) would be a second implementation to keep equal.
- **State carried between cycles as atoms.** The kernel keeps working atoms per thread; after each cycle they are taken out and given back as the next
  cycle's start. Checked: 5 + 5 years equals 10 years, and equals the kernel's own `simulate!`.
- **Cycle-mean climate.** The model was fitted to interval means of water, temperature and CO2, so a cycle uses its means.

## Not there yet

- **FIA plot visits** (the TreeMap vegetation source): the model needs the tree list with the forested fractions of the plot. Such a request is
  answered with `no_data` and a message.
- **Business-as-usual harvest**: left out with a warning.
- **Parameters (2026-12-14).** The roster says whether it is a calibration (`pan_params.calibrated`) and whether it is a fit at all (`fitted`).
  The default `gafl_hbad4p.yaml` is the stage-1 fit of fold k1, seed 2: **fitted, not accepted** (the three optimizer seeds do not reach the same
  fit, HBAD4P decision H26); every run carries that warning. The three seeds' fits project the same stands alike (basal area after 30 years within
  2 %), but **beyond ten years the model has no density ceiling**: a stand of 149 ft2/ac reaches 337 in 30 years, a bare stand 259. Its long
  projections are not valid. The warm start from HBAD3P is kept as `gafl_hbad4p_warm.yaml`.
