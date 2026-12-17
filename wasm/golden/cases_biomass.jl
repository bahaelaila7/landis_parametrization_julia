# Golden cases of Biomass Succession (the SoA run, wasm/src/run_soa.rs + biomass.rs), included by make.jl: growth, every action once, both harvest
# generators, climate forms, inventory plots (with TreeMap donors, a location given or not, a CN not in PLOT), odd stands and refused input.
# The inventory plots' table goes to tables/plots/golden.json (tools/wasm_plot_tables.jl), as the page would load a part of it.
include(joinpath(ROOT, "tools", "wasm_plot_tables.jl"))
const BS = "r4_biomass_v1.yaml"; const BSP = "r4_biomass_probs.yaml"; const BSX = "r4_biomass_broken.yaml"
YAMLS[BS] = joinpath(ROOT, "results", "params_yaml", BS)
# the same set with draws that matter (mortality, establishment, maturity) and a light corner off the recommended value (a load warning)
let t = read(YAMLS[BS], String), dir = mktempdir()
  t = replace(t, "PROB_MORT_SPP: 0.0," => "PROB_MORT_SPP: 0.004,", "PROB_ESTAB_SPP: 0.0}" => "PROB_ESTAB_SPP: 0.35}", "MATURITY: 0.0," => "MATURITY: 15.0,",
              "PROB_RESPROUT: 0.0}" => "PROB_RESPROUT: 0.5}", "[0.0, 0.0, 0.0, 0.25, 0.5]]" => "[0.0, 0.0, 0.0, 0.25, 0.3]]")
  write(joinpath(dir, BSP), t); YAMLS[BSP] = joinpath(dir, BSP)
  write(joinpath(dir, BSX), replace(t, r" *MIN_REL_BIOMASS: \[[^\]]*\]\n" => "")); YAMLS[BSX] = joinpath(dir, BSX)   # a roster without MIN_REL_BIOMASS
end
bcase!(name; plots, plan, yaml=BS, climate=nothing, seed=1, establishment=true) =
  push!(CASES, (name=name, op="simulate", yaml=yaml, request=Dict{String,Any}("op" => "simulate", "plugin" => "biomass", "plots" => plots, "plan" => plan,
                "climate" => climate, "seed" => seed, "establishment" => establishment)))

# inventory plots of the two counties (2023/2024 visits), three TreeMap plots of 2005 whose vegetation comes from a donor, and a CN not in PLOT
const INV_FL = ["1147355686290487", "1147355687290487", "1147355689290487", "1147355695290487", "1147356352290487", "1507890462290487", "1507890464290487", "1507891219290487"]
const INV_GA = ["1279212092290487", "1279212115290487", "1279212653290487", "1279212656290487", "1279212657290487"]
const INV_DON = ["20220154010478", "20222129010478", "20233712010478"]
inv(cns; acres=1.0) = [Dict{String,Any}("cn" => c, "acres" => acres + 0.25 * i) for (i, c) in enumerate(cns)]

let fl = resolve!(stands(FL, 40)), ga = resolve!(stands(GA, 40))
  bcase!("bs_grow_fl"; plots=fl[1:24], plan=plan(10, 5))
  bcase!("bs_grow_ga"; plots=ga[1:24], plan=plan(8, 10), seed=3)
  bcase!("bs_noestab"; plots=ga[25:39], plan=plan(6, 5), establishment=false, seed=5)
  bcase!("bs_draws"; plots=vcat(fl[25:36], ga[1:6]), plan=plan(12, 5), yaml=BSP, seed=11)
  bcase!("bs_long"; plots=fl[1:6], plan=plan(20, 10), yaml=BSP, seed=2)
  # every kind of action, selection, direction and rank
  bcase!("bs_actions"; plots=fl[1:20], plan=plan(8, 5,
    A("harvest"; cycle=1, selection=Dict("species" => "PIEL, pita", "dbh_lo" => 3.0, "dbh_hi" => 30.0), removal=Dict("type" => "residual_ba", "value" => 40.0, "direction" => "below")),
    A("harvest"; cycle=2, selection=Dict("species" => "all", "age_lo" => 10, "age_hi" => 60), removal=Dict("type" => "residual_tpa", "value" => 150.0, "direction" => "above"),
      stands=Dict("rank" => "random", "area_pct" => 50)),
    A("harvest"; cycle=3, removal=Dict("type" => "residual_sdi", "value" => 120.0, "direction" => "proportional"), stands=Dict("rank" => "max_biomass", "area_pct" => 30)),
    A("harvest"; cycle=4, removal=Dict("type" => "percent_biomass", "value" => 35.0), stands=Dict("rank" => "oldest", "area_pct" => 40, "min_host_ba" => 20.0)),
    A("harvest"; cycle=5, removal=Dict("type" => "clearcut"), stands=Dict("rank" => "random", "area_pct" => 25), plant_after=Dict("species" => "PITA", "tpa" => 600, "survival" => 80)),
    A("plant"; cycle=6, species="PIEL, QUNI, XXXX", tpa=300),
    A("thin"; cycle=2, repeat_every=3, until_cycle=7, metric="TPA", target=250.0, direction="above"),
    A("disturb"; cycle=3, mortality_pct=20.0)), seed=4)
  bcase!("bs_rx"; plots=ga[1:20], plan=plan(6, 10, A("rx_harvest"; owner="family")), seed=6)
  bcase!("bs_bau"; plots=fl[5:24], plan=plan(6, 5, A("bau_harvest"; owner="private", replicates=2), A("plant"; cycle=2, species="PITA", tpa=500)), seed=9)
  bcase!("bs_climate"; plots=ga[1:5], plan=plan(4, 5), climate=Dict("baseline" => Dict("mode" => "repeat", "T" => 20), "co2" => Dict("mode" => "ssp585"),
    "changes" => Any[Dict("var" => "tmean", "kind" => "add", "value" => 2.0, "shape" => "ramp", "start_year" => 2030, "end_year" => 2060)]))
  # odd stands: no place, a place outside the region, a bare stand, species the set does not know
  odd = deepcopy(fl[1:6])
  odd[1]["l4"] = nothing; odd[2]["l4"] = "9.9.9.zz"; odd[3]["cohorts"] = Any[]
  odd[4]["cohorts"] = [Dict{String,Any}("sym" => "XXXX", "age" => 30.0, "tph" => 200.0, "qmd_cm" => 20.0, "ht_m" => 15.0, "cr" => 0.4),
                       Dict{String,Any}("sym" => "_S", "age" => 0.2, "tph" => 900.0, "qmd_cm" => 1.0, "ht_m" => 0.5, "cr" => 0.4)]
  resolve!(odd)
  bcase!("bs_odd"; plots=odd, plan=plan(4, 5))
  # inventory plots: no location given, then with one (the stand's place, its soil and site class), donors, a CN not in PLOT
  bcase!("bs_inv"; plots=vcat(inv(INV_FL), inv(INV_GA), inv(INV_DON), [Dict{String,Any}("cn" => "999", "acres" => 2.0)]), plan=plan(8, 5), seed=7)
  loc = inv(vcat(INV_FL[1:4], INV_GA[1:2], INV_DON[1:1]))
  for (i, x) in enumerate(loc); s = (i <= 4 ? fl : ga)[i]; x["l4"] = s["l4"]; x["lon"] = s["lon"]; x["lat"] = s["lat"]; end
  bcase!("bs_inv_loc"; plots=resolve!(loc), plan=plan(6, 5, A("harvest"; cycle=2, removal=Dict("type" => "residual_ba", "value" => 60.0))), seed=8)
  bcase!("bs_inv_bau"; plots=inv(vcat(INV_FL, INV_GA, INV_DON)), plan=plan(6, 5, A("bau_harvest"; owner="recorded", reserved="recorded")), seed=12)
  bcase!("bs_inv_rx"; plots=inv(vcat(INV_FL, INV_GA)), plan=plan(5, 10, A("rx_harvest"; owner="recorded", reserved="recorded")), seed=14)
  # refused input
  bcase!("err_bs_mix"; plots=vcat(fl[1:2], inv(INV_FL[1:1])), plan=plan(3, 5))
  bcase!("err_bs_until"; plots=fl[1:2], plan=plan(3, 5, A("harvest"; cycle=2, until_cycle=3, removal=Dict("type" => "clearcut"))))
  raw_case!("load_bs", "load_params", Dict{String,Any}("op" => "load_params"); yaml=BS)
  raw_case!("load_bs_probs", "load_params", Dict{String,Any}("op" => "load_params"); yaml=BSP)
  raw_case!("err_load_bs", "load_params", Dict{String,Any}("op" => "load_params"); yaml=BSX)
end

# the inventory plots' table of these cases
let cns = unique(String[String(x["cn"]) for c in CASES for x in get(c.request, "plots", Any[]) if get(x, "cohorts", nothing) === nothing && !startswith(String(x["cn"]), "stand:")])
  mkpath(joinpath(TAB, "plots")); gzsave(joinpath(TAB, "plots", "golden.json"), Vector{UInt8}(JSON3.write(plot_table(SCEN, cns))))
end
