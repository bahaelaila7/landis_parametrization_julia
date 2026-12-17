# Golden cases of PnET-Succession (included by cases_more.jl): growth, every removal, planting, both harvest generators, climate changes and
# CO2, inventory plots, stands without soil or place, refused input. Parameter set results/params_yaml/r4_pnet_v1.yaml.
const PNET = "r4_pnet_v1.yaml"
YAMLS[PNET] = joinpath(ROOT, "results", "params_yaml", PNET)
pcase!(name; plots, plan, climate=nothing, seed=1) =
  push!(CASES, (name=name, op="simulate", yaml=PNET, request=Dict{String,Any}("op" => "simulate", "plugin" => "pnet", "plots" => plots, "plan" => plan,
                "climate" => climate, "seed" => seed, "establishment" => true)))
let fl = resolve!(stands(FL, 40)), ga = resolve!(stands(GA, 40))
  own(ps, os) = (q = deepcopy(ps); for (i, x) in enumerate(q); x["owner"] = os[1 + (i - 1) % length(os)]; end; q)
  pcase!("pnet_grow_fl"; plots=fl[1:16], plan=plan(10, 5))
  pcase!("pnet_grow_ga"; plots=ga[1:12], plan=plan(8, 5), seed=3)
  pcase!("pnet_actions"; plots=fl[17:30], plan=plan(8, 5,
    A("harvest"; cycle=1, selection=Dict("species" => "PIEL, pita", "dbh_lo" => 3.0), removal=Dict("type" => "residual_ba", "value" => 40.0, "direction" => "below")),
    A("thin"; cycle=2, metric="TPA", target=200.0, direction="above"),
    A("harvest"; cycle=3, removal=Dict("type" => "percent_biomass", "value" => 35.0), stands=Dict("rank" => "oldest", "area_pct" => 40)),
    A("thin"; cycle=4, metric="SDI", target=150.0, direction="proportional"),
    A("harvest"; cycle=5, removal=Dict("type" => "clearcut"), stands=Dict("rank" => "random", "area_pct" => 30), plant_after=Dict("species" => "PITA", "tpa" => 600, "survival" => 80)),
    A("plant"; cycle=6, species="PITA,QUAL,ZZZZ", tpa=300, survival=90),
    A("disturb"; cycle=2, mortality_pct=30)), seed=7)
  pcase!("pnet_bau"; plots=own(ga[13:28], Any["private", "national forest", nothing, "state and local"]), plan=plan(6, 5, A("bau_harvest"; owner="map")), seed=5)
  pcase!("pnet_rx"; plots=own(fl[31:40], Any["family", "corporate", "timber investment", "state and local"]), plan=plan(6, 5, A("rx_harvest"; owner="map", replicates=2)), seed=9)
  pcase!("pnet_clim"; plots=ga[29:36], plan=plan(6, 10), climate=Dict("baseline" => Dict("mode" => "forecast"), "co2" => Dict("mode" => "ssp585"),
    "changes" => Any[Dict("var" => "tmean", "kind" => "add", "value" => 3.0, "shape" => "ramp", "start_year" => 2030, "end_year" => 2070),
                     Dict("var" => "ppt", "kind" => "mul", "value" => -25.0, "months" => [5, 6, 7, 8], "start_year" => 2026)]))
  pcase!("pnet_repeat"; plots=fl[1:6], plan=plan(5, 5), climate=Dict("baseline" => Dict("mode" => "repeat", "T" => 10), "co2" => Dict("mode" => "linear", "rate_ppm_per_yr" => 4.0)))
  odd = deepcopy(fl[1:6])
  odd[2]["lon"] = nothing; odd[2]["lat"] = nothing; odd[2]["soil"] = nothing      # no place but its L4: no soil, no latitude
  odd[3]["l4"] = "8.1.1.83b"                                                       # outside the region
  odd[4]["l4"] = ""                                                                # no place
  odd[5]["cohorts"] = Any[]                                                        # no trees
  odd[6]["cohorts"] = Any[Dict("sym" => "ZZZZ", "age" => 3.0, "tph" => 900.0, "qmd_cm" => 1.5, "ht_m" => nothing, "cr" => nothing),
                          Dict("sym" => "QUNI", "age" => 40.0, "tph" => 120.0, "qmd_cm" => 20.0, "ht_m" => 15.0, "cr" => 0.4)]
  resolve!(odd)
  pcase!("pnet_odd"; plots=odd, plan=plan(4, 5))
  pcase!("pnet_fia"; plots=Any[Dict{String,Any}("cn" => cn, "acres" => 2.0) for cn in ("1147355686290487", "1147355689290487", "1147355693290487", "123456789")], plan=plan(4, 5))
  pcase!("pnet_err_until"; plots=fl[1:2], plan=plan(3, 5, A("harvest"; cycle=2, until_cycle=3, removal=Dict("type" => "clearcut"))))
  pcase!("pnet_err_climate"; plots=fl[1:2], plan=plan(3, 5), climate=Dict("baseline" => Dict("mode" => "persist")))
  pcase!("pnet_err_bau"; plots=fl[1:2], plan=plan(3, 5, A("bau_harvest"; level="soon")))
end
