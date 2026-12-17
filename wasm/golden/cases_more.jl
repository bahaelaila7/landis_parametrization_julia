# More golden cases, the harvest part (included by make.jl after its own list): prescriptions with the loss of forest land and with edited rules
# and diagnostics, the survival model by calendar years on reserved land, and the refused settings of both.
let fl = resolve!(stands(FL, 40)), ga = resolve!(stands(GA, 40))
  own(ps, os) = (q = deepcopy(ps); for (i, x) in enumerate(q); x["owner"] = os[1 + (i - 1) % length(os)]; end; q)
  # the file's family class, its rates three times over and its first thinning rule's area moved (so every rule of it is edited)
  fam = _d(JSON3.read(read(joinpath(ROOT, "data", "harvest_rx_gafl.json"), String)))["owner_classes"]["family"]
  for (_, s) in fam["sets"], r in s["rules"], (k, v) in r["cut_a_year_pct"]; r["cut_a_year_pct"][k] = 3v; end
  fam["sets"]["thinning"]["rules"][1]["if"] = Dict{String,Any}("ba" => Dict{String,Any}("over" => 40.0))
  case!("rx_luc"; plots=own(ga[21:32], Any["family", "national forest", "corporate", "state and local", nothing]),
    plan=plan(8, 5, A("rx_harvest"; owner="map"), A("land_use_change"; rate_pct_per_year=3.0),
              A("thin"; cycle=2, metric="BA", target=70.0, direction="below")), seed=13)
  case!("rx_edit"; plots=own(fl[1:16], Any["family"]), plan=plan(6, 10, A("rx_harvest"; owner="map", rules=Dict{String,Any}("family" => fam), diagnostics=true, multiplier=1.5)), seed=21)
  case!("bau_calendar"; plots=own(ga[end-11:end], Any["private", "national forest", nothing, "state and local"]),
    plan=plan(5, 10, A("bau_harvest"; owner="map", reserved=true, level="long_run", year_effects="calendar")), seed=8)
  # refused settings
  case!("err_rx_owner"; plots=fl[1:2], plan=plan(3, 5, A("rx_harvest"; owner="tribal")))
  case!("rx_no_sets"; plots=fl[1:2], plan=plan(3, 5, A("rx_harvest"; owner="family", rules=Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}())))))
  case!("err_rx_mult"; plots=fl[1:2], plan=plan(3, 5, A("rx_harvest"; multiplier=0.0)))
  case!("err_bau_level"; plots=fl[1:2], plan=plan(3, 5, A("bau_harvest"; level="soon")))
  case!("err_bau_owner"; plots=fl[1:2], plan=plan(3, 5, A("bau_harvest"; owner="family")))
end

# PnET-Succession (cases_pnet.jl)
include(joinpath(HERE, "cases_pnet.jl"))
