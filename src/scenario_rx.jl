# Harvest prescriptions in the scenario engine (CONV C34): the plan action `rx_harvest`, beside the survival model's `bau_harvest` (a plan holds
# one or the other). The rules themselves, their reading and their draws are in scenario_rx_rules.jl; here: the stand's state from the cohorts,
# the units' records, one cycle's cuttings, and the log.
#
#   {"kind": "rx_harvest", "owner": "family" | "corporate" | "timber investment" | "state and local" | "national forest" | "other federal" | "recorded" | "map",
#    "private_class": "family" | "corporate" | "timber investment" (what a plot recorded as private is, with owner "recorded"; a plot's own `owner` goes first),
#    "federal_class": "national forest" | "other federal" (what a plot given as "federal" is: owner "map", where the caller reads each plot's
#                     class from an ownership map and gives it as the plot's `owner`; a plot without one, or of a class the rules do not know, takes the rules of the class `unknown`: every owner together, CONV C34 am. 4; with a file that has no such class it is not cut),
#    "reserved": false | true | "recorded", "multiplier": 1.0, "replicates": 1, "state": "Georgia" (a plot's own `state` goes first),
#    "rules": {owner class: {"sets": {"harvest": {...}, "thinning": {...}}, "planting": {...}}}   (optional: the page's edited rules, in place of the file's for those classes)}
#
# A unit's areas for the lists' factors (CONV C35): its level IV ecoregion and its site class, the caller's own word first (a plot's `l4`,
# `site_class`), else the unit's own (the plot's record; a map stand's ecoregion and the site class the engine gives it).
#
# The rules file: data/harvest_rx_gafl.json (PAN_RX_RULES), a copy of conv/results/harvest_rx/prescriptions_<REGION>.json.

rx_rules_path() = get(ENV, "PAN_RX_RULES", normpath(joinpath(@__DIR__, "..", "data", "harvest_rx_gafl.json")))

"The rules of a run: the file's, with the action's own classes (`rules`) in place of the file's where given."
function rx_model(scen::ScenarioConfig, act)
  p = rx_rules_path(); isfile(p) || error("the harvest prescriptions are not at $p (PAN_RX_RULES; made by conv/python/harvest_rx.py prescribe)")
  stamp = (p, mtime(p), filesize(p))                      # the file as it is now: a page that shows a newer file than a long-lived worker read would mark every rule edited
  base, model = lock(scen.cache.lock) do
    v = scen.cache.rx_rules_file
    if v === nothing || v[1] != stamp
      b = _rx_plain(JSON3.read(read(p, String))); v = (stamp, b, rx_parse(b)); scen.cache.rx_rules_file = v
    end
    v[2], v[3]
  end
  rules = get(act, "rules", nothing)
  rules === nothing ? model : rx_parse(base; classes=rules)
end

const RX_PLANTED_TYPE = Dict(131 => "Loblolly / shortleaf pine group", 110 => "Loblolly / shortleaf pine group", 111 => "Longleaf / slash pine group", 121 => "Longleaf / slash pine group")

"A unit's stand as the rules read it, from its cohorts: basal area of all trees [ft2/ac]; of the trees of 5 in and more: mean diameter [in], height weighted by basal area [ft], softwood share of the basal area; no such tree: 0, as the rules' table."
function _rx_state(ps::ParamSet, sites)
  ns = length(sites); ba = 0.0; aw = 0.0; T = 0.0; W = 0.0; WH = 0.0; WS = 0.0; big = 0.0
  for s in sites, k in 1:Int(s.live)
    t, dq, h = _cohort_struct(ps, s, k); t > 0 || continue
    b = pi / 4 * (dq / 100)^2 * t / ns; ba += b; aw += b * Float64(s.c_age[k])
    if dq >= 12.7
      w = t / ns * dq^2; T += t / ns; W += w; WH += w * h; big += b
      _bau_soft(ps, String(ps.params.SPECIES_LIST[_gsp(ps, s.eco_id, s.c_species[k])])) && (WS += w)
    end
  end
  (ba=ba * SC_M2HA_TO_FT2AC, qmd=T > 0 ? sqrt(W / T) / 2.54 : 0.0, height=W > 0 ? WH / W * 3.280839895 : 0.0, softwood_share=W > 0 ? WS / W : 0.0,
   big_ba=big * SC_M2HA_TO_FT2AC, mean_age=ba > 0 ? aw / ba : NaN)
end

"A unit's areas for the lists' factors: its level IV ecoregion and its site class (\"1\" to \"7\"), the caller's own word first (the plot `x`: `l4`, `site_class`), else the unit's own (`x_`: `l4`, `siteclcd`); \"\" where not known."
function _rx_areas(x, x_)
  l4 = x !== nothing && get(x, :l4, nothing) !== nothing ? String(x.l4) : String(something(get(x_, :l4, nothing), ""))
  sc = x !== nothing && get(x, :site_class, nothing) !== nothing ? x.site_class : get(x_, :siteclcd, 0)
  l4, (sc isa Real && isfinite(sc) && sc >= 1) ? string(Int(round(sc))) : ""
end

mutable struct RxUnit
  age::Float64; since::Int               # the stand's age at elapsed `since`
  planted::Bool; forest_type::String; state::String
  owner::String; reserved::Bool
  cut0::Float64; dstrb0::Float64          # years since the last cutting / disturbance at the start (the rules' "none on record" where none)
  cut_at::Int                             # the elapsed year of the last cutting of this run (-1: none)
  l4::String; site::String                # the level IV ecoregion and the site class ("1" to "7") for the lists' factors ("" where not known: factor 1)
end
RxUnit(age, since, planted, forest_type, state, owner, reserved, cut0, dstrb0, cut_at) = RxUnit(age, since, planted, forest_type, state, owner, reserved, cut0, dstrb0, cut_at, "", "")

"The units' starting records: the crew's where the unit is an inventory plot (else the cohorts' mean age and nothing else); the owner class from the plot's own `owner`, else the action's."
function rx_units(ps::ParamSet, m::RxModel, act, umeta, plots, unit_state, warnings; seed::Integer=1)
  cns = String[String(something(get(x, :veg_cn, nothing), x.cn)) for x in umeta]
  rec = any(x -> get(x, :gen, nothing) === nothing, umeta) ? bau_records(ps.scen, cns) : Dict{String,Any}()
  owner = String(get(act, "owner", "family")); pclass = String(get(act, "private_class", "family")); res = get(act, "reserved", false)
  (owner in RX_OWNERS || owner in ("recorded", "map", RX_UNKNOWN)) || error("rx_harvest: owner '$owner' is not one of $(RX_OWNERS), '$RX_UNKNOWN', 'recorded' or 'map'")
  pclass in RX_PRIVATE || error("rx_harvest: private_class '$pclass' is not one of $(RX_PRIVATE)")
  fclass = String(get(act, "federal_class", "national forest"))            # an ownership map knows federal land only as one class
  fclass in ("national forest", "other federal") || error("rx_harvest: federal_class '$fclass' is not national forest or other federal")
  med = m.about["years_without_a_year"]; mcut = Float64(get(med, "cut_years", 3.0)); mdis = Float64(get(med, "dstrb_years", 2.0))
  given = Dict(String(x.cn) => x for x in plots); units = RxUnit[]; none = 0; unknown = 0; drawn = 0; noarea = 0
  for (u, x_) in enumerate(umeta)
    r = get(rec, cns[u], nothing); r === nothing && (none += 1)
    x = get(given, x_.cn, nothing); _drawn_origin(x) && (drawn += 1)
    own = x !== nothing && get(x, :owner, nothing) !== nothing ? String(x.owner) : owner == "recorded" ? (r === nothing ? "unknown" : r.owner) :
          owner == "map" ? "unknown" : owner                               # "map": the caller gives each plot its owner class (read from an ownership map)
    own == "private" && (own = pclass); own == "federal" && (own = fclass)
    own in RX_OWNERS || (unknown += 1; haskey(m.classes, RX_UNKNOWN) && (own = RX_UNKNOWN))      # no class the rules know (no owner data on the map, tribal land): the class of every owner together, where the file has it
    rsv = x !== nothing && get(x, :reserved, nothing) !== nothing ? Bool(x.reserved) : res == "recorded" ? (r !== nothing && r.reserved) : Bool(res)
    st = x !== nothing && get(x, :state, nothing) !== nothing ? String(x.state) : String(get(act, "state", "unknown"))
    age = x !== nothing && get(x, :stand_age, nothing) !== nothing ? Float64(x.stand_age) : r === nothing ? unit_state[u].mean_age : r.stand_age      # the caller's own word goes first
    pl = _unit_planted(x, r, seed)                                       # the caller's own word, else a draw from the caller's chance, else the record's (scenario_bau.jl)
    ft = x !== nothing && get(x, :forest_type, nothing) !== nothing ? String(x.forest_type) : (r === nothing ? "unknown" : r.forest_type)
    (isnan(age) && unit_state[u].ba == 0) && (age = 0.0)                 # bare ground: a stand that starts now
    l4, site = _rx_areas(x, x_); l4 == "" && (noarea += 1)
    push!(units, RxUnit(age, 0, pl, ft, st, own, rsv,
                        (r !== nothing && r.cut_before) ? mcut : m.none_years, (r !== nothing && r.disturbed_before) ? mdis : m.none_years, -1, l4, site))
  end
  none > 0 && push!(warnings, "harvest prescriptions: $none of $(length(umeta)) units have no inventory record of their stand (age, origin, forest type, earlier cutting); " *
                              "their age is the mean age of their trees; unless the caller gives their origin or a chance of it they count as not planted (the rules for planted stands, the most cut, do not reach them) and their forest type is unknown to the rules")
  drawn > 0 && push!(warnings, "harvest prescriptions: the origin (planted or not) of $drawn of $(length(umeta)) stands is drawn at the start of every run from the chance their source gives (a map stand's chance of being planted)")
  (noarea > 0 && any(ss -> any(st -> haskey(st.areas, "l4") && !isempty(st.areas["l4"]), ss), values(m.classes))) &&
    push!(warnings, "harvest prescriptions: $noarea of $(length(umeta)) units have no level IV ecoregion on record; the rules' factor by ecoregion is 1 for them")
  unknown > 0 && push!(warnings, "harvest prescriptions: $unknown of $(length(umeta)) units have no owner class the rules know (no owner data, tribal land); " *
                                 (haskey(m.classes, RX_UNKNOWN) ? "they take the rules of the class '$RX_UNKNOWN' (every owner together)" : "they are not cut (the rules' file has no class '$RX_UNKNOWN')"))
  units
end

function _rx_inputs(b::RxUnit, s, t0::Int, none::Float64)
  grown(v) = v >= none ? none : min(v + t0, none - 1)          # (a cutting in the run is on record for good: its years stop one short of "none")
  (stand_age=isnan(b.age) ? NaN : b.age + (t0 - b.since), ba=s.ba, qmd=s.qmd, height=s.height, softwood_share=s.softwood_share,
   dstrb_years=grown(b.dstrb0), cut_years=b.cut_at >= 0 ? min(Float64(t0 - b.cut_at), none - 1) : grown(b.cut0), planted=b.planted, forest_type=b.forest_type, state=b.state)
end

"""
One cycle of the prescriptions, at elapsed `c * period` years: each group of units (a stand, or a plot alone) is cut or not for the cycle to come;
a cutting is applied now. A group's chance is the area-weighted mean of its units that can be cut (not reserved, of an owner class the rules know),
step by step (RX_STEP years); the draw gives the step and the kind. Each unit is then cut by the rule IT meets at that step (the leading unit's
where its own rule has no such cutting). A clearcut takes every cohort and may be planted by the leading unit's owner class's planting step (one
draw for the stand); any other cutting takes its share of the basal area of the trees of 5 in and more: by the rule's table of which trees (a
tree's part in the stand x its diameter class, `rx_fill`) where it has one, else from below, across or from above. The
units' values are rounded to the rules' grid before a rule is looked up.
-> per unit `nothing` or (kind, share removed, planted species or "", rule), the units' summed rates by kind, the units' rule at the start.
`apply!(u, removal action)`; `plant!(u, plant action)`; `known`: FIA species code => the engine's species.
"""
function rx_cycle!(m::RxModel, units::Vector{RxUnit}, state::Function, act, c::Int, period::Int, seed::Integer, groups, acr::Vector{Float64},
                   apply!::Function, plant!::Function, known::Dict{Int,String}, warnings)
  mult = Float64(get(act, "multiplier", 1.0)); mult > 0 || error("rx_harvest: multiplier must be above 0")
  t0 = c * period; n = length(units); events = Vector{Any}(nothing, n); Hs = Vector{NTuple{4,Float64}}(undef, n); at = [Int[] for _ in 1:n]; codes = Set(keys(known))
  grid = get(m.about, "grid", Dict{String,Float64}())
  for (key, us) in groups
    ss = [state(u) for u in us]; steps = Vector{Vector{Tuple{Vector{Int},NTuple{4,Float64}}}}(undef, length(us)); can = falses(length(us))
    for (a, u) in enumerate(us)
      b = units[u]; sets = get(m.classes, b.owner, RxSet[])
      can[a] = !b.reserved && any(st -> !isempty(st.rules), sets)      # reserved land and owners the rules do not know are never cut, whatever the rest of the stand does
      steps[a] = can[a] ? rx_steps(sets, rx_snap(_rx_inputs(b, ss[a], t0, m.none_years), grid), period, mult, m.none_years, rx_factors(sets, Dict("l4" => b.l4, "site_class" => b.site))) : Tuple{Vector{Int},NTuple{4,Float64}}[]
      Hs[u] = can[a] ? ntuple(j -> sum(h[j] for (_, h) in steps[a]), 4) : (0.0, 0.0, 0.0, 0.0); at[u] = can[a] ? copy(steps[a][1][1]) : Int[]
    end
    any(can) || continue
    w = [acr[u] for u in us]; sum(w[can]) > 0 || (w = ones(length(us))); W = sum(w[can]); ns = length(steps[findfirst(can)])
    # the stand's rates: the area-weighted mean of the plots that can be cut, step by step (a cutting is drawn for the stand, and with it WHEN in the cycle)
    Hg = [ntuple(j -> sum(w[a] * steps[a][s][2][j] for a in eachindex(us) if can[a]) / W, 4) for s in 1:ns]
    rng = RNGType(hash((Int(seed), c, key, :rx)) % UInt32); u1, u2, u3, u4 = rand(rng), rand(rng), rand(rng), rand(rng)
    s, j = rx_draw_step(Hg, u1, u2); j == 0 && continue
    la = argmax([can[a] ? w[a] * steps[a][s][2][j] : -1.0 for a in eachindex(us)])       # the plot that weighs most in the step and kind drawn (the first of equals)
    b1 = units[us[la]]; r1 = rx_kind_rule(m.classes[b1.owner], steps[la][s][1], j); kind = RX_KINDS[j]
    soft = sum(w[a] * ss[a].softwood_share for a in eachindex(us) if can[a]) / W >= 0.5
    code = 0; sym = ""; drawn = false
    for (a, u) in enumerate(us)
      can[a] || continue
      b = units[u]; own = rx_kind_rule(m.classes[b.owner], steps[a][s][1], j)
      r = (own !== nothing && own.rate[j] > 0) ? own : r1        # each plot by the rule IT meets when the cutting falls; a plot whose rule has no such cutting takes the leading plot's
      share = r.share[j]
      if j == 1                                                  # a clearcut clears the plot whatever share the rule records (the few trees a crew finds left are not kept)
        if !drawn                                                # planted or not: one draw for the stand, by the leading plot's owner class
          code = rx_planting(m, b1.owner, soft, u3, u4, codes); sym = code > 0 ? known[code] : ""; drawn = true
          code == -1 && push!(warnings, "harvest prescriptions: a clearcut was to be planted, but none of the species the rules plant is in this parameter set; left to seed in")
        end
        apply!(u, Dict{String,Any}("removal" => Dict{String,Any}("type" => "clearcut")))
        if !isempty(sym)
          plant!(u, Dict{String,Any}("species" => sym, "tpa" => m.trees_per_acre, "survival" => m.survival_percent))
          b.forest_type = get(RX_PLANTED_TYPE, code, b.forest_type)
        end
        b.planted = !isempty(sym); b.age = 0.0; b.since = t0; b.cut_at = t0
        events[u] = (kind=kind, share=1.0, planted=sym, rule=r.name)
      else
        st = ss[a]
        if st.big_ba > 0 && share > 0
          tk = r.take[j]                                      # which trees (CONV C39): by the rule's table where it has one, else from below, across or from above
          apply!(u, Dict{String,Any}("selection" => Dict{String,Any}("dbh_lo" => 5.0),
            "removal" => tk === nothing ? Dict{String,Any}("type" => "residual_ba", "value" => st.ba - share * st.big_ba, "direction" => r.from[j] == "across" ? "proportional" : r.from[j]) :
                         Dict{String,Any}("type" => "residual_ba", "value" => st.ba - share * st.big_ba, "direction" => "table", "table" => Dict{String,Any}("edges" => m.sizes, "take" => tk))))
        end
        b.cut_at = t0
        events[u] = (kind=kind, share=share, planted="", rule=r.name)
      end
    end
  end
  events, Hs, at
end

"What one run did: per cycle the acres and the units cut, by kind; the acres cut by rule; the acres by rule at the start. With `diagnostics` every cutting and the units' starting inputs."
function _rx_log(m::RxModel, act, log, cns, acr, period::Int, start, units::Vector{RxUnit})
  cycles = Any[]; events = Any[]; byrule = Dict{String,Any}()
  for l in log
    acres = Dict(k => 0.0 for k in RX_KINDS); nun = Dict(k => 0 for k in RX_KINDS)
    for (u, e) in enumerate(l.events)
      e === nothing && continue
      acres[e.kind] += acr[u]; nun[e.kind] += 1
      rr = get!(byrule, e.rule, Dict{String,Any}("acres" => 0.0, "units" => 0)); rr["acres"] += acr[u]; rr["units"] += 1
      push!(events, Dict{String,Any}("cn" => cns[u], "cycle" => l.cycle, "kind" => e.kind, "share" => e.share, "planted" => e.planted, "rule" => e.rule))
    end
    push!(cycles, Dict{String,Any}("cycle" => l.cycle, "acres" => acres, "acres_min" => copy(acres), "acres_max" => copy(acres),
                                   "acres_runs" => Dict(k => [v] for (k, v) in acres), "units" => nun))
  end
  at0 = Dict{String,Float64}()
  if !isempty(log)
    for (u, idx) in enumerate(log[1].rule)                    # (a unit stands under one rule of each list: its acres count once in each)
      isempty(idx) && (name = units[u].reserved ? "reserved" : "no rule"; at0[name] = get(at0, name, 0.0) + acr[u])
      for (a, i) in enumerate(idx)
        name = i > 0 ? m.classes[units[u].owner][a].rules[i].name : "no rule"; at0[name] = get(at0, name, 0.0) + acr[u]
      end
    end
  end
  out = Dict{String,Any}("generator" => "prescriptions", "kinds" => collect(RX_KINDS), "model" => m.about, "replicates" => 1, "period" => period, "area_acres" => sum(values(acr); init=0.0),
    "units" => length(cns), "cycles" => cycles, "cut_by_rule" => byrule, "acres_by_rule_at_start" => at0,
    "settings" => Dict{String,Any}(k => get(act, k, d) for (k, d) in (("owner", "family"), ("private_class", "family"), ("federal_class", "national forest"), ("reserved", false), ("multiplier", 1.0))),
    "acres_by_owner" => (o = Dict{String,Float64}(); for (u, b) in enumerate(units); o[b.owner] = get(o, b.owner, 0.0) + acr[u]; end; o))
  if Bool(get(act, "diagnostics", false))
    out["events"] = events
    isempty(log) || (out["start"] = Dict{String,Any}(cns[u] => Dict{String,Any}("H" => collect(log[1].H[u]), "rule" => log[1].rule[u], "inputs" => start[u]) for u in eachindex(cns)))
  end
  out
end
