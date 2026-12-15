# Harvest prescriptions in the scenario engine (src/scenario_rx.jl, src/scenario_rx_rules.jl; conv/DECISIONS.md C34, check R5).
#   a cycle with stand-in stands: the rates are the rules', a stand is decided as one, a clearcut resets the stand and may be planted,
#   reserved land is not cut; an owner the rules do not know takes the class `unknown` (not cut where the rules have no such class); the years since a cutting are the run's;
#   a run: cuttings happen, are reported per cycle and by rule, are repeatable; edited rules are the ones used; replicates are the runs' mean.
# The rules alone are checked without Pan by tools/rx_selftest.jl. The run needs the national FIA database (PAN_FIA_DB, READ_ONLY); skipped without it.
module UnitScenarioRX
using Test, Pan, DuckDB, DataFrames, JSON3
const P = Pan
const YAML_PATH = joinpath(dirname(@__DIR__), "results", "params_yaml", "r4_hbad2_v2j.yaml")
const RAW = P._rx_plain(JSON3.read(read(P.rx_rules_path(), String)))
const MODEL = P.rx_parse(RAW)
const RAW0 = merge(RAW, Dict{String,Any}("owner_classes" => Dict{String,Any}(k => v for (k, v) in RAW["owner_classes"] if k != P.RX_UNKNOWN)))      # a file of before C34 am. 4: no class for an owner not known

rule(name, cond, rates; share=0.5, from="below") = Dict{String,Any}("name" => name, "if" => cond, "cut_a_year_pct" => rates,
  "removal" => Dict{String,Any}(k => Dict{String,Any}("share_of_basal_area" => (k == "clearcut" ? 1.0 : share), "from" => (k == "clearcut" ? "across" : from)) for k in P.RX_KINDS))
classes(rules; planted=1.0) = Dict{String,Any}("family" => Dict{String,Any}("rules" => rules,
  "planting" => Dict{String,Any}("softwood before" => Dict{String,Any}("share_planted" => planted, "species" => Dict{String,Any}("131" => 1.0)), "hardwood before" => nothing)))
unit(; age=30.0, owner="family", reserved=false, cut0=99.0) = P.RxUnit(age, 0, true, "unknown", "Georgia", owner, reserved, cut0, 99.0, -1)
state(; ba=100.0, soft=0.9) = (ba=ba, qmd=8.0, height=60.0, softwood_share=soft, big_ba=0.9 * ba, mean_age=30.0)

@testset "the file" begin
  @test !haskey(P.rx_parse(RAW0).classes, P.RX_UNKNOWN) && Set(keys(P.rx_parse(RAW0).classes)) == Set(P.RX_OWNERS)
  @test Set(keys(MODEL.classes)) == union(Set(P.RX_OWNERS), Set([P.RX_UNKNOWN])) && isempty(MODEL.about["edited"])      # the six owner classes and the class of an owner not known (C34 am. 4)
  @test MODEL.trees_per_acre == 600 && MODEL.survival_percent == 80 && MODEL.none_years == 99
end

@testset "two lists a class and the areas' factors (CONV C35)" begin
  sets(ha, ta) = Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}(
    "harvest" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => Any[rule("H", Dict{String,Any}(), Dict{String,Any}("clearcut" => 4.0))], "areas" => ha),
    "thinning" => Dict{String,Any}("kinds" => Any["thinning", "partial", "other cut"], "rules" => Any[rule("T", Dict{String,Any}("ba" => Dict{String,Any}("over" => 80)), Dict{String,Any}("thinning" => 6.0); share=0.3), rule("T0", Dict{String,Any}(), Dict{String,Any}())], "areas" => ta)),
    "planting" => Dict{String,Any}()))
  m = P.rx_parse(RAW0; classes=sets(Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 1.5), "site_class" => Dict{String,Any}("3" => 2.0)), Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 0.5))))
  at(l4, site) = P.RxUnit(30.0, 0, true, "unknown", "Georgia", "family", false, 99.0, 99.0, -1, l4, site)
  us = [at("", ""), at("8.5.3.75f", ""), at("8.5.3.75f", "3"), at("8.3.5.65g", "3")]
  e, H, a = P.rx_cycle!(m, us, u -> state(), Dict{String,Any}(), 0, 5, 3, [(string(i), [i]) for i in 1:4], ones(4), (u, x) -> nothing, (u, x) -> nothing, Dict(131 => "PITA"), String[])
  @test all(x -> x == [1, 1], a)                                           # a rule of each list
  @test isapprox(collect(H[1]), [0.20, 0.30, 0, 0]) && isapprox(collect(H[2]), [0.20 * 1.5, 0.30 * 0.5, 0, 0]) && isapprox(collect(H[3]), [0.20 * 3.0, 0.30 * 0.5, 0, 0]) && isapprox(collect(H[4]), [0.20 * 2.0, 0.30, 0, 0])
  n = 6000; big = [at("8.5.3.75f", "3") for _ in 1:n]; did = Dict{Int,Any}()
  ev, _, _ = P.rx_cycle!(m, big, u -> state(), Dict{String,Any}(), 0, 5, 5, [(string(i), [i]) for i in 1:n], ones(n), (u, x) -> (did[u] = x), (u, x) -> nothing, Dict(131 => "PITA"), String[])
  cc = count(x -> x !== nothing && x.kind == "clearcut", ev); th = count(x -> x !== nothing && x.kind == "thinning", ev); p = -expm1(-0.75)
  @test abs((cc + th) / n - p) < 4 * sqrt(p * (1 - p) / n) && abs(cc / (cc + th) - 0.60 / 0.75) < 0.03                 # one cutting at most, its kind in proportion to the lists' rates
  @test all(x -> x === nothing || (x.kind == "clearcut" ? x.rule == "H" : (x.rule == "T" && x.share == 0.3)), ev)   # each kind by the rule of its own list
  # the units' areas: the caller's word first, else the unit's own ecoregion and site class
  um = [(cn="a", l4="8.5.3.75f", siteclcd=3, gen=1), (cn="b", l4="", siteclcd=0, gen=1), (cn="c", l4="8.3.5.65g", siteclcd=5, gen=1)]
  pl = [(cn="a",), nothing, (cn="c", l4="8.4.1.67g", site_class=2)]
  @test [P._rx_areas(pl[i], um[i]) for i in 1:3] == [("8.5.3.75f", "3"), ("", ""), ("8.4.1.67g", "2")]
  # the site class of a place: the caller's own (the map's site raster) before the neighbours' vote; a value that is no class is not taken
  sn = P.ScenarioConfig(); far = (lon=-150.0, lat=10.0)                              # a level III ecoregion that does not exist: the vote gives 0
  @test P.site_class_of(sn, (cn="a", site_class=6), "0.0.0", far.lon, far.lat) == 6 && P.site_class_of(sn, (cn="a", site_class=4.4), "0.0.0", far.lon, far.lat) == 4
  @test P.site_class_of(sn, (cn="a",), "0.0.0", far.lon, far.lat) == 0 && P.site_class_of(sn, (cn="a", site_class=0), "0.0.0", far.lon, far.lat) == 0 && P.site_class_of(sn, (cn="a", site_class=nothing), "0.0.0", far.lon, far.lat) == 0
end

@testset "a cycle with stand-in stands" begin
  m = P.rx_parse(RAW0; classes=classes(Any[rule("A", Dict{String,Any}("stand_age" => Dict{String,Any}("over" => 20)), Dict{String,Any}("clearcut" => 6.0, "thinning" => 3.0); share=0.4, from="across"),
                                          rule("Z", Dict{String,Any}(), Dict{String,Any}())]))
  n = 4000; units = [unit(reserved=(i > 3000), owner=(i > 2000 && i <= 3000) ? "unknown" : "family", age=(i <= 1000 ? 30.0 : i <= 2000 ? 5.0 : 30.0)) for i in 1:n]
  did = Dict{Int,Any}(); planted = Dict{Int,Any}(); warns = String[]
  groups = [(string(i), [i]) for i in 1:n]
  ev, Hs, at = P.rx_cycle!(m, units, u -> state(), Dict{String,Any}(), 0, 5, 11, groups, ones(n), (u, a) -> (did[u] = a), (u, a) -> (planted[u] = a), Dict(131 => "PITA"), warns)
  cut = [u for u in 1:n if ev[u] !== nothing]
  @test all(u -> u <= 1000, cut)                                                     # young stands meet only the rule without rates; unknown owners and reserved land are not cut
  @test all(isapprox(collect(Hs[u]), [0.3, 0.15, 0.0, 0.0]) for u in 1:1000) && all(sum(Hs[u]) == 0 for u in 1001:n) && all(at[u] == [1] for u in 1:1000) && all(at[u] == [2] for u in 1001:2000) && all(isempty(at[u]) for u in 2001:n)
  p = -expm1(-0.45); @test abs(length(cut) / 1000 - p) < 4 * sqrt(p * (1 - p) / 1000)            # R5: the share cut in a cycle is the rule's
  # C34 am. 4: with a class `unknown` in the rules, the units of an owner not known take ITS rules (here: all thinned), the others keep theirs
  mu = P.rx_parse(RAW; classes=merge(classes(Any[rule("Z", Dict{String,Any}(), Dict{String,Any}())]),
                                     Dict{String,Any}(P.RX_UNKNOWN => Dict{String,Any}("rules" => Any[rule("U", Dict{String,Any}(), Dict{String,Any}("thinning" => 100.0); share=0.3, from="below")], "planting" => Dict{String,Any}()))))
  evu, Hu, atu = P.rx_cycle!(mu, units, u -> state(), Dict{String,Any}(), 0, 5, 11, groups, ones(n), (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), String[])
  cutu = [u for u in 2001:3000 if evu[u] !== nothing]                               # a yearly chance of 100 % over 5 years: 1 - e^-5 of them
  @test length(cutu) >= 970 && all(evu[u].kind == "thinning" && evu[u].rule == "U" for u in cutu) && all(evu[u] === nothing for u in vcat(1:2000, 3001:n)) && all(atu[u] == [1] for u in 2001:3000)
  cc = [u for u in cut if ev[u].kind == "clearcut"]; th = [u for u in cut if ev[u].kind == "thinning"]
  @test abs(length(cc) / length(cut) - 2 / 3) < 0.06 && length(cc) + length(th) == length(cut)
  @test all(u -> did[u]["removal"]["type"] == "clearcut" && planted[u] == Dict{String,Any}("species" => "PITA", "tpa" => 600.0, "survival" => 80.0), cc)
  @test all(u -> units[u].age == 0 && units[u].since == 0 && units[u].planted && units[u].cut_at == 0 && units[u].forest_type == "Loblolly / shortleaf pine group" && ev[u].planted == "PITA" && ev[u].rule == "A", cc)
  @test all(u -> did[u]["removal"] == Dict{String,Any}("type" => "residual_ba", "value" => 100.0 - 0.4 * (0.9 * 100.0), "direction" => "proportional") && did[u]["selection"]["dbh_lo"] == 5.0 && !haskey(planted, u), th)
  @test all(u -> units[u].age == 30 && units[u].cut_at == 0 && ev[u].share == 0.4, th) && isempty(warns)
  @test P._rx_inputs(units[th[1]], state(), 5, 99.0).cut_years == 5 && P._rx_inputs(unit(cut0=3.0), state(), 10, 99.0).cut_years == 13 && P._rx_inputs(unit(), state(), 10, 99.0).cut_years == 99
  # the next cycle: a clearcut stand is 5 years old (the rule without rates); a thinned stand is 35
  ev2, Hs2, at2 = P.rx_cycle!(m, units, u -> state(), Dict{String,Any}("multiplier" => 2.0), 1, 5, 11, groups, ones(n), (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), warns)
  @test all(at2[u] == [2] && ev2[u] === nothing for u in cc) && all(isapprox(collect(Hs2[u]), [0.6, 0.3, 0.0, 0.0]) for u in th)
  # a stand of several units is decided as one, by the area-weighted mean of its units' rates
  us = [unit(age=30.0), unit(age=5.0)]; evg = Any[]
  for s in 1:400
    e, H, _ = P.rx_cycle!(m, [unit(age=30.0), unit(age=5.0)], u -> state(), Dict{String,Any}(), 0, 5, s, [("st", [1, 2])], [3.0, 1.0], (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), warns)
    push!(evg, e); @test (e[1] === nothing) == (e[2] === nothing) && (e[1] === nothing || e[1].kind == e[2].kind)
  end
  pg = -expm1(-0.45 * 0.75); @test abs(count(e -> e[1] !== nothing, evg) / 400 - pg) < 4 * sqrt(pg * (1 - pg) / 400)
  # review round 1: a stand with reserved land and an owner the rules do not know: those plots are never cut and do not thin the stand's rates
  n3 = 0
  for s in 1:400
    e, H, a3 = P.rx_cycle!(m, [unit(), unit(reserved=true), unit(owner="unknown")], u -> state(), Dict{String,Any}(), 0, 5, s, [("st", [1, 2, 3])], [1.0, 5.0, 5.0], (u, a) -> (u == 1 || error("a plot that cannot be cut was cut")), (u, a) -> (u == 1 || error("planted")), Dict(131 => "PITA"), warns)
    @test e[2] === nothing && e[3] === nothing && a3 == [[1], Int[], Int[]] && sum(H[2]) == 0 && sum(H[3]) == 0
    n3 += e[1] !== nothing
  end
  p3 = -expm1(-0.45); @test abs(n3 / 400 - p3) < 4 * sqrt(p3 * (1 - p3) / 400)
  e0, _, _ = P.rx_cycle!(m, [unit(reserved=true), unit(owner="unknown")], u -> state(), Dict{String,Any}("multiplier" => 50.0), 0, 5, 1, [("st", [1, 2])], [1.0, 1.0], (u, a) -> error("cut"), (u, a) -> error("planted"), Dict(131 => "PITA"), warns)
  @test all(isnothing, e0)
  # two owner classes in one stand: cut together, each plot by its own class's rule (what is taken, from where)
  two = P.rx_parse(RAW0; classes=merge(classes(Any[rule("A", Dict{String,Any}(), Dict{String,Any}("thinning" => 30.0); share=0.4, from="across")]),
    Dict{String,Any}("corporate" => Dict{String,Any}("rules" => Any[rule("K", Dict{String,Any}(), Dict{String,Any}("thinning" => 30.0); share=0.2, from="below")], "planting" => nothing))))
  did2 = Dict{Int,Any}(); e5, _, _ = P.rx_cycle!(two, [unit(), unit(owner="corporate")], u -> state(), Dict{String,Any}(), 0, 5, 1, [("st", [1, 2])], [1.0, 1.0], (u, a) -> (did2[u] = a), (u, a) -> nothing, Dict(131 => "PITA"), warns)
  @test e5[1].rule == "A" && e5[1].share == 0.4 && e5[2].rule == "K" && e5[2].share == 0.2 && did2[1]["removal"]["direction"] == "proportional" && did2[2]["removal"]["direction"] == "below" &&
        did2[2]["removal"]["value"] == 100.0 - 0.2 * 90.0
  # a rule met only later in the cycle: the cutting is drawn with it and done by it (age 18, the rule from over 20: the second 5 years of a 10-year cycle)
  n6 = 0
  for s in 1:300
    e, H, a6 = P.rx_cycle!(m, [unit(age=18.0)], u -> state(), Dict{String,Any}(), 0, 10, s, [("st", [1])], [1.0], (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), warns)
    @test a6 == [[2]] && isapprox(collect(H[1]), [0.3, 0.15, 0.0, 0.0]) && (e[1] === nothing || (e[1].rule == "A" && (e[1].kind == "clearcut" || e[1].share == 0.4)))
    n6 += e[1] !== nothing
  end
  @test abs(n6 / 300 - p3) < 4 * sqrt(p3 * (1 - p3) / 300)
  # the rules' grid: an age of 20.4 is 20 (not over 20), 20.6 is 21; years since a cutting in the run stop one short of "none on record"
  _, _, a7 = P.rx_cycle!(m, [unit(age=20.4), unit(age=20.6)], u -> state(), Dict{String,Any}(), 0, 5, 1, [("a", [1]), ("b", [2])], [1.0, 1.0], (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), warns)
  @test a7 == [[2], [1]]
  old = unit(); old.cut_at = 0; @test P._rx_inputs(old, state(), 150, 99.0).cut_years == 98 && P._rx_inputs(old, state(), 40, 99.0).cut_years == 40
  # planted, but the species is not in the parameter set: said, left to seed in; hardwood before: no planting step, never planted
  w2 = String[]; e3, _, _ = P.rx_cycle!(m, [unit() for _ in 1:300], u -> state(), Dict{String,Any}("multiplier" => 20.0), 0, 5, 3, [(string(i), [i]) for i in 1:300], ones(300), (u, a) -> nothing, (u, a) -> error("planted"), Dict(111 => "PIEL"), w2)
  @test any(e -> e !== nothing && e.kind == "clearcut" && e.planted == "", e3) && !isempty(w2)
  e4, _, _ = P.rx_cycle!(m, [unit() for _ in 1:300], u -> state(soft=0.1), Dict{String,Any}("multiplier" => 20.0), 0, 5, 3, [(string(i), [i]) for i in 1:300], ones(300), (u, a) -> nothing, (u, a) -> error("planted"), Dict(131 => "PITA"), String[])
  @test any(e -> e !== nothing && e.kind == "clearcut", e4)
  @test_throws ErrorException P.rx_cycle!(m, [unit()], u -> state(), Dict{String,Any}("multiplier" => 0.0), 0, 5, 1, [("a", [1])], [1.0], (u, a) -> nothing, (u, a) -> nothing, Dict(131 => "PITA"), String[])
  # the log: by kind, by rule, the acres by rule at the start; several runs as one
  log = P._rx_log(m, Dict{String,Any}("diagnostics" => true), Any[(cycle=0, events=ev, H=Hs, rule=at)], string.(1:n), ones(n), 5, [Dict{String,Any}() for _ in 1:n], units)
  @test log["kinds"] == collect(P.RX_KINDS) && log["generator"] == "prescriptions" && log["cycles"][1]["acres"]["clearcut"] == length(cc) && log["cut_by_rule"]["A"]["units"] == length(cut)
  @test log["acres_by_rule_at_start"] == Dict("A" => 1000.0, "Z" => 1000.0, "no rule" => 1000.0, "reserved" => 1000.0) && length(log["events"]) == length(cut) && log["model"]["edited"]["family"] == ["A", "Z"]
  s2 = P._bau_summary([log, log]); @test s2["replicates"] == 2 && s2["cycles"][1]["acres"]["thinning"] == length(th) && s2["cut_by_rule"]["A"]["acres"] == length(cut) && length(s2["events"]) == 2 * length(cut)
end

const SCEN = P.ScenarioConfig()
if !isfile(SCEN.fia_db)
  @info "unit_scenario_rx: no FIA database at $(SCEN.fia_db); the run is skipped"
else
  db = DuckDB.DB(SCEN.fia_db; readonly=true); con = DuckDB.DBInterface.connect(db)
  cns = String.(DataFrame(DuckDB.DBInterface.execute(con, """SELECT p.CN cn FROM PLOT p JOIN (SELECT DISTINCT plt_cn k FROM $(SCEN.cohort_table) WHERE epa_l3 IN ('8.3.5','8.5.3')) c
      ON c.k = concat_ws('_', p.STATECD, p.UNITCD, p.COUNTYCD, p.PLOT) WHERE p.INVYR BETWEEN 2012 AND 2019 AND p.STATECD = 13 ORDER BY p.CN LIMIT 60""")).cn)
  DuckDB.DBInterface.close!(con); DuckDB.close(db)
  ps = P.load_paramset(read(YAML_PATH, String), SCEN)
  plots = [(cn=c, acres=10.0) for c in cns]
  act = Dict{String,Any}("kind" => "rx_harvest", "owner" => "corporate", "multiplier" => 6.0, "diagnostics" => true)       # six times the rates: enough cuttings in 60 plots to test on
  plan = Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[act])

  @testset "a run under the prescriptions" begin
    log = Dict{String,Any}()
    res, warns = P.run_scenario(ps, plots, plan; seed=7, bau_out=log)
    ok = [cn for cn in cns if res[cn].status == "ok"]
    @test length(ok) >= 40 && any(w -> occursin("harvest prescriptions are experimental", w), warns)
    @test length(log["cycles"]) == 4 && [c["cycle"] for c in log["cycles"]] == [0, 1, 2, 3] && log["generator"] == "prescriptions"
    ev = log["events"]; names = Set(r.name for st in MODEL.classes["corporate"] for r in st.rules)
    @test length(ev) >= 10 && all(e -> e["kind"] in P.RX_KINDS && e["rule"] in names, ev)
    @test sum(sum(values(c["acres"])) for c in log["cycles"]) ≈ 10.0 * length(ev) ≈ sum(v["acres"] for v in values(log["cut_by_rule"]))
    @test sum(values(log["acres_by_rule_at_start"])) ≈ 2 * 10.0 * length(log["start"])      # (a unit stands under one rule of each of the two lists)
   
    for e in ev
      e["kind"] == "clearcut" || continue
      m = res[e["cn"]].metrics
      @test m[e["cycle"] + 1].tcuft == 0 || m[e["cycle"] + 1].rem_tcuft > 0
    end
    @test all(v -> v["inputs"]["owner"] == "corporate" && (v["rule"] == 0 || sum(v["H"]) >= 0), values(log["start"]))
    @test all(isfinite(getfield(m, f)) for cn in ok for m in res[cn].metrics for f in fieldnames(P.SCMetrics))
    log2 = Dict{String,Any}(); res2, _ = P.run_scenario(ps, plots, plan; seed=7, bau_out=log2)
    @test log2["events"] == ev && all(res2[cn].metrics[end].ba == res[cn].metrics[end].ba for cn in ok)
    log3 = Dict{String,Any}(); P.run_scenario(ps, plots, plan; seed=8, bau_out=log3)
    @test log3["events"] != ev && [v["H"] for v in values(log3["start"])] == [v["H"] for v in values(log["start"])]
    none = Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[])
    res0, _ = P.run_scenario(ps, plots, none; seed=7)
    @test sum(res[cn].metrics[end].ba for cn in ok) < sum(res0[cn].metrics[end].ba for cn in ok)
  end

  @testset "edited rules are the ones used; the owner class; one generator a plan" begin
    never = Dict{String,Any}("corporate" => Dict{String,Any}("rules" => Any[rule("none", Dict{String,Any}(), Dict{String,Any}())], "planting" => Dict{String,Any}()))
    l0 = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 2, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("rules" => never))]); seed=7, bau_out=l0)
    @test isempty(l0["events"]) && l0["model"]["edited"] == Dict("corporate" => ["none"]) && l0["model"]["classes_given_by_the_run"] == ["corporate"]
    all_ = Dict{String,Any}("corporate" => Dict{String,Any}("rules" => Any[rule("all", Dict{String,Any}(), Dict{String,Any}("thinning" => 100.0); share=0.3, from="above")], "planting" => Dict{String,Any}()))
    l1 = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("rules" => all_, "multiplier" => 1.0))]); seed=7, bau_out=l1)
    @test length(l1["events"]) >= 0.95 * length(l1["start"]) && all(e -> e["kind"] == "thinning" && e["share"] == 0.3 && e["rule"] == "all", l1["events"])
    nf = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "national forest"))]); bau_out=nf)
    co = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act]); bau_out=co)
    @test sum(sum(v["H"]) for v in values(nf["start"])) < sum(sum(v["H"]) for v in values(co["start"]))
    rec = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "recorded", "private_class" => "family", "reserved" => "recorded"))]); bau_out=rec)
    @test Set(v["inputs"]["owner"] for v in values(rec["start"])) ⊆ Set(["family", "national forest", "other federal", "state and local", "unknown"])
    rti = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "timber investment"))]); bau_out=rti)
    @test all(v -> v["inputs"]["owner"] == "timber investment", values(rti["start"])) && Set(e["rule"] for e in rti["events"]) ⊆ Set(r.name for st in MODEL.classes["timber investment"] for r in st.rules) && !isempty(rti["events"])
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "recorded", "private_class" => "tribal"))]))
    # owner "map": the caller gives each plot its class (an ownership map knows federal land as one class); a class the rules do not know takes the class `unknown`
    pm = [(cn=c, acres=10.0, owner=("federal", "family", "non-forest")[1 + i % 3]) for (i, c) in enumerate(cns)]
    mp = Dict{String,Any}(); P.run_scenario(ps, pm, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map", "federal_class" => "other federal"))]); bau_out=mp)
    @test mp["settings"]["owner"] == "map" && mp["settings"]["federal_class"] == "other federal"
    @test Set(v["inputs"]["owner"] for v in values(mp["start"])) == Set(["other federal", "family", "unknown"]) && sum(values(mp["acres_by_owner"])) ≈ 10.0 * length(cns) && haskey(mp["acres_by_owner"], "unknown")
    @test any(v -> v["inputs"]["owner"] == "unknown" && sum(v["H"]) > 0, values(mp["start"]))                         # a class the rules do not know: the rules of the class `unknown` (C34 am. 4), no longer "not cut"
    m0 = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map"))]); bau_out=m0)
    @test collect(keys(m0["acres_by_owner"])) == ["unknown"] && all(v -> v["inputs"]["owner"] == "unknown", values(m0["start"]))          # no class given: every unit is of the class `unknown`
    @test Set(e["rule"] for e in m0["events"]) ⊆ Set(r.name for st in MODEL.classes[P.RX_UNKNOWN] for r in st.rules) && any(v -> sum(v["H"]) > 0, values(m0["start"]))
    old = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => P.RX_UNKNOWN))]); bau_out=old)       # the class can be asked for by name too
    @test all(v -> v["inputs"]["owner"] == "unknown", values(old["start"])) && Set(e["rule"] for e in old["events"]) ⊆ Set(r.name for st in MODEL.classes[P.RX_UNKNOWN] for r in st.rules)
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map", "federal_class" => "federal"))]))
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "private"))]))
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act, Dict{String,Any}("kind" => "bau_harvest")]))
  end

  @testset "replicates are the runs' mean" begin
    logr = Dict{String,Any}()
    resr, _ = P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("replicates" => 3))]); seed=7, bau_out=logr)
    singles = [(l = Dict{String,Any}(); (P.run_scenario(ps, plots, plan; seed=7 + r, bau_out=l)[1], l)) for r in 0:2]
    cn = first(c for c in cns if resr[c].status == "ok")
    @test resr[cn].metrics[end].ba ≈ sum(s[1][cn].metrics[end].ba for s in singles) / 3
    @test logr["replicates"] == 3 && logr["kinds"] == collect(P.RX_KINDS)
    @test logr["cycles"][2]["acres"]["clearcut"] ≈ sum(s[2]["cycles"][2]["acres"]["clearcut"] for s in singles) / 3
    @test sum(v["acres"] for v in values(logr["cut_by_rule"])) ≈ sum(sum(values(c["acres"])) for c in logr["cycles"])
  end

  @testset "a stand's origin drawn from a chance given by the caller (a map stand's chance of being planted)" begin
    one = Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act])
    origin(pl; seed=7, plan=one) = (l = Dict{String,Any}(); w = P.run_scenario(ps, pl, plan; seed=seed, bau_out=l)[2]; (Dict(c => v["inputs"]["planted"] for (c, v) in l["start"]), w, l))
    rec, w0, _ = origin(plots)                                                              # the inventory records' own origin
    @test !any(occursin("is drawn at the start of every run", x) for x in w0)
    all1, w1, _ = origin([(cn=c, acres=10.0, planted_chance=1.0) for c in cns]); all0, _, _ = origin([(cn=c, acres=10.0, planted_chance=0.0) for c in cns])
    @test all(values(all1)) && !any(values(all0)) && length(all1) == length(rec)                                     # a chance of 1 and of 0 are a yes and a no
    @test count(occursin("the origin (planted or not) of $(length(cns)) of $(length(cns)) stands is drawn", x) for x in w1) == 1
    half = [(cn=c, acres=10.0, planted_chance=0.5) for c in cns]; h7, _, l7 = origin(half); h7b, _, _ = origin(reverse(half)); h8, _, _ = origin(half; seed=8)
    @test 10 < count(values(h7)) < length(h7) - 10                                                                  # a chance of a half: some of each
    @test h7 == h7b && h7 != h8                                                                                      # one draw a seed and a stand, whatever the order of the plots; another seed, another draw
    @test Set(v["rule"] for (c, v) in l7["start"] if h7[c]) != Set(v["rule"] for (c, v) in l7["start"] if !h7[c])      # the planted rules reach the stands drawn planted
    word, _, _ = origin([(cn=c, acres=10.0, planted=false, planted_chance=1.0) for c in cns]); @test !any(values(word))   # the caller's own word goes before the chance
    mix, _, _ = origin([i <= 30 ? (cn=c, acres=10.0, planted_chance=1.0) : (cn=c, acres=10.0) for (i, c) in enumerate(cns)])
    @test all(mix[c] == (i <= 30 ? true : rec[c]) for (i, c) in enumerate(cns) if haskey(mix, c))                     # a plot without a chance keeps its record's origin
    @test_throws ErrorException P.run_scenario(ps, [(cn=c, acres=10.0, planted_chance=1.5) for c in cns], one; seed=7)
    # replicates: every run its own draw (the seeds 7, 8, 9 as single runs)
    lr = Dict{String,Any}(); P.run_scenario(ps, half, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("replicates" => 3))]); seed=7, bau_out=lr)
    h9, _, l9 = origin(half; seed=9); _, _, l8 = origin(half; seed=8)
    @test lr["cycles"][1]["acres"]["clearcut"] ≈ (l7["cycles"][1]["acres"]["clearcut"] + l8["cycles"][1]["acres"]["clearcut"] + l9["cycles"][1]["acres"]["clearcut"]) / 3
    @test h9 != h7 && h9 != h8
    rules_at(l) = l["acres_by_rule_at_start"]; names = union(keys(rules_at(l7)), keys(rules_at(l8)), keys(rules_at(l9)))
    @test all(isapprox(get(rules_at(lr), k, 0.0), (get(rules_at(l7), k, 0.0) + get(rules_at(l8), k, 0.0) + get(rules_at(l9), k, 0.0)) / 3; rtol=1e-9) for k in names) && rules_at(l7) != rules_at(l8)   # the rules at the start: the runs' mean
    @test occursin("the first of the 3 runs", lr["start_of"])
    # the plots of one stand draw together; plots of different stands apart
    pairs2 = [(cn=c, acres=10.0, planted_chance=0.5, stand=string((i + 1) ÷ 2)) for (i, c) in enumerate(cns)]; hp, _, _ = origin(pairs2)
    @test all(hp[cns[i]] == hp[cns[i + 1]] for i in 1:2:length(cns) - 1 if haskey(hp, cns[i]) && haskey(hp, cns[i + 1])) && 3 < count(values(hp)) < length(hp) - 3
    # the survival model draws the same origins from the same chance
    bact = Dict{String,Any}("kind" => "bau_harvest", "owner" => "private", "diagnostics" => true); lb = Dict{String,Any}()
    _, wb = P.run_scenario(ps, half, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[bact]); seed=7, bau_out=lb)
    @test Dict(c => v["inputs"]["planted"] for (c, v) in lb["start"]) == h7 && any(occursin("is drawn at the start of every run", x) for x in wb)
  end
end
end
