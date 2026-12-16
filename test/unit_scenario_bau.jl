# Business-as-usual harvest in the scenario engine (src/scenario_bau.jl; conv/DECISIONS.md C18).
#   B1: the reader of the model file gives the file's test rows their yearly rates;
#   the rate's parts (year levels, missing values, classes the model does not know);
#   a run: cuttings happen, are reported per cycle, are repeatable, and replicates are the runs' mean.
# The run needs the national FIA database (PAN_FIA_DB, opened READ_ONLY); that part is skipped when it is not available.
module UnitScenarioBAU
using Test, Pan, DuckDB, DataFrames
const P = Pan
const YAML_PATH = joinpath(dirname(@__DIR__), "results", "params_yaml", "r4_hbad2_v2j.yaml")
const MODEL = P.load_bau_model(P.BAU_R4)                       # the eight States' file (C18)
const GAFL = P.load_bau_model(P.BAU_GAFL)                     # Georgia and Florida (C42)

@testset "B1: the file's test rows" begin
  @test length(MODEL.tests) >= 50
  @test P.bau_selftest(MODEL) < 1e-8
  @test MODEL.about["bars"]["X1"] && MODEL.about["bars"]["X3"]  # the file says what the model says, and as a generator its totals are the recorded ones (X2 is a reading of the model, reported with every run)
end

@testset "the rate's parts" begin
  k = MODEL.kinds["clearcut"]; last = k.year_first + length(k.year_effect) - 1
  @test P.bau_year(k, last, "recent", 0.0) == k.year_effect[end]
  @test P.bau_year(k, last + 1, "recent", 0.0) == k.year_recent
  @test P.bau_year(k, nothing, "long_run", log(2.0)) ≈ k.year_long_run + log(2.0)
  @test P.bau_year(k, k.year_first - 5, "recent", 0.0) == k.year_effect[1]
  @test k.year_recent ≈ sum(k.year_effect[end-4:end]) / 5
  x = Dict{String,Any}("ba" => 100.0, "tree_dia" => 9.0, "tree_height" => 60.0, "softwood_share" => 0.9, "site_class" => 4.0, "forest_type" => "Loblolly / shortleaf pine group",
                       "planted" => true, "cut_before" => false, "disturbed_before" => false, "owner" => "private", "reserved" => false, "lat" => 32.5, "lon" => -83.5)
  base = P.bau_static(k, x)
  @test isfinite(base)
  @test P.bau_static(k, merge(x, Dict{String,Any}("owner" => "national forest"))) < base                    # public land is cut less
  @test P.bau_static(k, merge(x, Dict{String,Any}("forest_type" => "a type the model never saw"))) ≈ base - k.classes["forest_type"]["Loblolly / shortleaf pine group"]
  @test P.bau_static(k, merge(x, Dict{String,Any}("tree_dia" => NaN))) ≈ base - P._bau_along(k.curves["tree_dia"], 9.0) + k.curves["tree_dia"].missing_value
  @test isfinite(P._bau_field(k, 32.5, -83.5))
  @test abs(P._bau_field(k, 80.0, 10.0)) < 1e-9                # beyond the box the field is held at its edge value, zero
  @test P._bau_along(k.age, 1e6) == k.age.y[end] && P._bau_along(k.age, -5.0) == k.age.y[1] && P._bau_along(k.age, NaN) == k.age.missing_value
end

@testset "Georgia and Florida's file" begin
  @test length(GAFL.tests) >= 100 && P.bau_selftest(GAFL) < 1e-8 && GAFL.order == [P.BAU_KINDS2...]
  @test GAFL.about["bars"]["the tables are the fitted model"]
  @test all(sum(k.year_effect[end-4:end]) / 5 ≈ k.year_recent for k in values(GAFL.kinds))
  @test haskey(GAFL.takes, "family") && all(haskey(GAFL.takes["unknown"], k) for k in GAFL.order[2:end]) && all(length(w.shares) == 10 && size(w.take) == (3, length(GAFL.edges)) for c in values(GAFL.takes) for w in values(c))
  at(lat, lon) = (lat=lat, lon=lon)
  withenv("PAN_BAU_MODEL" => nothing) do
    @test P.bau_model_path([at(32.5, -83.5), at(28.0, -81.5), at(NaN, NaN)]) == P.BAU_GAFL       # Georgia, Florida, no place given
    @test P.bau_model_path([at(32.5, -83.5), at(32.5, -87.0)]) == P.BAU_R4                        # one stand in Alabama
    @test all(p -> P.bau_model_path([at(p...)]) == P.BAU_R4, ((33.56, -81.72), (34.85, -82.4), (32.6, -85.4), (31.0, -88.0)))       # Aiken and Greenville in South Carolina, Auburn and the south-west of Alabama
    @test all(p -> P.bau_model_path([at(p...)]) == P.BAU_GAFL, ((33.45, -82.1), (31.2, -81.6), (34.8, -85.4), (30.5, -87.2), (25.4, -80.7)))      # Augusta, Brunswick, the north-west of Georgia, Pensacola, the Everglades
  end
  @test [P.bau_group(c, s) for (c, s) in ((131, true), (111, true), (121, true), (110, true), (802, false), (611, false), (316, false), (-1, true), (-2, false))] ==
        ["loblolly pine", "slash pine", "longleaf pine", "other softwood", "oak", "sweetgum", "other hardwood", "other softwood", "other hardwood"]
  @test [P.bau_group_sym(0, false, s) for s in ("_GRP_28_LST", "_GRP_25_HST", "_GRP_41_HST", "_GRP_3_LST", "_H_LST")] == ["oak", "oak", "other hardwood", "other hardwood", "other hardwood"] && P.bau_group_sym(0, true, "_GRP_3_LST") == "other softwood" && P.bau_group_sym(131, true, "PITA") == "loblolly pine"
  a = P.bau_all_trees([(1000.0, 5.0, 4.0, false), (100.0, 30.0, 20.0, true), (50.0, 25.0, 15.0, false)])          # basal area in proportion 25000 : 90000 : 31250, from the lowest 25000, 56250, 146250
  @test a.all_dia ≈ sqrt(146250 / 1150) / 2.54 && a.all_height ≈ 20 * 3.280839895 && a.all_softwood ≈ 90 / 146.25 && all(isnan, values(P.bau_all_trees(Tuple{Float64,Float64,Float64,Bool}[])))
  let m4 = P.load_bau_model(P.BAU_R4), s = (ba=1.0, tree_dia=9.0, tree_height=60.0, softwood_share=0.9, all_dia=3.0, all_height=50.0, all_softwood=0.5, leading="oak", leading_share=1.0, leading_ba=1.0, leading_height=1.0)
    b = P.BauUnit(20.0, 0, false, "x", false, false, "private", false, 4.0, 32.0, -83.0, "unknown"); @test P._bau_inputs(GAFL, b, s)["tree_dia"] == 3.0 && P._bau_inputs(GAFL, b, s)["tree_height"] == 50.0 && P._bau_inputs(GAFL, b, s)["softwood_share"] == 0.5 && P._bau_inputs(m4, b, s)["tree_dia"] == 9.0 && P._bau_inputs(m4, b, s)["softwood_share"] == 0.9
  end
  let k = GAFL.kinds["clearcut"]; @test P.bau_year(k, 2015, "recent", log(2)) ≈ P.bau_year(k, 2015, "recent", 0.0) + log(2); end      # the multiplier scales the fitted calendar years too
  l = P.bau_leading(["oak", "loblolly pine", "oak"], [10.0, 30.0, 25.0], [40.0, 70.0, 60.0], 130.0)
  @test l.leading == "oak" && l.leading_share ≈ 35 / 65 && l.leading_ba ≈ 70.0 && l.leading_height ≈ (400 + 1500) / 35
  @test P.bau_leading(["oak", "loblolly pine"], [5.0, 5.0], [40.0, 70.0], 10.0).leading == "loblolly pine"      # a tie: the first of the groups' order
  @test P.bau_leading(String[], Float64[], Float64[], 0.0) == (leading="none", leading_share=0.0, leading_ba=0.0, leading_height=0.0)
end

const SCEN = P.ScenarioConfig()
if !isfile(SCEN.fia_db)
  @info "unit_scenario_bau: no FIA database at $(SCEN.fia_db); the run is skipped"
else
  db = DuckDB.DB(SCEN.fia_db; readonly=true); con = DuckDB.DBInterface.connect(db)
  cns = String.(DataFrame(DuckDB.DBInterface.execute(con, """SELECT p.CN cn FROM PLOT p JOIN (SELECT DISTINCT plt_cn k FROM $(SCEN.cohort_table) WHERE epa_l3 IN ('8.3.5','8.5.3')) c
      ON c.k = concat_ws('_', p.STATECD, p.UNITCD, p.COUNTYCD, p.PLOT) WHERE p.INVYR BETWEEN 2012 AND 2019 AND p.STATECD = 13 ORDER BY p.CN LIMIT 60""")).cn)
  DuckDB.DBInterface.close!(con); DuckDB.close(db)
  ps = P.load_paramset(read(YAML_PATH, String), SCEN)
  plots = [(cn=c, acres=10.0) for c in cns]
  act = Dict{String,Any}("kind" => "bau_harvest", "owner" => "private", "multiplier" => 6.0, "diagnostics" => true)    # six times the rates: enough cuttings in 60 plots to test on
  plan = Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[act])

  @testset "a run under business as usual" begin
    log = Dict{String,Any}()
    res, warns = P.run_scenario(ps, plots, plan; seed=7, bau_out=log)
    ok = [cn for cn in cns if res[cn].status == "ok"]
    @test length(ok) >= 40
    @test length(log["cycles"]) == 4 && [c["cycle"] for c in log["cycles"]] == [0, 1, 2, 3]            # the start of every cycle, not the last row
    ev = log["events"]
    @test length(ev) >= 10 && all(e -> e["kind"] in P.BAU_KINDS2, ev)
    @test sum(sum(values(c["acres"])) for c in log["cycles"]) ≈ 10.0 * length(ev)
    for e in ev                                             # a cutting shows as removed volume on its cycle's row, unless nothing merchantable stood there
      e["kind"] == "clearcut" || continue
      m = res[e["cn"]].metrics
      @test m[e["cycle"] + 1].tcuft == 0 || m[e["cycle"] + 1].rem_tcuft > 0
    end
    cc = [e for e in ev if e["kind"] == "clearcut" && e["cycle"] <= 2 && res[e["cn"]].metrics[e["cycle"] + 1].ba >= 40]      # clearcuts of stands that held something
    @test !isempty(cc) && log["kinds"] == [P.BAU_KINDS2...]
    for e in cc                                             # five years later: next to nothing where it was left to regenerate, the planted trees where it was planted (600 per acre x 80 %)
      after = res[e["cn"]].metrics[e["cycle"] + 2]
      @test isempty(e["planted"]) ? after.ba < 15 : 300 <= after.tpa <= 600
    end
    @test any(e -> isempty(e["planted"]), cc) && any(e -> !isempty(e["planted"]), cc)
    @test all(isfinite(getfield(m, f)) for cn in ok for m in res[cn].metrics for f in fieldnames(P.SCMetrics))
    H = [sum(v["H"]) for v in values(log["start"])]
    @test all(h -> isfinite(h) && h > 0, H)
    log2 = Dict{String,Any}(); res2, _ = P.run_scenario(ps, plots, plan; seed=7, bau_out=log2)
    @test log2["events"] == ev && all(res2[cn].metrics[end].ba == res[cn].metrics[end].ba for cn in ok)   # the same seed, the same cuttings
    log3 = Dict{String,Any}(); P.run_scenario(ps, plots, plan; seed=8, bau_out=log3)
    @test log3["events"] != ev                                                                          # another seed, other cuttings
    @test [v["H"] for v in values(log3["start"])] == [v["H"] for v in values(log["start"])]           # ... from the same rates
    none = Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[])
    res0, _ = P.run_scenario(ps, plots, none; seed=7)
    @test sum(res[cn].metrics[end].ba for cn in ok) < sum(res0[cn].metrics[end].ba for cn in ok)         # cutting leaves less standing than no cutting
  end

  @testset "replicates are the runs' mean" begin
    logr = Dict{String,Any}()
    resr, _ = P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 4, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("replicates" => 3))]); seed=7, bau_out=logr)
    singles = [(l = Dict{String,Any}(); (P.run_scenario(ps, plots, plan; seed=7 + r, bau_out=l)[1], l)) for r in 0:2]
    cn = first(c for c in cns if resr[c].status == "ok")
    @test resr[cn].metrics[end].ba ≈ sum(s[1][cn].metrics[end].ba for s in singles) / 3
    @test logr["replicates"] == 3
    @test logr["cycles"][2]["acres"]["clearcut"] ≈ sum(s[2]["cycles"][2]["acres"]["clearcut"] for s in singles) / 3
    @test logr["cycles"][2]["acres_min"]["clearcut"] <= logr["cycles"][2]["acres"]["clearcut"] <= logr["cycles"][2]["acres_max"]["clearcut"]
  end

  @testset "plots of one stand are cut together" begin
    two = Dict{String,Any}()
    P.run_scenario(ps, [(cn=c, acres=10.0, stand=(i <= 30 ? "a" : "b")) for (i, c) in enumerate(cns)], plan; seed=7, bau_out=two)
    first_half = Set(cns[1:30])
    for cyc in 0:3, half in (true, false)
      kinds = Set(e["kind"] for e in two["events"] if e["cycle"] == cyc && (e["cn"] in first_half) == half)
      n = count(e -> e["cycle"] == cyc && (e["cn"] in first_half) == half, two["events"])
      @test isempty(kinds) || (length(kinds) == 1 && n >= 20)        # all of the stand's simulated plots, one kind
    end
  end

  @testset "the owner: the scenario's, the plot's own, the recorded one" begin
    pub = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "national forest"))]); bau_out=pub)
    prv = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act]); bau_out=prv)
    @test sum(sum(v["H"]) for v in values(pub["start"])) < sum(sum(v["H"]) for v in values(prv["start"]))
    own = Dict{String,Any}(); P.run_scenario(ps, [(cn=c, acres=10.0, owner="national forest", reserved=false) for c in cns],
                                             Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act]); bau_out=own)
    @test all(own["start"][c]["H"] == pub["start"][c]["H"] for c in keys(pub["start"]))                 # a plot's own owner goes before the scenario's
    rec = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "recorded", "reserved" => "recorded"))]); bau_out=rec)
    @test Set(v["inputs"]["owner"] for v in values(rec["start"])) ⊆ Set(["private", "national forest", "other federal", "state and local", "unknown"])
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "nobody"))]))
    kinds = ["family", "corporate", "timber investment", "federal", "state and local", "unknown forest"]                 # the owner from a map: the map's classes as the model's
    mp = Dict{String,Any}(); P.run_scenario(ps, [(cn=c, acres=10.0, owner=kinds[mod1(i, 6)]) for (i, c) in enumerate(cns)],
      Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map", "federal_class" => "other federal"))]); bau_out=mp)
    want = Dict("family" => "private", "corporate" => "private", "timber investment" => "private", "federal" => "other federal", "state and local" => "state and local", "unknown forest" => "unknown forest")
    @test all(mp["start"][c]["inputs"]["owner"] == want[kinds[mod1(i, 6)]] for (i, c) in enumerate(cns) if haskey(mp["start"], c)) && length(mp["start"]) >= 40
    wm = P.run_scenario(ps, [(cn=c, acres=10.0, owner=kinds[mod1(i, 6)]) for (i, c) in enumerate(cns)], Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map"))]))[2]
    said = [match(r"(\d+) of (\d+) stands have an owner on the map that the survival model does not know", x) for x in wm]; said = [m for m in said if m !== nothing]
    @test length(said) == 1 && parse(Int, said[1][1]) == count(v -> v["inputs"]["owner"] == "unknown forest", values(mp["start"])) > 0 && parse(Int, said[1][2]) == length(mp["start"])      # said, with their number among the stands run
    @test !any(occursin("does not know", x) for x in P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act]))[2])
    m0 = Dict{String,Any}(); P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map"))]); bau_out=m0)
    @test all(v["inputs"]["owner"] == "unknown" for v in values(m0["start"]))                                           # no owner given by the caller: unknown, as a plot without a record
    @test_throws ErrorException P.run_scenario(ps, plots, Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[merge(act, Dict{String,Any}("owner" => "map", "federal_class" => "state"))]))
  end
end
end
