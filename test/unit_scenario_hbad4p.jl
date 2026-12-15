# HBAD4P in the scenario engine (src/scenario_hbad4p.jl): the roster loads; a stand's cohort table becomes the kernel's stand table without loss; growth by
# cycle carries the state exactly (5 + 5 years = 10 years); the harvest, planting and establishment switches act as the engine's; a request of FIA plot
# visits is answered, not simulated. Needs the national FIA database and the roster results/params_yaml/gafl_hbad4p.yaml (skipped when either is missing).
#   ./julia_gdal.sh --project=. --threads=4 test/unit_scenario_hbad4p.jl
module UnitScenarioHBAD4P
using Test, Pan
const P = Pan
const H4 = P.HBAD4P
const SCEN = P.ScenarioConfig()
const ROSTER = joinpath(dirname(@__DIR__), "results", "params_yaml", "gafl_hbad4p.yaml")
if !isfile(SCEN.fia_db) || !isfile(ROSTER)
  @info "unit_scenario_hbad4p: FIA database or roster not found: skipped"
else
  ps = P.load_paramset(read(ROSTER, String), SCEN); set = ps.params.h4
  coh = [Dict("sym" => "PITA", "age" => 25.0, "tph" => 600.0, "qmd_cm" => 20.0, "ht_m" => 18.0, "cr" => 0.4),
         Dict("sym" => "PITA", "age" => 25.0, "tph" => 200.0, "qmd_cm" => 21.5, "ht_m" => 19.0, "cr" => 0.4),      # same key and class as the first: one cell, two trees
         Dict("sym" => "QUNI", "age" => 15.0, "tph" => 300.0, "qmd_cm" => 12.0, "ht_m" => 11.0, "cr" => 0.5),
         Dict("sym" => "ACNI5", "age" => 35.0, "tph" => 40.0, "qmd_cm" => 30.0, "ht_m" => NaN, "cr" => 0.35),      # no own key: the hardwood group; no height: the key's allometry
         Dict("sym" => "_S", "age" => 45.0, "tph" => 30.0, "qmd_cm" => 28.0, "ht_m" => 20.0, "cr" => 0.3),
         Dict("sym" => "PITA", "age" => 2.0, "tph" => 500.0, "qmd_cm" => 1.5, "ht_m" => 1.5, "cr" => 0.6)]         # below 1 inch: not part of the stand table
  kept = coh[1:5]
  plots = [(cn="gen:1", acres=12.0, l4="8.5.3.75e", cohorts=coh, lon=-82.31, lat=30.34), (cn="gen:2", acres=5.0, l4="8.5.3.75e", cohorts=Any[], lon=-82.30, lat=30.35)]
  ba_in = sum(c["tph"] * pi / 4 * (c["qmd_cm"] / 100)^2 for c in kept) * P.SC_M2HA_TO_FT2AC; tpa_in = sum(c["tph"] for c in kept) * P.SC_HA_PER_AC
  @testset "the roster" begin
    @test ps.plugin === P.HBAD4PEngine && ps.meta.plugin == "hbad4p" && length(set.keys) == length(set.P) >= 3 && "_S" in set.keys && "_H" in set.keys
    @test set.keys[P._h4_key(ps, "PITA")] == "PITA" && set.keys[P._h4_key(ps, "ACNI5")] == "_H" && set.keys[P._h4_key(ps, "_S")] == "_S" && set.keys[P._h4_key(ps, "PIGL")] == "_S"
    @test set.calibrated || any(occursin("not a calibration", x) for x in ps.meta.warnings)
    @test_throws ErrorException P.load_paramset(replace(read(ROSTER, String), r"^  \"κ\":.*$"m => ""), SCEN)            # a global is missing
  end
  @testset "the start state is the table" begin
    st, small = P._h4_stand(ps, P._gen_table(SCEN, coh)); sm = P._h4_summary(ps, st); cells = P._h4_cells(set, st)
    @test small == 500.0 && isapprox(sm.ba, ba_in; rtol=1e-9) && isapprox(sm.tpa, tpa_in; rtol=1e-9)
    k = P._h4_key(ps, "PITA"); j = H4.dclass(20.0); n, dq, h, a = cells[(k, j)]
    @test H4.dclass(21.5) == j && isapprox(n, 800.0; rtol=1e-12) && isapprox(dq, sqrt((600 * 20.0^2 + 200 * 21.5^2) / 800); rtol=1e-12) && isapprox(h, (600 * 18 + 200 * 19) / 800; rtol=1e-12) && isapprox(a, 25.0)
    kh = P._h4_key(ps, "ACNI5"); @test isapprox(cells[(kh, H4.dclass(30.0))][3], H4.hstar(set.P[kh], set.G, 30.0); rtol=1e-12)
    _, lw = H4.lanes(set.lanemode); @test all(isapprox(sum(first, st.atoms[P._h4_cell(k, j, v)]), 800.0 * lw[v]; rtol=1e-12) for v in 1:H4.NL)
    @test all(length(at) <= H4.NATOM for at in values(st.atoms))
  end
  @testset "growth carries the state exactly" begin
    tabs = H4.Tabs(set.P, set.G); mk() = P._h4_stand(ps, P._gen_table(SCEN, coh))[1]; a = [mk()]; b = [mk()]; w = [set.wn_median]; t = [set.t_median]; c = [H4.CREF]
    P._h4_grow!(set, set.P, tabs, a, 10, w, w, t, c); P._h4_grow!(set, set.P, tabs, b, 5, w, w, t, c); P._h4_grow!(set, set.P, tabs, b, 5, w, w, t, c)
    sa = P._h4_summary(ps, a[1]); sb = P._h4_summary(ps, b[1])
    @test isapprox(sa.ba, sb.ba; rtol=1e-9) && isapprox(sa.tpa, sb.tpa; rtol=1e-9) && isapprox(sa.tcuft, sb.tcuft; rtol=1e-9)
    @test isfinite(sa.ba) && sa.ba > ba_in && all(length(at) <= H4.NATOM for at in values(a[1].atoms))
    # the kernel's own run of the same store gives the same cell totals
    st = mk(); nk = length(set.keys); nc = P._h4_ncell(set); lz, lw = H4.lanes(set.lanemode)
    sp = Int32[k for k in 1:nk for _ in 1:H4.NCLS for _ in 1:H4.NL]; cl = Int8[j for _ in 1:nk for j in 1:H4.NCLS for _ in 1:H4.NL]; ln = Int8[v for _ in 1:nk for _ in 1:H4.NCLS for v in 1:H4.NL]
    seed0 = falses(nk, 1); for (li, at) in st.atoms; k = (li - 1) ÷ (H4.NCLS * H4.NL) + 1; sum(n for (n, d) in at if d >= H4.DSEED; init=0.0) > 0 && (seed0[k, 1] = true); end
    big = zeros(nk); for (li, at) in st.atoms, (n, d) in at; d >= H4.DSEED && (big[(li - 1) ÷ (H4.NCLS * H4.NL) + 1] += n); end; seed0 .= reshape(big .>= H4.SEED_MIN, nk, 1)
    S = H4.make_sites4([1, nc + 1], nk, sp, cl, ln, collect(pairs(st.atoms)), copy(st.H), copy(st.A), [10], [0.0], [false], w, w, t, c, seed0, lz, lw); H4.simulate!(S, set.P, set.G)
    @test isapprox(sum(S.N), sa.tpa / P.SC_HA_PER_AC; rtol=1e-9) && isapprox(sum(S.B) * P.SC_M2HA_TO_FT2AC, sa.ba; rtol=1e-9)
  end
  @testset "a run: rows, determinism, regeneration, switches" begin
    plan = Dict("cycles" => 3, "period" => 10, "actions" => Any[])
    r, w = P.run_scenario(ps, plots, plan; seed=2); m = r["gen:1"].metrics
    @test r["gen:1"].status == "ok" && r["gen:2"].status == "ok" && length(m) == 4 && m[1].year == 2025 && m[end].year == 2055
    @test isapprox(m[1].ba, ba_in; rtol=1e-9) && isapprox(m[1].tpa, tpa_in; rtol=1e-9) && all(x -> isfinite(x.ba) && isfinite(x.tcuft) && x.ba >= 0, m)
    @test r["gen:2"].metrics[1].ba == 0.0 && r["gen:2"].metrics[end].tpa > 0                       # a bare stand regenerates
    @test any(occursin("below 1 inch", x) for x in w) && any(occursin("generative stand cohorts", x) for x in w)
    r2, _ = P.run_scenario(ps, plots, plan; seed=2); @test [x.ba for x in r2["gen:1"].metrics] == [x.ba for x in m]
    r3, _ = P.run_scenario(ps, plots, plan; seed=2, establishment=false)
    @test r3["gen:2"].metrics[end].tpa == 0.0 && r3["gen:1"].metrics[end].tpa <= tpa_in            # no establishment: no new trees
    ks = sum(v[1] for v in values(r["gen:1"].dist[2025])); @test isapprox(ks, tpa_in; rtol=1e-9)    # the species x 2-inch tally holds the same trees
    r4, w4 = P.run_scenario(ps, [(cn="20344681010478", acres=1.0, l4="", cohorts=nothing, lon=NaN, lat=NaN)], plan)
    @test r4["20344681010478"].status == "no_data" && any(occursin("FIA plot visits", x) for x in w4)
    @test_throws ErrorException P.run_scenario(ps, [plots[1], (cn="20344681010478", acres=1.0, l4="", cohorts=nothing, lon=NaN, lat=NaN)], plan)
    println("hbad4p: start BA $(round(m[1].ba; digits=1)) ft2/ac, TPA $(round(m[1].tpa; digits=0)); year 30 BA $(round(m[end].ba; digits=1)), TPA $(round(m[end].tpa; digits=0)), ",
            "ft3/ac $(round(m[1].tcuft; digits=0)) -> $(round(m[end].tcuft; digits=0)); bare stand at year 30: BA $(round(r["gen:2"].metrics[end].ba; digits=1)), TPA $(round(r["gen:2"].metrics[end].tpa; digits=0))")
  end
  @testset "management" begin
    mk() = P._h4_stand(ps, P._gen_table(SCEN, coh))[1]; all_ok = k -> true
    st = mk(); rb, rv, rs = P._h4_remove!(ps, st, Dict("removal" => Dict("type" => "residual_ba", "value" => 60.0, "direction" => "below")), all_ok); s1 = P._h4_summary(ps, st)
    @test isapprox(s1.ba, 60.0; rtol=1e-9) && rv > 0 && s1.qmd > P._h4_summary(ps, mk()).qmd                   # thinned from below to the target: the mean tree is larger
    st = mk(); P._h4_remove!(ps, st, Dict("removal" => Dict("type" => "residual_tpa", "value" => 200.0, "direction" => "above")), all_ok); s2 = P._h4_summary(ps, st)
    @test isapprox(s2.tpa, 200.0; rtol=1e-9) && s2.qmd < P._h4_summary(ps, mk()).qmd
    st = mk(); P._h4_remove!(ps, st, Dict("removal" => Dict("type" => "clearcut"), "selection" => Dict("dbh_lo" => 7.0)), all_ok)
    @test all(v[2] / 2.54 < 7.0 for v in values(P._h4_cells(set, st))) && !isempty(st.atoms)                  # only the cells of 7 in and more are cut
    st = mk(); t0 = P._h4_summary(ps, st).tpa; P._h4_plant!(ps, st, "PITA", 400.0, 90.0); s3 = P._h4_summary(ps, st)
    @test isapprox(s3.tpa, t0 + 360.0; rtol=1e-9) && st.planted && all(length(at) <= H4.NATOM for at in values(st.atoms))
    plan = Dict("cycles" => 3, "period" => 10, "actions" => Any[Dict("kind" => "harvest", "cycle" => 1, "removal" => Dict("type" => "clearcut"), "selection" => Dict("species" => "all"),
                                                                 "plant_after" => Dict("species" => "PITA", "tpa" => 500, "survival" => 100))])
    r, _ = P.run_scenario(ps, plots[1:1], plan; seed=2); m = r["gen:1"].metrics
    @test m[2].rem_tcuft > 0 && isapprox(m[2].rem_tcuft, m[2].tcuft; rtol=1e-9) && m[3].tpa >= 300 && m[3].ba < m[2].ba          # everything standing at the cut is removed; the planted stand follows
    plan2 = Dict("cycles" => 2, "period" => 10, "actions" => Any[Dict("kind" => "harvest", "cycle" => 0, "removal" => Dict("type" => "clearcut"), "selection" => Dict("species" => "PITA"))])
    r5, _ = P.run_scenario(ps, plots[1:1], plan2; seed=2); pita = Int16(ps.spcd["PITA"])
    @test r5["gen:1"].metrics[1].rem_tcuft > 0 && r5["gen:1"].metrics[1].rem_tcuft < r5["gen:1"].metrics[1].tcuft                  # only the loblolly pine is cut
  end
  @testset "seeding (HBAD4P+S, H30)" begin
    bare = plots[2:2]; yearly(actions) = P.run_scenario(ps, bare, Dict("cycles" => 12, "period" => 1, "actions" => actions); seed=2)[1]["gen:2"]
    pita = Int16(ps.spcd["PITA"]); piel = Int16(ps.spcd["PIEL"]); of(r, y, sp) = sum((v[1] for (k, v) in r.dist[2025 + y] if k[1] == sp); init=0.0)
    lead(r, y) = (d = Dict{Int16,Float64}(); for (k, v) in r.dist[2025 + y]; d[k[1]] = get(d, k[1], 0.0) + v[2]; end; argmax(d))
    none = yearly(Any[]); ev = yearly(Any[Dict("kind" => "plant", "cycle" => 0, "species" => "PITA")])
    tp(r) = [x.tpa for x in r.metrics]; more(r, base, y, sp) = of(r, y, sp) - of(base, y, sp)       # (a year's row is the state BEFORE that year's actions)
    ev5 = yearly(Any[Dict("kind" => "plant", "cycle" => 0, "species" => "PITA", "lag" => 5)])        # the same event, its trees a year later: the same stand until the trees come in
    @test tp(yearly(Any[])) == tp(none)                                                               # S1: without an event the engine is as it was (one growth call a cycle)
    @test tp(ev)[1:4] == tp(ev5)[1:4] && isapprox(more(ev, ev5, 4, pita), 480.0; rtol=1e-9)          # the trees are in the 1-inch class 4 years after the event: 480 an acre of loblolly by default
    @test isapprox(ev.metrics[5].tpa - ev5.metrics[5].tpa, 480.0; rtol=1e-9) && all(abs(more(ev, none, y, pita)) < 25 for y in 0:3)   # (before that the stand differs from an unplanted one only by counting as planted)
    @test lead(ev, 10) == pita                                                                        # S2: the event's species leads at 10 years
    now = yearly(Any[Dict("kind" => "plant", "cycle" => 0, "species" => "PITA", "tpa" => 300, "survival" => 50, "lag" => 0)])
    @test isapprox(more(now, none, 1, pita), 150.0; atol=15.0) && now.metrics[1].tpa == 0.0           # lag 0: at once, as before (in the next row); trees an acre x survival
    dflt = yearly(Any[Dict("kind" => "plant", "cycle" => 0)]); piel5 = yearly(Any[Dict("kind" => "plant", "cycle" => 0, "species" => "PIEL", "lag" => 5)])
    @test tp(dflt)[1:4] == tp(piel5)[1:4] && isapprox(more(dflt, piel5, 4, piel), 395.0; rtol=1e-9)   # no species given: the one most planted in the ecoregion (8.5.3: slash, 395 an acre)
    share(r, y) = (d = Dict{Int,Float64}(); for (k, v) in r.dist[2025 + y]; d[Int(k[1])] = get(d, Int(k[1]), 0.0) + v[2]; end; t = sum(values(d)); sort([(k, round(100v / t; digits=1)) for (k, v) in d if v / t > 0.03]; by=last, rev=true))
    println("hbad4p+s: basal-area shares (%) by species at 10 years: unplanted ", share(none, 10), " | loblolly planted ", share(ev, 10), " | slash planted (the default here) ", share(dflt, 10))
    run3(actions) = P.run_scenario(ps, bare, Dict("cycles" => 4, "period" => 3, "actions" => actions); seed=2)[1]["gen:2"]
    late = run3(Any[Dict("kind" => "plant", "cycle" => 1, "species" => "PITA")]); none3 = run3(Any[])
    @test abs(more(late, none3, 6, pita)) < 25 && more(late, none3, 9, pita) >= 400                   # an event at year 3: the trees come in at year 7, inside a later cycle
    @test_throws ErrorException yearly(Any[Dict("kind" => "plant", "cycle" => 0, "species" => "PITA", "lag" => -1)])
    println("hbad4p+s: a bare stand planted with loblolly (480 an acre at 1 in, 4 years after the event): BA ft2/ac at 7 years $(round(ev.metrics[8].ba; digits=1)), at 10 years $(round(ev.metrics[11].ba; digits=1)), ",
            "TPA $(round(ev.metrics[11].tpa; digits=0)); unplanted: $(round(none.metrics[8].ba; digits=1)), $(round(none.metrics[11].ba; digits=1)) (FIA planted stands: 44 at ages 6 to 7, 81 at 9 to 11; bar S3 is read over the val sites, not here)")
  end
end
end
