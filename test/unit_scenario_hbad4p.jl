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
  @testset "the harvest generators: prescriptions and the survival model" begin
    st = P._h4_stand(ps, P._gen_table(SCEN, coh))[1]; sm = P._h4_summary(ps, st); rxs = P._h4_harvest_state(ps, st, :rx); bs = P._h4_harvest_state(ps, st, :bau)
    dp = sqrt((600 * 20.0^2 + 200 * 21.5^2) / 800); hh = H4.hstar(set.P[P._h4_key(ps, "ACNI5")], set.G, 30.0)
    big = [(800.0, dp, (600 * 18 + 200 * 19) / 800, true), (40.0, 30.0, hh, false), (30.0, 28.0, 20.0, true)]          # the cells of 5 in and more (the oak, 12 cm, is not one): n, D, H, softwood
    w = [b[1] * b[2]^2 for b in big]; bba = sum(b[1] * pi / 4 * (b[2] / 100)^2 for b in big) * P.SC_M2HA_TO_FT2AC
    @test isapprox(rxs.ba, sm.ba; rtol=1e-12) && isapprox(rxs.big_ba, bba; rtol=1e-9) && isapprox(rxs.qmd, sqrt(sum(w) / 870) / 2.54; rtol=1e-9)
    @test isapprox(rxs.height, sum(w[i] * big[i][3] for i in 1:3) / sum(w) * 3.280839895; rtol=1e-9) && isapprox(rxs.softwood_share, (w[1] + w[3]) / sum(w); rtol=1e-9)
    @test bs.ba == rxs.ba && bs.tree_dia == rxs.qmd && bs.softwood_share == rxs.softwood_share && bs.big_ba == rxs.big_ba && isapprox(bs.tree_height, big[1][3] * 3.280839895; rtol=1e-9)   # 80 % of those trees are below the pines' height
    @test isapprox(rxs.mean_age, bs.mean_age) && 15 < rxs.mean_age < 45
    e0 = P._h4_harvest_state(ps, P._h4_stand(ps, P._gen_table(SCEN, Any[]))[1], :rx); b0 = P._h4_harvest_state(ps, P._h4_stand(ps, P._gen_table(SCEN, Any[]))[1], :bau)
    @test e0.ba == 0 && e0.qmd == 0 && e0.big_ba == 0 && isnan(e0.mean_age) && isnan(b0.tree_dia) && b0.big_ba == 0          # bare ground, as the generators' tables have it
    rule(name, rates; share=0.5, from="below") = Dict{String,Any}("name" => name, "if" => Dict{String,Any}(), "cut_a_year_pct" => rates,
      "removal" => Dict{String,Any}(k => Dict{String,Any}("share_of_basal_area" => (k == "clearcut" ? 1.0 : share), "from" => (k == "clearcut" ? "across" : from)) for k in P.RX_KINDS))
    cls(r; planting=Dict{String,Any}()) = Dict{String,Any}("family" => Dict{String,Any}("rules" => Any[r], "planting" => planting))
    act(rules) = Dict{String,Any}("kind" => "rx_harvest", "owner" => "family", "diagnostics" => true, "rules" => rules)
    one = plots[1:1]
    function runx(a; cycles=1, period=5, seed=3)
      l = Dict{String,Any}(); rw = P.run_scenario(ps, one, Dict{String,Any}("cycles" => cycles, "period" => period, "actions" => Any[a]); seed=seed, bau_out=l)
      (rw[1]["gen:1"], l, rw[2])
    end
    none, _, _ = runx(Dict{String,Any}("kind" => "harvest", "cycle" => 99, "removal" => Dict("type" => "clearcut")))        # nothing cut
    thin, lt, wt = runx(act(cls(rule("all", Dict{String,Any}("thinning" => 100.0); share=0.3, from="above"))))
    @test lt["generator"] == "prescriptions" && length(lt["events"]) == 1 && lt["events"][1]["kind"] == "thinning" && lt["events"][1]["share"] == 0.3 && lt["events"][1]["rule"] == "all"
    @test thin.metrics[1].rem_tcuft > 0 && thin.metrics[1].rem_tcuft < thin.metrics[1].tcuft && thin.metrics[2].ba < none.metrics[2].ba && thin.metrics[1].ba == none.metrics[1].ba
    @test any(w -> occursin("harvest prescriptions are experimental", w), wt) && !any(w -> occursin("not available for this engine", w), wt)
    st2 = P._h4_stand(ps, P._gen_table(SCEN, coh))[1]                                                                        # the same cutting by hand: 0.3 of the basal area of the trees of 5 in and more, from above
    P._h4_remove!(ps, st2, Dict{String,Any}("selection" => Dict{String,Any}("dbh_lo" => 5.0), "removal" => Dict{String,Any}("type" => "residual_ba", "value" => rxs.ba - 0.3 * rxs.big_ba, "direction" => "above")), k -> true)
    @test isapprox(P._h4_summary(ps, st2).ba, rxs.ba - 0.3 * rxs.big_ba; rtol=1e-9)
    # the same share by a table of which trees (CONV C39): every cell of 5 in and more loses one factor times its weight (its part in the stand x its size class), a cell at most all of it
    st3 = P._h4_stand(ps, P._gen_table(SCEN, coh))[1]; c0 = P._h4_cells(set, st3); TKt = [1.0 0.5 0.25 0.1 0.1; 0.2 0.2 0.2 0.2 0.2; 0.01 0.01 0.01 0.01 0.01]
    P._h4_remove!(ps, st3, Dict{String,Any}("selection" => Dict{String,Any}("dbh_lo" => 5.0), "removal" => Dict{String,Any}("type" => "residual_ba", "value" => rxs.ba - 0.3 * rxs.big_ba, "direction" => "table",
                                                                                                                         "table" => Dict{String,Any}("edges" => P.RX_SIZES, "take" => TKt))), k -> true)
    c1 = P._h4_cells(set, st3); gone(k) = 1 - (haskey(c1, k) ? c1[k][1] : 0.0) / c0[k][1]; big = [k for k in keys(c0) if c0[k][2] / 2.54 >= 5.0]
    bak = Dict{String,Float64}(); for k in big; bak[String(set.keys[k[1]])] = get(bak, String(set.keys[k[1]]), 0.0) + c0[k][1] * c0[k][2]^2; end
    lead = first(sort([x for x in bak if !startswith(x.first, "_")]; by=x -> (-x.second, x.first))).first            # (a group of lumped species never leads)
    wt(k) = TKt[String(set.keys[k[1]]) == lead ? 1 : P._h4_soft(ps, String(set.keys[k[1]])) ? 2 : 3, max(1, searchsortedlast(P.RX_SIZES, c0[k][2] / 2.54))]; L = maximum(gone(k) / wt(k) for k in big)
    @test isapprox(P._h4_summary(ps, st3).ba, rxs.ba - 0.3 * rxs.big_ba; rtol=1e-9) && all(gone(k) == 0 for k in keys(c0) if c0[k][2] / 2.54 < 5.0)
    @test L > 0 && all(isapprox(gone(k), min(1.0, L * wt(k)); atol=1e-8) for k in big) && length(unique(round(wt(k); digits=6) for k in big)) > 1
    println("hbad4p, a removal table: leading $lead; the factor $(round(L; digits=4)); cells of 5 in and more $(length(big)), with $(length(unique(round(gone(k); digits=6) for k in big))) different shares taken")
    plant = Dict{String,Any}("softwood before" => Dict{String,Any}("share_planted" => 1.0, "species" => Dict{String,Any}("131" => 1.0)), "hardwood before" => nothing)
    cc, lc, _ = runx(act(cls(rule("all", Dict{String,Any}("clearcut" => 100.0)); planting=plant)); cycles=2)
    pita = Int16(ps.spcd["PITA"]); of(r, y) = sum((v[1] for (k, v) in r.dist[2025 + y] if k[1] == pita); init=0.0)
    @test lc["events"][1]["kind"] == "clearcut" && lc["events"][1]["planted"] == "PITA" && isapprox(cc.metrics[1].rem_tcuft, cc.metrics[1].tcuft; rtol=1e-9)   # a softwood stand clearcut and planted with loblolly
    @test of(cc, 5) >= 200 && cc.metrics[2].ba < 0.2 * none.metrics[2].ba     # its trees are in the stand table 4 years later
    again, la, _ = runx(act(cls(rule("all", Dict{String,Any}("thinning" => 100.0); share=0.3, from="above"))))
    @test la["events"] == lt["events"] && again.metrics[2].ba == thin.metrics[2].ba
    never, ln, _ = runx(act(cls(rule("none", Dict{String,Any}()))))
    @test isempty(ln["events"]) && never.metrics[2].ba == none.metrics[2].ba
    rep, lr, _ = runx(merge(act(cls(rule("some", Dict{String,Any}("thinning" => 10.0); share=0.3))), Dict{String,Any}("replicates" => 4)); cycles=2)
    none2, _, _ = runx(Dict{String,Any}("kind" => "harvest", "cycle" => 99, "removal" => Dict("type" => "clearcut")); cycles=2)
    @test lr["replicates"] == 4 && none2.metrics[3].ba * 0.5 < rep.metrics[3].ba <= none2.metrics[3].ba                    # several draws: the runs' mean
    bact = Dict{String,Any}("kind" => "bau_harvest", "owner" => "private", "multiplier" => 40.0, "diagnostics" => true)
    b1, lb, wb = runx(bact; cycles=3); b2, lb2, _ = runx(bact; cycles=3)
    @test lb["generator"] == "survival model" && length(lb["cycles"]) == 3 && lb["events"] == lb2["events"] && b1.metrics[end].ba == b2.metrics[end].ba
    @test any(w -> occursin("business-as-usual harvest is experimental", w), wb) && all(isfinite(getfield(m, f)) for m in b1.metrics for f in fieldnames(P.SCMetrics))
    @test !isempty(lb["events"]) && sum(m.rem_tcuft for m in b1.metrics) > 0 && b1.metrics[end].ba < runx(Dict{String,Any}("kind" => "harvest", "cycle" => 99, "removal" => Dict("type" => "clearcut")); cycles=3)[1].metrics[end].ba
    aged(a, v) = (l = Dict{String,Any}(); P.run_scenario(ps, [merge(plots[1], (stand_age=v,))], Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[a]); seed=3, bau_out=l); first(values(l["start"]))["inputs"]["stand_age"])
    own = first(values(lt["start"]))["inputs"]["stand_age"]
    @test aged(act(cls(rule("none", Dict{String,Any}()))), 61.5) == 61.5 && aged(bact, 61.5) == 61.5 && isapprox(own, rxs.mean_age; rtol=1e-9) && aged(act(cls(rule("none", Dict{String,Any}()))), nothing) == own   # a stand's given age goes before the mean age of its trees
    # a stand's origin: the plot's own word or a draw from its chance, for the kernel and for the generators alike (review 2026-12-15)
    grown(pl; seed=3, cycles=4, a=Dict{String,Any}("kind" => "harvest", "cycle" => 99, "removal" => Dict("type" => "clearcut"))) =
      (l = Dict{String,Any}(); r = P.run_scenario(ps, [pl], Dict{String,Any}("cycles" => cycles, "period" => 5, "actions" => Any[a]); seed=seed, bau_out=l); (r[1]["gen:1"], l))
    nat, _ = grown(merge(plots[1], (planted=false,))); pla, _ = grown(merge(plots[1], (planted=true,))); c1, _ = grown(merge(plots[1], (planted_chance=1.0,))); c0, _ = grown(merge(plots[1], (planted_chance=0.0,)))
    @test pla.metrics[end].ba != nat.metrics[end].ba                                              # the kernel grows a planted stand as one
    @test c1.metrics[end].ba == pla.metrics[end].ba && c0.metrics[end].ba == nat.metrics[end].ba && none.metrics[2].ba == nat.metrics[2].ba      # a chance of 1 and of 0; no word at all: not planted
    halves = [grown(merge(plots[1], (planted_chance=0.5,)); seed=sd)[1].metrics[end].ba for sd in 1:12]
    @test Set(halves) == Set([pla.metrics[end].ba, nat.metrics[end].ba])                          # a chance of a half over twelve seeds: both origins come up, and nothing else
    quiet = act(cls(rule("none", Dict{String,Any}()))); gens = [grown(merge(plots[1], (planted_chance=0.5,)); seed=sd, a=quiet) for sd in 1:12]
    @test all(first(values(l["start"]))["inputs"]["planted"] == (r.metrics[end].ba == pla.metrics[end].ba) for (r, l) in gens)      # the generator's record and the kernel hold the same draw
    rp, lrp = grown(merge(plots[1], (planted_chance=0.5,)); seed=1, a=merge(quiet, Dict{String,Any}("replicates" => 12)))
    @test lrp["replicates"] == 12 && isapprox(rp.metrics[end].ba, sum(halves) / 12; rtol=1e-9) && min(pla.metrics[end].ba, nat.metrics[end].ba) < rp.metrics[end].ba < max(pla.metrics[end].ba, nat.metrics[end].ba)   # replicates: each its own seed and draw
    ccp = act(cls(rule("all", Dict{String,Any}("clearcut" => 100.0)); planting=Dict{String,Any}("softwood before" => nothing, "hardwood before" => nothing)))        # a planted stand clearcut and not planted again
    after_p, _ = grown(merge(plots[1], (planted=true,)); a=ccp, cycles=6); after_n, _ = grown(merge(plots[1], (planted=false,)); a=ccp, cycles=6)
    @test after_p.metrics[2].ba < 0.2 * pla.metrics[2].ba && after_p.metrics[end].ba == after_n.metrics[end].ba        # ... grows on as a stand that is not planted
    # the page's own clearcut (it always sends the ranges of size and age, here all of them) ends a planted stand too; one that leaves the trees under 12 inches does not
    page(lo) = Dict{String,Any}("kind" => "harvest", "cycle" => 1, "selection" => Dict{String,Any}("species" => "all", "age_lo" => 0, "age_hi" => 999, "dbh_lo" => lo, "dbh_hi" => 999), "removal" => Dict{String,Any}("type" => "clearcut"))
    pg_p, _ = grown(merge(plots[1], (planted=true,)); a=page(0), cycles=6); pg_n, _ = grown(merge(plots[1], (planted=false,)); a=page(0), cycles=6)
    part_p, _ = grown(merge(plots[1], (planted=true,)); a=page(12), cycles=6); part_n, _ = grown(merge(plots[1], (planted=false,)); a=page(12), cycles=6)
    @test pg_p.metrics[3].ba < 0.2 * pla.metrics[3].ba && pg_p.metrics[end].ba == pg_n.metrics[end].ba && part_p.metrics[end].ba != part_n.metrics[end].ba && part_p.metrics[3].ba > 0
    println("hbad4p harvest generators: prescriptions' state ", (ba=round(rxs.ba; digits=1), qmd=round(rxs.qmd; digits=2), height=round(rxs.height; digits=1), softwood=round(rxs.softwood_share; digits=3)),
            " | survival model at 40 times its rates: ", [(e["cycle"], e["kind"]) for e in lb["events"]])
  end
  @testset "the site term (H32): a stand's site class moves its growth" begin
    @test set.G.βS == 0.0 && set.G.βSm == 0.0                                                                          # the roster of record was written before the term: it runs without it
    with = P.load_paramset(replace(read(ROSTER, String), r"^(  \"κ\":.*)$"m => s"\1\n  \"βS\": 0.26\n  \"βSm\": 0.0"), SCEN); @test with.params.h4.G.βS == 0.26
    grown(q, class) = P.run_scenario(q, [merge(plots[1], (site_class=class,))], Dict("cycles" => 2, "period" => 5, "actions" => Any[]); seed=1)[1]["gen:1"].metrics[end].ba
    @test grown(with, 3) > grown(with, 5) > grown(with, 6)                                                              # a better site grows more
    @test grown(with, 5) == grown(ps, 5) == grown(ps, 3) == grown(ps, 6)                                                # class 5 is the reference (factor 1); without the term the class is not read
    @test isapprox(P.h4_site_q(4), log(102 / 67)) && P.h4_site_q(5) == 0.0 && P.h4_site_q(0) == 0.0 && P.h4_site_q(1) > P.h4_site_q(2) > 0 > P.h4_site_q(6) > P.h4_site_q(7)
    println("hbad4p site term at 0.26: basal area at 10 years, site class 3 / 5 / 6: ", round(grown(with, 3); digits=1), " / ", round(grown(with, 5); digits=1), " / ", round(grown(with, 6); digits=1), " ft2/ac")
  end
  @testset "a density ceiling (H34): stands stop at it, and nothing changes without it" begin
    @test set.ceiling == Inf                                                                                           # the roster of record has none
    capped = P.load_paramset(read(ROSTER, String) * "\ndensity_ceiling:\n  sdi: 700.0\n", SCEN); @test capped.params.h4.ceiling == 700.0
    long = Dict("cycles" => 6, "period" => 5, "actions" => Any[])
    sdi(m) = m.tpa * 2.4710538 * (m.qmd * 2.54 / 25.4)^1.605                                                           # the stand's index from its mean tree (at or above the kernel's sum over cells)
    a = P.run_scenario(ps, plots[1:1], long; seed=1)[1]["gen:1"].metrics; b = P.run_scenario(capped, plots[1:1], long; seed=1)[1]["gen:1"].metrics
    @test a[end].ba > b[end].ba                                                                                        # the ceiling holds the stand down
    @test all(m -> m.ba <= a[end].ba, b)
    lowstart = findfirst(m -> m.ba < 0.5 * b[end].ba, a); lowstart === nothing || @test a[lowstart].ba == b[lowstart].ba       # far below the ceiling the two runs are one
    println("hbad4p density ceiling at SDI 700: basal area at 30 years ", round(b[end].ba; digits=1), " ft2/ac against ", round(a[end].ba; digits=1), " without; the capped stand's index from its mean tree ", round(sdi(b[end]); digits=0))
    @test_throws ErrorException P.load_paramset(read(ROSTER, String) * "\ndensity_ceiling:\n  sdi: 0\n", SCEN)
  end
  @testset "threats: a mortality that is no cutting, and forest land lost" begin
    many = [(cn="gen:$i", acres=10.0, l4="8.5.3.75e", cohorts=coh, lon=-82.31 + 0.001i, lat=30.34) for i in 1:40]
    run(actions; seed=3) = P.run_scenario(ps, many, Dict("cycles" => 4, "period" => 5, "actions" => actions); seed=seed)
    base, _ = run(Any[]); b1 = base["gen:1"]
    pest, wp = run(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"))]); p1 = pest["gen:1"]
    pita = Int16(ps.spcd["PITA"]); of(r, y, sp) = sum((v[2] for (k, v) in r.dist[y] if k[1] == sp); init=0.0); y = [m.year for m in b1.metrics]
    @test p1.metrics[2].ba == b1.metrics[2].ba && all(m.rem_tcuft == 0 for m in p1.metrics)                         # the row of the event's year is the state before it; nothing is counted as removed for use
    @test of(p1, y[3], pita) < 0.75 * of(b1, y[3], pita) && of(p1, y[3], pita) > 0.2 * of(b1, y[3], pita)                # the host lost its trees
    quni = Int16(ps.spcd["QUNI"]); @test of(p1, y[3], quni) >= of(b1, y[3], quni)                                         # the other species lost none (and have more room)
    all_, _ = run(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 0)]); @test [m.ba for m in all_["gen:1"].metrics] == [m.ba for m in b1.metrics]      # a mortality of 0 changes nothing
    @test_throws ErrorException run(Any[Dict("kind" => "disturb", "cycle" => 1)])                                         # no share given
    dense, _ = run(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => 5000.0))])
    open_, _ = run(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => 20.0))])
    @test [m.ba for m in dense["gen:1"].metrics] == [m.ba for m in b1.metrics] && [m.ba for m in open_["gen:1"].metrics] == [m.ba for m in p1.metrics]      # only stands with that much of the host are hit
    # stands of two kinds: the odd ones hold a fifth of the trees (host basal area a fifth): a floor between the two reaches the full ones only
    sparse = [merge(Dict{String,Any}(r), Dict{String,Any}("tph" => r["tph"] / 5)) for r in coh]
    mixed = [(cn="gen:$i", acres=10.0, l4="8.5.3.75e", cohorts=(isodd(i) ? sparse : coh), lon=-82.31 + 0.001i, lat=30.34) for i in 1:40]
    runm(actions; seed=3) = P.run_scenario(ps, mixed, Dict("cycles" => 4, "period" => 5, "actions" => actions); seed=seed)[1]
    bm = runm(Any[]); hostba(r, sp) = of(r, y[2], sp); full_ba, thin_ba = hostba(bm["gen:2"], pita), hostba(bm["gen:1"], pita); @test thin_ba < 0.5 * full_ba
    line = (full_ba + thin_ba) / 2; hitm(r, cn) = of(r[cn], y[3], pita) < 0.9 * of(bm[cn], y[3], pita)
    pm = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => line))])
    @test all(hitm(pm, "gen:$i") == iseven(i) for i in 1:40)                                                              # the floor reads each stand's own host
    big = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA", "dbh_lo" => 40.0), "stands" => Dict("min_host_ba" => 1.0))])
    @test !any(hitm(big, "gen:$i") for i in 1:40)                                                                         # the host is the selected SIZES too: no loblolly of 40 in and more, no stand reached
    oak = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => 5000.0, "host_species" => "QUNI"))])
    @test !any(hitm(oak, "gen:$i") for i in 1:40)                                                                         # the host named apart from the trees taken
    half = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => line, "rank" => "random", "area_pct" => 50.0, "area_pct_of" => "eligible"))])
    @test count(hitm(half, "gen:$i") for i in 1:40) == 10 && !any(hitm(half, "gen:$i") for i in 1:2:40)                  # half of the 20 stands that pass, none of the others
    wide = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => line, "rank" => "random", "area_pct" => 25.0))])
    @test count(hitm(wide, "gen:$i") for i in 1:40) == 10                                                                 # of ALL the area (the default): a quarter of 40 stands, taken among those that pass
    hits(seed, cyc) = (r = runm(Any[Dict("kind" => "disturb", "cycle" => cyc, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("rank" => "random", "area_pct" => 50.0))]; seed=seed);
                       b = runm(Any[]; seed=seed); sort([i for i in 1:40 if of(r["gen:$i"], y[cyc+2], pita) < 0.9 * of(b["gen:$i"], y[cyc+2], pita)]))
    @test hits(1, 2) != hits(2, 1) && hits(1, 1) != hits(1, 2) && hits(1, 1) == hits(1, 1)                                # a replicate's cycle does not repeat another replicate's (the seed and the cycle are hashed apart)
    rep4 = runm(Any[Dict("kind" => "harvest", "cycle" => 0, "repeat_every" => 1, "until_cycle" => 3, "removal" => Dict("type" => "percent_biomass", "value" => 10.0))])
    @test rep4["gen:2"].metrics[end].rem_tcuft == 0 && rep4["gen:2"].metrics[end-1].rem_tcuft > 0                         # a repeated action stops at until_cycle: nothing is cut at the last row
    hsz = runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => 1.0, "host_dbh_lo" => 40.0))])
    @test !any(hitm(hsz, "gen:$i") for i in 1:40)                                                                         # the host's sizes named apart from the trees taken (host_dbh_lo)
    cut = Dict("kind" => "harvest", "cycle" => 1, "removal" => Dict("type" => "percent_biomass", "value" => 70.0), "stands" => Dict("min_host_ba" => line))
    pest = Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "selection" => Dict("species" => "PITA"), "stands" => Dict("min_host_ba" => line))
    first_cut, both, pest_first = runm(Any[cut]), runm(Any[cut, pest]), runm(Any[pest, cut])
    @test all(isapprox(of(both["gen:$i"], y[3], pita), of(first_cut["gen:$i"], y[3], pita); rtol=1e-9) for i in 1:40)     # a stand thinned below the floor in a cycle is out of the pest's reach in that cycle (the plan's order: the cut first)
    @test all(of(pest_first["gen:$i"], y[3], pita) < 0.9 * of(first_cut["gen:$i"], y[3], pita) for i in 2:2:40)           # the other way round the pest comes first and hits
    @test_throws Exception runm(Any[Dict("kind" => "disturb", "cycle" => 1, "mortality_pct" => 60, "stands" => Dict("rank" => "randon", "area_pct" => 50.0))])      # an unknown rank is an error, not a random order
    @test_throws Exception runm(Any[Dict("kind" => "harvest", "cycle" => 3, "until_cycle" => 2, "removal" => Dict("type" => "percent_biomass", "value" => 10.0))])   # until_cycle on an action that does not repeat
    luc, wl = run(Any[Dict("kind" => "land_use_change", "rate_pct_per_year" => 2.0)])
    lost = [cn for (cn, r) in luc if occursin("left forest", r.message)]; kept = [cn for (cn, r) in luc if !occursin("left forest", r.message)]
    @test 4 <= length(lost) <= 24 && any(occursin("land-use change: $(length(lost)) of 40 stands", x) for x in wl)        # 2 % a year over 20 years: a third expected of 40 stands
    @test all(luc[cn].metrics[end].ba == 0 && luc[cn].metrics[end].tpa == 0 && luc[cn].metrics[1].ba == b1.metrics[1].ba for cn in lost)      # land that left forest has no trees from then on, and no recruits
    @test all([m.ba for m in luc[cn].metrics] == [m.ba for m in base[cn].metrics] for cn in kept)                         # the others are as without it
    @test all(all(m.rem_tcuft == 0 for m in luc[cn].metrics) for cn in lost)                                          # its trees are not counted as a harvest
    again, _ = run(Any[Dict("kind" => "land_use_change", "rate_pct_per_year" => 2.0)]); other, _ = run(Any[Dict("kind" => "land_use_change", "rate_pct_per_year" => 2.0)]; seed=4)
    @test sort([cn for (cn, r) in again if occursin("left forest", r.message)]) == sort(lost) && sort([cn for (cn, r) in other if occursin("left forest", r.message)]) != sort(lost)      # the same seed, the same land; another seed, other land
    none_, _ = run(Any[Dict("kind" => "land_use_change", "rate_pct_per_year" => 0.0)]); @test !any(occursin("left forest", r.message) for (_, r) in none_)
    both, _ = run(Any[Dict("kind" => "land_use_change", "rate_pct_per_year" => 2.0), Dict("kind" => "plant", "cycle" => 3, "species" => "PITA", "lag" => 0),
                      Dict("kind" => "harvest", "cycle" => 3, "removal" => Dict("type" => "clearcut"))])
    gone3 = [cn for (cn, r) in both if occursin("left forest", r.message) && r.metrics[4].ba == 0]
    @test !isempty(gone3) && all(both[cn].metrics[end].tpa == 0 && both[cn].metrics[4].rem_tcuft == 0 for cn in gone3)                      # land that left forest holds no trees and gives no wood afterwards (this cannot tell the guards on planting and cutting from the emptying after each growth step)
    println("hbad4p threats: a pest that kills 60 % of the loblolly at year 5: loblolly BA at year 10 ", round(of(p1, y[3], pita); digits=1), " against ", round(of(b1, y[3], pita); digits=1),
            " ft2/ac; forest land lost at 2 % a year: ", length(lost), " of 40 stands in 20 years")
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
