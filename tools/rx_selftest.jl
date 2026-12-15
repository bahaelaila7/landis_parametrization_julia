# Checks of the harvest prescriptions' rules (src/scenario_rx_rules.jl) alone, without a model run (CONV C34, check R5):
#   julia --project=. tools/rx_selftest.jl [rules file]        -> exit code 1 when a check fails; ends with RX_SELFTEST_DONE
# The rules file: data/harvest_rx_gafl.json (PAN_RX_RULES).
module RxTest
using JSON3, Random
include(joinpath(@__DIR__, "..", "src", "scenario_rx_rules.jl"))
end
using Random
const R = RxTest
path = isempty(ARGS) ? get(ENV, "PAN_RX_RULES", normpath(joinpath(@__DIR__, "..", "data", "harvest_rx_gafl.json"))) : ARGS[1]
fails = String[]
check(name, ok, note="") = (println(ok ? "ok   " : "FAIL ", name, note == "" ? "" : " | $note"); ok || push!(fails, name); ok)

raw = R._rx_plain(R.JSON3.read(read(path, String))); m = R.rx_parse(raw)
check("the file reads: every owner class, no rule edited", all(o -> haskey(m.classes, o) && !isempty(m.classes[o]), R.RX_OWNERS) && isempty(m.about["edited"]), string(m.about["rules"]))
check("the last rule of every class has no conditions", all(rs -> (r = rs[end]; isempty(r.ranges) && r.planted === nothing && r.type_in === nothing && r.type_not === nothing && r.state_in === nothing && r.state_not === nothing), values(m.classes)))

stand(; age=30.0, ba=100.0, qmd=8.0, height=60.0, soft=0.8, dstrb=99.0, cut=99.0, planted=true, ft="Loblolly / shortleaf pine group", state="Georgia") =
  (stand_age=age, ba=ba, qmd=qmd, height=height, softwood_share=soft, dstrb_years=dstrb, cut_years=cut, planted=planted, forest_type=ft, state=state)

# a made list: bounds, the first match, the order after an edit
mk(name, cond, rates; share=0.5, from="below") = Dict{String,Any}("name" => name, "if" => cond, "cut_a_year_pct" => rates,
  "removal" => Dict{String,Any}(k => Dict{String,Any}("share_of_basal_area" => (k == "clearcut" ? 1.0 : share), "from" => (k == "clearcut" ? "across" : from)) for k in R.RX_KINDS))
A = mk("A", Dict{String,Any}("stand_age" => Dict{String,Any}("over" => 20, "up_to" => 40), "planted" => true), Dict{String,Any}("clearcut" => 4.0, "thinning" => 2.0))
B = mk("B", Dict{String,Any}("forest_type" => Dict{String,Any}("not_in" => ["Oak / hickory group"]), "state" => Dict{String,Any}("in" => ["Georgia"])), Dict{String,Any}("thinning" => 1.0))
C = mk("C", Dict{String,Any}(), Dict{String,Any}("other cut" => 0.5))
made(rules) = merge(raw, Dict{String,Any}("owner_classes" => Dict{String,Any}("family" => Dict{String,Any}("rules" => rules,
  "planting" => Dict{String,Any}("softwood before" => Dict{String,Any}("share_planted" => 0.6, "species" => Dict{String,Any}("131" => 0.75, "111" => 0.25, "0" => 0.1)), "hardwood before" => nothing)))))
ma = R.rx_parse(made(Any[A, B, C])); fam = ma.classes["family"]
check("ranges: over is strict, up to holds the bound", R.rx_match(fam, stand(age=20.0)) == 2 && R.rx_match(fam, stand(age=20.1)) == 1 && R.rx_match(fam, stand(age=40.0)) == 1 && R.rx_match(fam, stand(age=40.1)) == 2)
check("planted, forest type, State", R.rx_match(fam, stand(planted=false)) == 2 && R.rx_match(fam, stand(planted=false, ft="Oak / hickory group")) == 3 && R.rx_match(fam, stand(planted=false, state="Florida")) == 3 &&
      R.rx_match(fam, stand(planted=false, ft="unknown")) == 2)
check("a value that is not a number meets no range", R.rx_match(fam, stand(age=NaN)) == 2)
check("the first rule a stand meets; the order rules", R.rx_match(R.rx_parse(made(Any[B, A, C])).classes["family"], stand()) == 1 && R.rx_match(R.rx_parse(made(Any[C, A, B])).classes["family"], stand()) == 1 &&
      R.rx_match(R.rx_parse(made(Any[A])).classes["family"], stand(age=10.0)) == 0)
check("made rules carry no fitted copy: all edited", all(r -> r.edited, fam) && ma.about["edited"]["family"] == ["A", "B", "C"])

# a cycle: the age is read again every 5 years
H, at0 = R.rx_period(fam, stand(age=18.0), 10, 1.0, 99.0)
check("a 10-year cycle from age 18: 5 years of rule B, then 5 of rule A", at0 == 2 && isapprox(H[1], 0.04 * 5) && isapprox(H[2], 0.01 * 5 + 0.02 * 5) && H[3] == 0 && H[4] == 0, string(H))
H7, _ = R.rx_period(fam, stand(age=30.0), 7, 2.0, 99.0)
check("7 years, rates doubled: 5 + 2 years of rule A", isapprox(H7[1], 2 * 0.04 * 7) && isapprox(H7[2], 2 * 0.02 * 7))
D = mk("D", Dict{String,Any}("cut_years" => Dict{String,Any}("up_to" => 5)), Dict{String,Any}("partial" => 10.0)); fd = R.rx_parse(made(Any[D, C])).classes["family"]
Hd, _ = R.rx_period(fd, stand(cut=3.0), 10, 1.0, 99.0); Hn, fn = R.rx_period(fd, stand(cut=99.0), 10, 1.0, 99.0)
check("years since a cutting grow along the cycle; none on record stays none", isapprox(Hd[3], 0.10 * 5) && isapprox(Hd[4], 0.005 * 5) && Hn[3] == 0 && fn == 2)

# the draws: over many, the share of stands cut and the kinds are the rule's (R5)
rng = MersenneTwister(7); N = 200_000; Hh, _ = R.rx_period(fam, stand(age=30.0), 5, 1.0, 99.0); cnt = zeros(Int, 5)
for _ in 1:N; cnt[R.rx_draw(Hh, rand(rng), rand(rng)) + 1] += 1; end
p = -expm1(-sum(Hh)); se = sqrt(p * (1 - p) / N); got = 1 - cnt[1] / N
check("R5: the share of stands cut in a cycle is 1 - exp(-rate x years), within 4 standard errors", abs(got - p) < 4 * se, "expected $(round(p; digits=5)), drawn $(round(got; digits=5))")
check("R5: the kinds in the rule's proportions", abs(cnt[2] / (N - cnt[1]) - Hh[1] / sum(Hh)) < 0.01 && cnt[4] == 0 && cnt[5] == 0, string(cnt))
check("no rate: never cut", R.rx_draw((0.0, 0.0, 0.0, 0.0), 0.0, 0.5) == 0)

# an edit shows and is what is used
ed = deepcopy(raw); r1 = ed["owner_classes"]["family"]["rules"][1]; old = Float64(r1["cut_a_year_pct"]["clearcut"]); r1["cut_a_year_pct"]["clearcut"] = old + 5.0
me = R.rx_parse(raw; classes=Dict{String,Any}("family" => ed["owner_classes"]["family"]))
check("R5: an edited number is the one used, and the rule is marked edited", isapprox(me.classes["family"][1].rate[1], old + 5.0) && me.about["edited"] == Dict("family" => [String(r1["name"])]) && me.about["classes_given_by_the_run"] == ["family"] &&
      !me.classes["corporate"][1].edited)
ed2 = deepcopy(raw); c1 = ed2["owner_classes"]["corporate"]["rules"][1]; k1 = first(k for (k, v) in c1["if"] if v isa AbstractDict && haskey(v, "over")); c1["if"][k1]["over"] = Float64(c1["if"][k1]["over"]) + 1
check("an edited bound marks the rule", R.rx_parse(ed2).about["edited"] == Dict("corporate" => [String(c1["name"])]))
bad(f) = try f(); false catch e; e isa ErrorException end
check("refused: a rate without a share to remove, an unknown column, an empty range, an unknown class, another format",
  bad(() -> R.rx_parse(made(Any[Dict{String,Any}("name" => "X", "if" => Dict{String,Any}(), "cut_a_year_pct" => Dict{String,Any}("thinning" => 1.0), "removal" => Dict{String,Any}())]))) &&
  bad(() -> R.rx_parse(made(Any[mk("X", Dict{String,Any}("slope" => Dict{String,Any}("over" => 1)), Dict{String,Any}())]))) &&
  bad(() -> R.rx_parse(made(Any[mk("X", Dict{String,Any}("ba" => Dict{String,Any}("over" => 50, "up_to" => 50)), Dict{String,Any}())]))) &&
  bad(() -> R.rx_parse(raw; classes=Dict{String,Any}("industry" => Dict{String,Any}("rules" => Any[])))) && bad(() -> R.rx_parse(merge(raw, Dict{String,Any}("format" => "conv-harvest-rx/1")))))

# planting after a clearcut
known = Set([131, 111]); rngp = MersenneTwister(3); pc = Dict{Int,Int}()
for _ in 1:100_000; s = R.rx_planting(ma, "family", true, rand(rngp), rand(rngp), known); pc[s] = get(pc, s, 0) + 1; end
check("planting: the share planted and the species' shares (a species code 0 is none on record: left out)", abs(get(pc, 0, 0) / 1e5 - 0.4) < 0.01 && abs(pc[131] / (pc[131] + pc[111]) - 0.75) < 0.01 && !haskey(pc, -1), string(pc))
check("planting: hardwood before has no step: never planted; a class without a step: never", R.rx_planting(ma, "family", false, 0.0, 0.5, known) == 0 && R.rx_planting(ma, "national forest", true, 0.0, 0.5, known) == 0)
check("planting: planted, but no species the engine knows: said (-1)", R.rx_planting(ma, "family", true, 0.0, 0.5, Set([999])) == -1 && R.rx_planting(ma, "family", true, 0.0, 0.5, Set([111])) == 111)

# the file's own rules on a grid of stands: every stand takes a rule
n0 = 0
for o in R.RX_OWNERS, a in (0.0, 5.0, 15.0, 30.0, 80.0), b in (0.0, 40.0, 90.0, 160.0), pl in (true, false), sw in (0.0, 0.3, 0.9), h in (0.0, 40.0, 70.0)
  global n0 += R.rx_match(m.classes[o], stand(age=a, ba=b, planted=pl, soft=sw, height=h)) == 0
end
check("the file's rules leave no stand without a rule", n0 == 0)
println("RX_SELFTEST_DONE ", length(fails), " failed"); exit(isempty(fails) ? 0 : 1)
