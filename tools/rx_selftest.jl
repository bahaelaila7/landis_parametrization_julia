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
check("every class has its two lists, harvest then thinning; the last rule of every list has no conditions", all(ss -> [st.name for st in ss] == ["harvest", "thinning"] && all(st -> (r = st.rules[end]; isempty(r.ranges) && r.planted === nothing && r.type_in === nothing && r.type_not === nothing && r.state_in === nothing && r.state_not === nothing), ss), values(m.classes)))
check("a list cuts its own kinds alone: harvest the clearcut, thinning the rest", all(ss -> ss[1].kinds == (true, false, false, false) && ss[2].kinds == (false, true, true, true) && all(r -> r.rate[2] == r.rate[3] == r.rate[4] == 0, ss[1].rules) && all(r -> r.rate[1] == 0, ss[2].rules), values(m.classes)))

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
ma = R.rx_parse(made(Any[A, B, C])); fam = ma.classes["family"][1].rules             # (a class given as one list: every kind in it)
check("a class given as one list of rules is one list of every kind", length(ma.classes["family"]) == 1 && ma.classes["family"][1].name == "all" && ma.classes["family"][1].kinds == (true, true, true, true))
check("ranges: over is strict, up to holds the bound", R.rx_match(fam, stand(age=20.0)) == 2 && R.rx_match(fam, stand(age=20.1)) == 1 && R.rx_match(fam, stand(age=40.0)) == 1 && R.rx_match(fam, stand(age=40.1)) == 2)
check("planted, forest type, State", R.rx_match(fam, stand(planted=false)) == 2 && R.rx_match(fam, stand(planted=false, ft="Oak / hickory group")) == 3 && R.rx_match(fam, stand(planted=false, state="Florida")) == 3 &&
      R.rx_match(fam, stand(planted=false, ft="unknown")) == 2)
check("a value that is not a number meets no range", R.rx_match(fam, stand(age=NaN)) == 2)
check("the first rule a stand meets; the order rules", R.rx_match(R.rx_parse(made(Any[B, A, C])).classes["family"][1].rules, stand()) == 1 && R.rx_match(R.rx_parse(made(Any[C, A, B])).classes["family"][1].rules, stand()) == 1 &&
      R.rx_match(R.rx_parse(made(Any[A])).classes["family"][1].rules, stand(age=10.0)) == 0)
check("made rules carry no fitted copy: all edited", all(r -> r.edited, fam) && ma.about["edited"]["family"] == ["A", "B", "C"])

# a cycle: the age is read again every 5 years
H, at0 = R.rx_period(fam, stand(age=18.0), 10, 1.0, 99.0)
check("a 10-year cycle from age 18: 5 years of rule B, then 5 of rule A", at0 == 2 && isapprox(H[1], 0.04 * 5) && isapprox(H[2], 0.01 * 5 + 0.02 * 5) && H[3] == 0 && H[4] == 0, string(H))
H7, _ = R.rx_period(fam, stand(age=30.0), 7, 2.0, 99.0)
check("7 years, rates doubled: 5 + 2 years of rule A", isapprox(H7[1], 2 * 0.04 * 7) && isapprox(H7[2], 2 * 0.02 * 7))
D = mk("D", Dict{String,Any}("cut_years" => Dict{String,Any}("up_to" => 5)), Dict{String,Any}("partial" => 10.0)); fd = R.rx_parse(made(Any[D, C])).classes["family"][1].rules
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
ed = deepcopy(raw); r1 = ed["owner_classes"]["family"]["sets"]["harvest"]["rules"][1]; old = Float64(r1["cut_a_year_pct"]["clearcut"]); r1["cut_a_year_pct"]["clearcut"] = old + 5.0
me = R.rx_parse(raw; classes=Dict{String,Any}("family" => ed["owner_classes"]["family"]))
check("R5: an edited number is the one used, and the rule is marked edited", isapprox(me.classes["family"][1].rules[1].rate[1], old + 5.0) && me.about["edited"] == Dict("family" => [String(r1["name"])]) && me.about["classes_given_by_the_run"] == ["family"] &&
      !me.classes["corporate"][1].rules[1].edited && isempty(me.about["edited_factors"]))
ed2 = deepcopy(raw); c1 = first(r for sn in R.RX_SETS for r in ed2["owner_classes"]["corporate"]["sets"][sn]["rules"] if any(v -> v isa AbstractDict && haskey(v, "over"), values(r["if"])))
k1 = first(k for (k, v) in c1["if"] if v isa AbstractDict && haskey(v, "over")); c1["if"][k1]["over"] = Float64(c1["if"][k1]["over"]) + 1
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
  global n0 += sum(R.rx_match(st.rules, stand(age=a, ba=b, planted=pl, soft=sw, height=h)) == 0 for st in m.classes[o])
end
check("the file's lists leave no stand without a rule", n0 == 0)

# review round 1 (C34 amendment 2): the steps of a cycle, when a cutting falls, the rules' grid, what a run's class changes
st = R.rx_steps(fam, stand(age=18.0), 10, 1.0, 99.0)
check("steps: per 5 years the rule met there and its rates; the cycle's sums are theirs", length(st) == 2 && st[1][1] == 2 && st[2][1] == 1 && isapprox(st[1][2][2], 0.05) && isapprox(st[2][2][1], 0.20) &&
      all(isapprox(sum(h[j] for (_, h) in st), H[j]) for j in 1:4))
Hst = [h for (_, h) in st]; rng = MersenneTwister(11); N2 = 200_000; got2 = zeros(Int, 2, 4); none2 = 0
for _ in 1:N2
  s_, j_ = R.rx_draw_step(Hst, rand(rng), rand(rng)); j_ == 0 ? (global none2 += 1) : (got2[s_, j_] += 1)
end
tot2 = sum(sum, Hst); p2 = -expm1(-tot2)
check("draw over the steps: the share cut is 1 - exp(-the summed rates); step and kind in proportion to their rates; never a kind without a rate",
      abs(1 - none2 / N2 - p2) < 4 * sqrt(p2 * (1 - p2) / N2) && abs(got2[2, 1] / (N2 - none2) - 0.20 / tot2) < 0.01 && abs(got2[1, 2] / (N2 - none2) - 0.05 / tot2) < 0.01 && got2[1, 1] == 0 && sum(got2[:, 3:4]) == 0, string(got2))
check("draw over the steps: no rate, never cut; the last number still names a kind with a rate", R.rx_draw_step([(0.0, 0.0, 0.0, 0.0)], 0.0, 0.5) == (0, 0) && R.rx_draw_step(Hst, 0.0, 0.9999999999) == (2, 2))
g = m.about["grid"]; xs = R.rx_snap(stand(age=22.4, ba=53.49, qmd=8.26, soft=0.354), g)
check("the rules' grid: a stand's values rounded to it (age and basal area to 1, diameter to 0.1, softwood share to 0.01); none on record and words untouched",
      g["stand_age"] == 1.0 && xs.stand_age == 22.0 && xs.ba == 53.0 && isapprox(xs.qmd, 8.3) && isapprox(xs.softwood_share, 0.35) && xs.cut_years == 99.0 && xs.planted === true && xs.forest_type == stand().forest_type &&
      isnan(R.rx_snap(stand(age=NaN), g).stand_age))
sw = deepcopy(raw["owner_classes"]["family"]); swr = sw["sets"]["thinning"]["rules"]; sw["sets"]["thinning"]["rules"] = vcat(swr[2:2], swr[1:1], swr[3:end]); ms = R.rx_parse(raw; classes=Dict{String,Any}("family" => sw))
dl = deepcopy(raw["owner_classes"]["family"]); deleteat!(dl["sets"]["thinning"]["rules"], 2); md = R.rx_parse(raw; classes=Dict{String,Any}("family" => dl))
pp = deepcopy(raw["owner_classes"]["family"]); pp["planting"]["softwood before"]["share_planted"] = 0.1; mp = R.rx_parse(raw; classes=Dict{String,Any}("family" => pp))
check("a run's class: a new order, a rule taken out and a changed planting step are said (no rule's own number changed); the same class given back changes nothing",
      ms.about["changed"] == Dict("family" => ["the order or the number of the rules"]) && isempty(ms.about["edited"]) && md.about["changed"]["family"] == ["the order or the number of the rules"] &&
      mp.about["changed"] == Dict("family" => ["the planting step"]) && isempty(R.rx_parse(raw; classes=Dict{String,Any}("family" => deepcopy(raw["owner_classes"]["family"]))).about["changed"]) && isempty(m.about["changed"]))
refused(rules) = try; R.rx_parse(made(rules)); false; catch e; e isa ErrorException; end
E1 = mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("in" => Any[])), Dict{String,Any}("thinning" => 1.0))
E2 = mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("not_in" => Any["Oak hickory"])), Dict{String,Any}("thinning" => 1.0))
E3 = mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("in" => Any["unknown", "Oak / hickory group"])), Dict{String,Any}("thinning" => 1.0))
CC = mk("CC", Dict{String,Any}(), Dict{String,Any}("clearcut" => 2.0)); CC["removal"]["clearcut"] = nothing
TH = mk("TH", Dict{String,Any}(), Dict{String,Any}("thinning" => 0.0)); TH["removal"]["thinning"]["share_of_basal_area"] = 1.5
check("refused: a forest-type condition that names nothing, a name that is not a forest-type group of the file, two rules of one name, a share over 1 even at a rate of 0",
      refused(Any[E1, C]) && refused(Any[E2, C]) && !refused(Any[E3, C]) && refused(Any[A, A, C]) && refused(Any[TH]) && length(m.about["rules"]) == length(R.RX_OWNERS) + 1 == 7 && length(raw["forest_types"]) >= 5)
check("a clearcut needs no share: it clears the stand", !refused(Any[CC]))

# CONV C35: two lists a class, the areas' factors
HV = mk("HV", Dict{String,Any}("planted" => true), Dict{String,Any}("clearcut" => 4.0)); HR = mk("HR", Dict{String,Any}(), Dict{String,Any}("clearcut" => 1.0))
TV = mk("TV", Dict{String,Any}("ba" => Dict{String,Any}("over" => 80)), Dict{String,Any}("thinning" => 6.0, "partial" => 1.0)); TR = mk("TR", Dict{String,Any}(), Dict{String,Any}())
two(h, t; ha=Dict{String,Any}(), ta=Dict{String,Any}(), fit=nothing) = merge(raw, Dict{String,Any}("owner_classes" => Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}(
  "harvest" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => h, "areas" => ha, "fitted" => Dict{String,Any}("areas" => something(fit, ha))),
  "thinning" => Dict{String,Any}("kinds" => Any["thinning", "partial", "other cut"], "rules" => t, "areas" => ta, "fitted" => Dict{String,Any}("areas" => ta))), "planting" => Dict{String,Any}()))))
m2 = R.rx_parse(two(Any[HV, HR], Any[TV, TR])); f2 = m2.classes["family"]
s2 = R.rx_steps(f2, stand(ba=100.0), 5, 1.0, 99.0)
check("two lists: a stand takes the first rule it meets in each; its rates are the harvest rule's clearcut and the thinning rule's kinds", length(f2) == 2 && s2[1][1] == [1, 1] && isapprox(collect(s2[1][2]), [0.20, 0.30, 0.05, 0.0]) &&
      R.rx_steps(f2, stand(ba=50.0, planted=false), 5, 1.0, 99.0)[1][1] == [2, 2] && isapprox(collect(R.rx_steps(f2, stand(ba=50.0, planted=false), 5, 1.0, 99.0)[1][2]), [0.05, 0.0, 0.0, 0.0]))
# CONV C39: which trees a cutting takes (the same numbers as conv/python/test_harvest_rx.py)
check("fill: twice the weight gives twice the share, and the cutting takes its target", isapprox(R.rx_fill([10.0, 10.0, 10.0], [2.0, 1.0, 1.0], 8.0), [0.4, 0.2, 0.2]; atol=1e-9))
check("fill: a cell gives no more than it has; the rest comes from the others alike", isapprox(R.rx_fill([10.0, 10.0, 10.0], [4.0, 1.0, 1.0], 20.0), [1.0, 0.5, 0.5]; atol=1e-9))
check("fill: the whole or more takes everything, nothing takes nothing, a weight of 0 is taken last", R.rx_fill([3.0, 4.0], [1.0, 9.0], 7.0) == [1.0, 1.0] && R.rx_fill([3.0, 4.0], [1.0, 9.0], 0.0) == [0.0, 0.0] && isapprox(R.rx_fill([10.0, 10.0], [0.0, 1.0], 12.0), [0.2, 1.0]; atol=1e-5) && isapprox(R.rx_fill([10.0, 10.0], [0.0, 1.0], 5.0), [0.0, 0.5]; atol=1e-5))
check("fill: equal weights take every cell alike, whatever their size; no cohort, no share", isapprox(R.rx_fill([1.0, 50.0, 7.0], [0.3, 0.3, 0.3], 29.0), fill(0.5, 3); atol=1e-9) && isempty(R.rx_fill(Float64[], Float64[], 3.0)))
TK = [0.5 0.4 0.3 0.2 0.1; 0.25 0.25 0.25 0.25 0.25; 0.05 0.04 0.03 0.02 0.01]
wts = R.rx_table_weights(["PITA", "PITA", "PIEL", "QUNI", "PITA"], [true, true, true, false, true], [5.0, 6.99, 7.0, 16.0, 30.0], [10.0, 10.0, 5.0, 20.0, 10.0], R.RX_SIZES, TK)
check("a cohort's weight: the leading species is the one with most basal area (PITA 30 against QUNI 20), the rest by softwood or hardwood; the class is the last whose edge the diameter reaches", wts == [0.5, 0.5, 0.25, 0.01, 0.1], string(wts))
check("a group of species lumped together never leads: the named species with most basal area does, the group's cohorts are other softwoods or other hardwoods; with no named species none leads",
      R.rx_table_weights(["_H", "PITA", "_S"], [false, true, true], [9.0, 9.0, 9.0], [50.0, 20.0, 10.0], R.RX_SIZES, TK) == [0.03, 0.3, 0.25] && R.rx_table_weights(["_H", "_S"], [false, true], [9.0, 9.0], [50.0, 20.0], R.RX_SIZES, TK) == [0.03, 0.25])
check("a tie for the leading species goes to the first by name; a diameter under the first edge is of the first class", R.rx_table_weights(["QUNI", "PITA"], [false, true], [3.0, 9.0], [10.0, 10.0], R.RX_SIZES, TK) == [0.05, 0.3])
withtake(t) = (x = deepcopy(A); x["removal"]["thinning"]["take"] = t; x); T0 = Dict{String,Any}(p => Any[TK[a, b] for b in 1:5] for (a, p) in enumerate(R.RX_PARTS))
mt = R.rx_parse(made(Any[withtake(T0), B, C])); rt = mt.classes["family"][1].rules[1]
check("a rule's table reads as [part, size class]; a kind without one has none; the model has the classes' edges", rt.take[2] == TK && rt.take[3] === nothing && fam[1].take[2] === nothing && mt.sizes == R.RX_SIZES)
check("a table with a part missing, a row too short, a number outside 0 to 20, or 0 everywhere is refused; a number above 1 (such trees go more than the stand at large) reads", bad(() -> R.rx_parse(made(Any[withtake(Dict{String,Any}(p => T0[p] for p in R.RX_PARTS[1:2])), C]))) && bad(() -> R.rx_parse(made(Any[withtake(merge(T0, Dict{String,Any}("other softwoods" => Any[0.2, 0.2]))), C]))) &&
      bad(() -> R.rx_parse(made(Any[withtake(merge(T0, Dict{String,Any}("other softwoods" => Any[0.2, 0.2, 21.0, 0.2, 0.2]))), C]))) && R.rx_parse(made(Any[withtake(merge(T0, Dict{String,Any}("other softwoods" => Any[0.2, 0.2, 1.9, 0.2, 0.2]))), C])).classes["family"][1].rules[1].take[2][2, 3] == 1.9 && bad(() -> R.rx_parse(made(Any[withtake(Dict{String,Any}(p => Any[0, 0, 0, 0, 0] for p in R.RX_PARTS)), C]))))
fitted_copy(x) = (y = deepcopy(x); y["fitted"] = Dict{String,Any}("if" => deepcopy(y["if"]), "cut_a_year_pct" => deepcopy(y["cut_a_year_pct"]), "removal" => deepcopy(y["removal"])); y)
e0 = fitted_copy(withtake(T0)); e1 = deepcopy(e0); e1["removal"]["thinning"]["take"]["other hardwoods"][1] = 0.5; e2 = deepcopy(e0); delete!(e2["removal"]["thinning"], "take")
check("a table that differs from the rule's fitted copy, or was taken away, marks the rule edited; the same table does not", !R.rx_parse(made(Any[e0, C])).classes["family"][1].rules[1].edited && R.rx_parse(made(Any[e1, C])).classes["family"][1].rules[1].edited && R.rx_parse(made(Any[e2, C])).classes["family"][1].rules[1].edited)
check("a file of the format before the tables still reads; another format does not", R.rx_parse(merge(made(Any[A, C]), Dict{String,Any}("format" => "conv-harvest-rx/3"))).about["format"] == "conv-harvest-rx/3" && bad(() -> R.rx_parse(merge(raw, Dict{String,Any}("format" => "conv-harvest-rx/2")))))
check("the rule of a kind is that of the list that cuts it", R.rx_kind_rule(f2, [1, 2], 1).name == "HV" && R.rx_kind_rule(f2, [1, 2], 2).name == "TR" && R.rx_kind_rule(f2, [0, 1], 1) === nothing && R.rx_kind_rule(f2, [2, 1], 3).name == "TV")
ha = Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 1.5, "8.5.3.75b" => 0.5), "site_class" => Dict{String,Any}("3" => 1.2)); ta = Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 0.7))
m3 = R.rx_parse(two(Any[HV, HR], Any[TV, TR]; ha=ha, ta=ta)); f3 = m3.classes["family"]
fa = R.rx_factors(f3, Dict("l4" => "8.5.3.75f", "site_class" => "3")); s3 = R.rx_steps(f3, stand(ba=100.0), 5, 1.0, 99.0, fa)
check("the areas' factors: a list's chances times its factor of the ecoregion times its factor of the site class; an area not in the table, or not known, is 1",
      isapprox(fa, [1.5 * 1.2, 0.7]) && isapprox(collect(s3[1][2]), [0.20 * 1.8, 0.30 * 0.7, 0.05 * 0.7, 0.0]) && R.rx_factors(f3, Dict("l4" => "9.9.9.99z", "site_class" => "")) == [1.0, 1.0] &&
      isapprox(R.rx_factors(f3, Dict("l4" => "8.5.3.75b", "site_class" => "5")), [0.5, 1.0]) && isempty(m3.about["edited_factors"]))
m4 = R.rx_parse(two(Any[HV, HR], Any[TV, TR]; ha=ha, ta=ta, fit=Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 1.4, "8.5.3.75b" => 0.5), "site_class" => Dict{String,Any}("3" => 1.2))))
check("a factor that differs from the list's fitted copy marks the list", m4.about["edited_factors"] == Dict("family" => ["harvest"]))
XT = mk("XT", Dict{String,Any}(), Dict{String,Any}("thinning" => 1.0))
check("refused: a harvest rule with a rate for thinning, a list of another name, a factor by an area the rules do not know, a factor below 0",
      bad(() -> R.rx_parse(two(Any[XT], Any[TR]))) && bad(() -> R.rx_parse(merge(raw, Dict{String,Any}("owner_classes" => Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}("salvage" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => Any[HR])))))))) &&
      bad(() -> R.rx_parse(two(Any[HR], Any[TR]; ha=Dict{String,Any}("county" => Dict{String,Any}("001" => 1.0))))) && bad(() -> R.rx_parse(two(Any[HR], Any[TR]; ha=Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => -0.1))))))
fr = m.classes["family"]; anyf = [v for st in fr for (_, t) in st.areas for v in values(t)]
check("the file's factors: by ecoregion and by site class in each list, all above 0, none far from 1", all(st -> haskey(st.areas, "l4") && haskey(st.areas, "site_class"), fr) && all(v -> 0.1 < v < 4, anyf) && length(anyf) > 40, string(extrema(anyf)))
println("RX_SELFTEST_DONE ", length(fails), " failed"); exit(isempty(fails) ? 0 : 1)
