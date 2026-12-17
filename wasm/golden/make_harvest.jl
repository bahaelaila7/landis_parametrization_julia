# The harvest generators' pieces, as the Julia gives them: inputs and answers for wasm/tests/harvest.rs, in wasm/golden/harvest/*.json.
#   cd <worktree> && source ./wt_env.sh && ./julia_gdal.sh --project=. --threads=1 wasm/golden/make_harvest.jl
# Numbers that are no JSON number (NaN, Inf) are written as the strings "NaN", "Inf", "-Inf".
using Pan, JSON3, Random
const P = Pan
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const OUT = joinpath(@__DIR__, "harvest"); mkpath(OUT)

enc(x::AbstractFloat) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Inf" : "-Inf") : Float64(x)
enc(x::AbstractDict) = Dict{String,Any}(string(k) => enc(v) for (k, v) in x)
enc(x::NamedTuple) = Dict{String,Any}(string(k) => enc(v) for (k, v) in pairs(x))
enc(x::Union{AbstractVector,Tuple}) = Any[enc(v) for v in x]
enc(x::AbstractMatrix) = Any[enc(collect(x[i, :])) for i in 1:size(x, 1)]
enc(x::Symbol) = string(x)
enc(x) = x
save(name, x) = (open(joinpath(OUT, name * ".json"), "w") do io; JSON3.write(io, enc(x)); end; println(name, ": ", filesize(joinpath(OUT, name * ".json")), " bytes"))
err(f) = try f(); nothing catch e; e isa ErrorException ? e.msg : sprint(showerror, e) end

const RAW = P._rx_plain(JSON3.read(read(joinpath(ROOT, "data", "harvest_rx_gafl.json"), String)))
const M = P.rx_parse(RAW)
const COLS = P.RX_COLUMNS

rule_d(r) = Dict{String,Any}("name" => r.name, "ranges" => sort([Any[string(c), lo, hi] for (c, lo, hi) in r.ranges]; by=x -> x[1]), "planted" => r.planted,
  "type_in" => r.type_in, "type_not" => r.type_not, "state_in" => r.state_in, "state_not" => r.state_not, "rate" => collect(r.rate), "share" => collect(r.share),
  "from" => collect(r.from), "take" => Any[t === nothing ? nothing : t for t in r.take], "edited" => r.edited)
set_d(s) = Dict{String,Any}("name" => s.name, "kinds" => collect(s.kinds), "rules" => [rule_d(r) for r in s.rules], "areas" => s.areas, "edited" => s.edited)
brief_d(s) = Dict{String,Any}("name" => s.name, "kinds" => collect(s.kinds), "rules" => [Any[r.name, r.edited, collect(r.rate)] for r in s.rules], "edited" => s.edited)
model_d(m; show=keys(m.classes), brief=false) = Dict{String,Any}("classes" => Dict(o => [brief ? brief_d(s) : set_d(s) for s in m.classes[o]] for o in show),
  "planting" => Dict(o => Dict(b => Dict("share" => p.share, "species" => [Any[a, b2] for (a, b2) in p.species]) for (b, p) in m.planting[o]) for o in show),
  "trees_per_acre" => m.trees_per_acre, "survival_percent" => m.survival_percent, "none_years" => m.none_years, "sizes" => m.sizes, "about" => m.about)

# ---- the rules: the file, edited classes, refused inputs (rx_selftest.jl's and more)
mk(name, cond, rates; share=0.5, from="below") = Dict{String,Any}("name" => name, "if" => cond, "cut_a_year_pct" => rates,
  "removal" => Dict{String,Any}(k => Dict{String,Any}("share_of_basal_area" => (k == "clearcut" ? 1.0 : share), "from" => (k == "clearcut" ? "across" : from)) for k in P.RX_KINDS))
A = mk("A", Dict{String,Any}("stand_age" => Dict{String,Any}("over" => 20, "up_to" => 40), "planted" => true), Dict{String,Any}("clearcut" => 4.0, "thinning" => 2.0))
B = mk("B", Dict{String,Any}("forest_type" => Dict{String,Any}("not_in" => ["Oak / hickory group"]), "state" => Dict{String,Any}("in" => ["Georgia"])), Dict{String,Any}("thinning" => 1.0))
C = mk("C", Dict{String,Any}(), Dict{String,Any}("other cut" => 0.5))
D = mk("D", Dict{String,Any}("cut_years" => Dict{String,Any}("up_to" => 5), "dstrb_years" => Dict{String,Any}("over" => 2)), Dict{String,Any}("partial" => 10.0); from="above")
fam(rules; pl=Dict{String,Any}("softwood before" => Dict{String,Any}("share_planted" => 0.6, "species" => Dict{String,Any}("131" => 0.75, "111" => 0.25, "0" => 0.1)), "hardwood before" => nothing)) =
  Dict{String,Any}("family" => Dict{String,Any}("rules" => rules, "planting" => pl))
TK = [0.5 0.4 0.3 0.2 0.1; 0.25 0.25 0.25 0.25 0.25; 0.05 0.04 0.03 0.02 0.01]
T0 = Dict{String,Any}(p => Any[TK[a, b] for b in 1:5] for (a, p) in enumerate(P.RX_PARTS))
withtake(t) = (x = deepcopy(A); x["removal"]["thinning"]["take"] = t; x)
fitted_copy(x) = (y = deepcopy(x); y["fitted"] = Dict{String,Any}("if" => deepcopy(y["if"]), "cut_a_year_pct" => deepcopy(y["cut_a_year_pct"]), "removal" => deepcopy(y["removal"])); y)
e0 = fitted_copy(withtake(T0)); e1 = deepcopy(e0); e1["removal"]["thinning"]["take"]["other hardwoods"][1] = 0.5; e2 = deepcopy(e0); delete!(e2["removal"]["thinning"], "take")
e3 = fitted_copy(A); e3["cut_a_year_pct"]["thinning"] = 2.0 + 5e-10; e4 = fitted_copy(A); e4["fitted"]["if"]["stand_age"]["over"] = 20.0
HV = mk("HV", Dict{String,Any}("planted" => true), Dict{String,Any}("clearcut" => 4.0)); HR = mk("HR", Dict{String,Any}(), Dict{String,Any}("clearcut" => 1.0))
TV = mk("TV", Dict{String,Any}("ba" => Dict{String,Any}("over" => 80)), Dict{String,Any}("thinning" => 6.0, "partial" => 1.0)); TR = mk("TR", Dict{String,Any}(), Dict{String,Any}())
two(h, t; ha=Dict{String,Any}(), ta=Dict{String,Any}(), fit=nothing) = Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}(
  "harvest" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => h, "areas" => ha, "fitted" => Dict{String,Any}("areas" => something(fit, ha))),
  "thinning" => Dict{String,Any}("kinds" => Any["thinning", "partial", "other cut"], "rules" => t, "areas" => ta, "fitted" => Dict{String,Any}("areas" => ta))), "planting" => Dict{String,Any}()))
ha = Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 1.5, "8.5.3.75b" => 0.5), "site_class" => Dict{String,Any}("3" => 1.2)); ta = Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 0.7))
# an edit of a file class (so that the golden file need not hold the class): `set` (path, value) pairs, `perm` (path, the order of the list's items, from 0)
function edited(class; set=Any[], perm=nothing)
  c = deepcopy(RAW["owner_classes"][class])
  for (path, v) in set; x = c; for k in path[1:end-1]; x = x[k isa Integer ? k + 1 : k]; end; x[path[end] isa Integer ? path[end] + 1 : path[end]] = v; end
  if perm !== nothing; x = c; for k in perm[1][1:end-1]; x = x[k]; end; x[perm[1][end]] = x[perm[1][end]][perm[2] .+ 1]; end
  Dict{String,Any}(class => c), Dict{String,Any}("class" => class, "set" => set, "perm" => perm)
end
r1 = RAW["owner_classes"]["family"]["sets"]["harvest"]["rules"][1]
c1 = RAW["owner_classes"]["corporate"]["sets"]["thinning"]["rules"][1]; k1 = first(sort([k for (k, v) in c1["if"] if v isa AbstractDict && haskey(v, "over")]))
nthin = length(RAW["owner_classes"]["family"]["sets"]["thinning"]["rules"])
ED = Dict("rate" => edited("family"; set=Any[(Any["sets", "harvest", "rules", 0, "cut_a_year_pct", "clearcut"], Float64(r1["cut_a_year_pct"]["clearcut"]) + 5.0)]),
          "bound" => edited("corporate"; set=Any[(Any["sets", "thinning", "rules", 0, "if", k1, "over"], Float64(c1["if"][k1]["over"]) + 1)]),
          "order" => edited("family"; perm=(Any["sets", "thinning", "rules"], vcat([1, 0], collect(2:nthin-1)))),
          "out" => edited("family"; perm=(Any["sets", "thinning", "rules"], vcat([0], collect(2:nthin-1)))),
          "planting" => edited("family"; set=Any[(Any["planting", "softwood before", "share_planted"], 0.1)]),
          "same" => edited("family"),
          "factor" => edited("unknown"; set=Any[(Any["sets", "harvest", "areas", "l4", "8.3.5.65g"], 2.0)]))
CC = mk("CC", Dict{String,Any}(), Dict{String,Any}("clearcut" => 2.0)); CC["removal"]["clearcut"] = nothing
# a case: the file with its owner_classes replaced (`oc`), its format replaced, its removal sizes replaced; `classes`: the run's own; `show`: the classes to compare
cases = Any[]
case(name; oc=nothing, format=nothing, sizes=nothing, classes=nothing, show=nothing, brief=false, edit=nothing) = push!(cases, (name=name, oc=oc, format=format, sizes=sizes, classes=edit === nothing ? classes : edit[1], show=show, brief=brief, edit=edit === nothing ? nothing : edit[2]))
case("the file"; show=["family", "unknown"])
case("the file, every class"; show=collect(keys(M.classes)), brief=true)
case("an edited rate"; edit=ED["rate"], show=["family", "corporate"], brief=true)
case("an edited bound"; edit=ED["bound"], show=["corporate"], brief=true)
case("the order of the rules"; edit=ED["order"], show=["family"], brief=true)
case("a rule taken out"; edit=ED["out"], show=["family"], brief=true)
case("the planting step"; edit=ED["planting"], show=["family"], brief=true)
case("the same class given back"; edit=ED["same"], show=["family"], brief=true)
case("an edited factor"; edit=ED["factor"], show=["unknown"], brief=true)
case("one list of every kind"; oc=fam(Any[A, B, C, D]), show=["family"])
case("one list as the run's class"; classes=fam(Any[A, B, C]), show=["family"])
case("tables of which trees"; oc=fam(Any[withtake(T0), B, C]), show=["family"])
case("a fitted copy the same"; oc=fam(Any[e0, C]), show=["family"])
case("a fitted table differs"; oc=fam(Any[e1, C]), show=["family"])
case("a fitted table taken away"; oc=fam(Any[e2, C]), show=["family"])
case("a rate within 1e-9 of the fitted"; oc=fam(Any[e3, C]), show=["family"])
case("a fitted bound 20.0 for 20"; oc=fam(Any[e4, C]), show=["family"])
case("two lists"; oc=two(Any[HV, HR], Any[TV, TR]), show=["family"])
case("two lists, areas"; oc=two(Any[HV, HR], Any[TV, TR]; ha=ha, ta=ta), show=["family"])
case("two lists, a factor edited"; oc=two(Any[HV, HR], Any[TV, TR]; ha=ha, ta=ta, fit=Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => 1.4, "8.5.3.75b" => 0.5), "site_class" => Dict{String,Any}("3" => 1.2))), show=["family"])
case("a clearcut needs no share"; oc=fam(Any[CC]), show=["family"])
case("unknown forest type kept"; oc=fam(Any[mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("in" => Any["unknown", "Oak / hickory group"])), Dict{String,Any}("thinning" => 1.0)), C]), show=["family"])
case("the format before the tables"; oc=fam(Any[A, C]), format="conv-harvest-rx/3", show=["family"])
case("sizes of its own"; oc=fam(Any[withtake(Dict{String,Any}(p => Any[1.0, 2.0, 3.0] for p in P.RX_PARTS)), C]), sizes=Any[4, 8, 12], show=["family"])
case("a range of planted and a State not in"; oc=fam(Any[mk("S", Dict{String,Any}("planted" => false, "state" => Dict{String,Any}("not_in" => Any["Florida"]), "ba" => Dict{String,Any}("up_to" => 60.5)), Dict{String,Any}("partial" => 3.0)), C]), show=["family"])
# refused
case("a rate without a share"; oc=fam(Any[Dict{String,Any}("name" => "X", "if" => Dict{String,Any}(), "cut_a_year_pct" => Dict{String,Any}("thinning" => 1.0), "removal" => Dict{String,Any}())]))
case("an unknown column"; oc=fam(Any[mk("X", Dict{String,Any}("slope" => Dict{String,Any}("over" => 1)), Dict{String,Any}())]))
case("an empty range"; oc=fam(Any[mk("X", Dict{String,Any}("ba" => Dict{String,Any}("over" => 50, "up_to" => 50)), Dict{String,Any}())]))
case("an empty range of floats"; oc=fam(Any[mk("X", Dict{String,Any}("qmd" => Dict{String,Any}("over" => 8.5, "up_to" => 2.25)), Dict{String,Any}())]))
case("an unknown class"; classes=Dict{String,Any}("industry" => Dict{String,Any}("rules" => Any[])))
case("another format"; format="conv-harvest-rx/1")
case("a forest type names nothing"; oc=fam(Any[mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("in" => Any[])), Dict{String,Any}("thinning" => 1.0)), C]))
case("a forest type not of the file"; oc=fam(Any[mk("E", Dict{String,Any}("forest_type" => Dict{String,Any}("not_in" => Any["Oak hickory"])), Dict{String,Any}("thinning" => 1.0)), C]))
case("a State names nothing"; oc=fam(Any[mk("E", Dict{String,Any}("state" => Dict{String,Any}("not_in" => Any[])), Dict{String,Any}("thinning" => 1.0)), C]))
case("two rules of one name"; oc=fam(Any[A, A, C]))
case("a share over 1"; oc=fam(Any[(t = mk("TH", Dict{String,Any}(), Dict{String,Any}("thinning" => 0.0)); t["removal"]["thinning"]["share_of_basal_area"] = 1.5; t)]))
case("a rate over 100"; oc=fam(Any[mk("X", Dict{String,Any}(), Dict{String,Any}("partial" => 101.0))]))
case("from the middle"; oc=fam(Any[mk("X", Dict{String,Any}(), Dict{String,Any}("partial" => 1.0); from="middle")]))
case("a table without a part"; oc=fam(Any[withtake(Dict{String,Any}(p => T0[p] for p in P.RX_PARTS[1:2])), C]))
case("a table's row too short"; oc=fam(Any[withtake(merge(T0, Dict{String,Any}("other softwoods" => Any[0.2, 0.2]))), C]))
case("a table's number over 20"; oc=fam(Any[withtake(merge(T0, Dict{String,Any}("other softwoods" => Any[0.2, 0.2, 21.0, 0.2, 0.2]))), C]))
case("a table of zeros"; oc=fam(Any[withtake(Dict{String,Any}(p => Any[0, 0, 0, 0, 0] for p in P.RX_PARTS)), C]))
case("a harvest rule with a thinning rate"; oc=two(Any[mk("XT", Dict{String,Any}(), Dict{String,Any}("thinning" => 1.0))], Any[TR]))
case("a list of another name"; oc=Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}("salvage" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => Any[HR])))))
case("a list that cuts no kind"; oc=Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}("harvest" => Dict{String,Any}("kinds" => Any[], "rules" => Any[HR])))))
case("two lists of one kind"; oc=Dict{String,Any}("family" => Dict{String,Any}("sets" => Dict{String,Any}("harvest" => Dict{String,Any}("kinds" => Any["clearcut"], "rules" => Any[HR]), "thinning" => Dict{String,Any}("kinds" => Any["clearcut", "thinning"], "rules" => Any[TR])))))
case("a factor by a county"; oc=two(Any[HR], Any[TR]; ha=Dict{String,Any}("county" => Dict{String,Any}("001" => 1.0))))
case("a factor below 0"; oc=two(Any[HR], Any[TR]; ha=Dict{String,Any}("l4" => Dict{String,Any}("8.5.3.75f" => -0.1))))
case("a planted share over 1"; oc=fam(Any[C]; pl=Dict{String,Any}("softwood before" => Dict{String,Any}("share_planted" => 1.5, "species" => Dict{String,Any}()))))
case("sizes that do not rise"; sizes=Any[5, 5, 9])
rules_out = Any[]
for c in cases
  j = deepcopy(RAW)
  c.oc === nothing || (j["owner_classes"] = c.oc)
  c.format === nothing || (j["format"] = c.format)
  c.sizes === nothing || (j["removal_sizes"] = Dict{String,Any}("lower_edges_in" => c.sizes))
  local m; e = err(() -> (m = P.rx_parse(j; classes=c.classes)))
  push!(rules_out, Dict{String,Any}("name" => c.name, "oc" => c.oc, "format" => c.format, "sizes" => c.sizes, "classes" => c.edit === nothing ? c.classes : nothing, "edit" => c.edit,
                                    "brief" => c.brief, "answer" => e === nothing ? model_d(m; show=something(c.show, String[]), brief=c.brief) : Dict("error" => e)))
end
save("rx_rules", rules_out)

# ---- matching, steps, factors, the grid, on the file's rules and on made lists
rng = MersenneTwister(20261217)
TYPES = vcat(String.(RAW["forest_types"]), ["unknown"]); L4S = vcat(collect(keys(M.classes["family"][1].areas["l4"]))[1:10], ["", "9.9.9.99z"])
stand(r) = (stand_age=rand(r) < 0.1 ? NaN : round(100 * rand(r); digits=rand(r, 0:2)), ba=round(200 * rand(r); digits=rand(r, 0:2)), qmd=round(20 * rand(r); digits=rand(r, 0:3)),
  height=round(120 * rand(r); digits=rand(r, 0:2)), softwood_share=rand(r) < 0.2 ? rand(r, (0.0, 1.0, 0.995, 0.985)) : round(rand(r); digits=rand(r, 1:4)),
  dstrb_years=rand(r) < 0.6 ? 99.0 : Float64(rand(r, 0:20)), cut_years=rand(r) < 0.6 ? 99.0 : Float64(rand(r, 0:20)) + rand(r, (0.0, 0.5)),
  planted=rand(r, Bool), forest_type=rand(r, TYPES), state=rand(r, ("Georgia", "Florida", "unknown")))
steps_out = Any[]
for i in 1:220
  x = stand(rng); o = rand(rng, collect(keys(M.classes))); sets = M.classes[o]; per = rand(rng, (5, 7, 10, 12, 1)); mult = rand(rng, (1.0, 0.5, 2.5))
  l4 = rand(rng, L4S); site = rand(rng, ("", "1", "3", "5", "7")); fac = P.rx_factors(sets, Dict("l4" => l4, "site_class" => site))
  xs = P.rx_snap(x, M.about["grid"]); st = P.rx_steps(sets, xs, per, mult, M.none_years, fac)
  push!(steps_out, Dict{String,Any}("x" => x, "owner" => o, "period" => per, "mult" => mult, "l4" => l4, "site" => site,
    "snapped" => Any[getproperty(xs, Symbol(k)) for k in COLS], "fac" => fac, "steps" => Any[Any[s[1], collect(s[2])] for s in st],
    "kind_rules" => Any[(r = P.rx_kind_rule(sets, st[1][1], j); r === nothing ? nothing : r.name) for j in 1:4]))
end
ml = P.rx_parse(merge(RAW, Dict{String,Any}("owner_classes" => fam(Any[A, B, D, C])))).classes["family"][1].rules
period_out = Any[]
for i in 1:120
  x = stand(rng); per = rand(rng, (5, 7, 10, 13)); mult = rand(rng, (1.0, 2.0))
  H, at = P.rx_period(ml, x, per, mult, 99.0)
  push!(period_out, Dict{String,Any}("x" => x, "period" => per, "mult" => mult, "H" => collect(H), "at" => at, "match" => P.rx_match(ml, x)))
end
save("rx_steps", Dict("file" => steps_out, "made" => Dict("oc" => fam(Any[A, B, D, C]), "cases" => period_out)))

# ---- which trees: rx_fill, rx_table_weights; the draws over steps; planting
fill_out = Any[]
for i in 1:120
  n = rand(rng, 0:9); mt = Float64[rand(rng) < 0.15 ? 0.0 : 30 * rand(rng) for _ in 1:n]; w = Float64[rand(rng) < 0.15 ? 0.0 : rand(rng) < 0.5 ? round(20 * rand(rng); digits=2) : rand(rng) for _ in 1:n]
  tot = sum(mt; init=0.0); target = rand(rng) < 0.1 ? -1.0 : rand(rng) < 0.1 ? tot : 1.2 * tot * rand(rng)
  push!(fill_out, Dict{String,Any}("metric" => mt, "weight" => w, "target" => target, "answer" => P.rx_fill(mt, w, target)))
end
push!(fill_out, Dict{String,Any}("metric" => [1.0, -1.0], "weight" => [1.0, 1.0], "target" => 0.5, "answer" => Dict("error" => err(() -> P.rx_fill([1.0, -1.0], [1.0, 1.0], 0.5)))))
push!(fill_out, Dict{String,Any}("metric" => [1.0], "weight" => [1.0, 1.0], "target" => 0.5, "answer" => Dict("error" => err(() -> P.rx_fill([1.0], [1.0, 1.0], 0.5)))))
tw_out = Any[]
for i in 1:120
  n = rand(rng, 0:8); sp = String[rand(rng, ("PITA", "PIEL", "QUNI", "LIST2", "_S", "_H", "ACRU")) for _ in 1:n]; soft = [s in ("PITA", "PIEL", "_S") for s in sp]
  edges = rand(rng) < 0.7 ? collect(P.RX_SIZES) : [2.0, 6.0, 10.0]; tk = round.(3 * rand(rng, 3, length(edges)); digits=2)
  d = Float64[rand(rng) < 0.25 ? rand(rng, edges) : rand(rng) < 0.1 ? 1.0 : 30 * rand(rng) for _ in 1:n]; mt = Float64[rand(rng) < 0.3 ? 10.0 : 20 * rand(rng) for _ in 1:n]
  push!(tw_out, Dict{String,Any}("species" => sp, "soft" => soft, "dbh" => d, "metric" => mt, "edges" => edges, "take" => tk, "answer" => P.rx_table_weights(sp, soft, d, mt, edges, tk)))
end
push!(tw_out, Dict{String,Any}("species" => ["A"], "soft" => [true], "dbh" => [5.0], "metric" => [1.0], "edges" => [5.0, 7.0], "take" => TK, "answer" => Dict("error" => err(() -> P.rx_table_weights(["A"], [true], [5.0], [1.0], [5.0, 7.0], TK)))))
draw_out = Any[]
for i in 1:200
  ns = rand(rng, 1:3); H = [ntuple(j -> rand(rng) < 0.5 ? 0.0 : 0.3 * rand(rng), 4) for _ in 1:ns]; u1 = rand(rng); u2 = rand(rng)
  push!(draw_out, Dict{String,Any}("H" => [collect(h) for h in H], "u1" => u1, "u2" => u2, "step" => collect(P.rx_draw_step(H, u1, u2)), "one" => P.rx_draw(H[1], u1, u2)))
end
push!(draw_out, Dict{String,Any}("H" => [[0.0, 0.2, 0.0, 0.1]], "u1" => 0.0, "u2" => 0.9999999999, "step" => collect(P.rx_draw_step([(0.0, 0.2, 0.0, 0.1)], 0.0, 0.9999999999)), "one" => P.rx_draw((0.0, 0.2, 0.0, 0.1), 0.0, 0.9999999999)))
mp = P.rx_parse(merge(RAW, Dict{String,Any}("owner_classes" => merge(RAW["owner_classes"], fam(Any[A, C])))))
plant_out = Any[]
for o in vcat(collect(keys(mp.classes)), ["nobody"]), soft in (true, false), known in ([131, 111, 121], [111], [999], Int[], [131, 107, 471, 513, 121, 111])
  for _ in 1:4
    u1 = rand(rng); u2 = rand(rng)
    push!(plant_out, Dict{String,Any}("owner" => o, "soft" => soft, "known" => known, "u1" => u1, "u2" => u2, "answer" => P.rx_planting(mp, o, soft, u1, u2, Set(known))))
  end
end
save("rx_pieces", Dict("fill" => fill_out, "weights" => tw_out, "draws" => draw_out, "planting" => Dict("oc" => fam(Any[A, C]), "cases" => plant_out)))

# ---- the survival model: both files, the rate's parts, the groups, the leading species, the trees of 1 inch and more, the outline
bau_out = Dict{String,Any}()
for (name, path) in (("r4", P.BAU_R4), ("gafl", P.BAU_GAFL))
  m = P.load_bau_model(path); bcases = Any[]
  for i in 1:50
    x = Dict{String,Any}("ba" => rand(rng) < 0.1 ? NaN : 250 * rand(rng), "tree_dia" => rand(rng) < 0.1 ? NaN : 20 * rand(rng), "tree_height" => rand(rng) < 0.1 ? NaN : 120 * rand(rng),
      "softwood_share" => rand(rng) < 0.1 ? NaN : rand(rng), "site_class" => rand(rng) < 0.2 ? NaN : Float64(rand(rng, 1:7)), "lat" => rand(rng) < 0.1 ? NaN : 24 + 14 * rand(rng),
      "lon" => -92 + 17 * rand(rng), "forest_type" => rand(rng, TYPES), "planted" => rand(rng, Bool), "cut_before" => rand(rng, Bool), "disturbed_before" => rand(rng, Bool),
      "owner" => rand(rng, ("private", "national forest", "other federal", "state and local", "unknown")), "reserved" => rand(rng, Bool),
      "leading" => rand(rng, vcat(collect(P.BAU_GROUPS), ["none"])), "leading_share" => rand(rng), "leading_ba" => 100 * rand(rng), "leading_height" => rand(rng) < 0.1 ? NaN : 100 * rand(rng))
    age = rand(rng) < 0.1 ? NaN : 150 * rand(rng) - 5; year = rand(rng, 1990:2040); lvl = rand(rng, ("recent", "long_run")); lm = rand(rng, (0.0, log(2.0)))
    k = m.kinds[m.order[1]]
    push!(bcases, Dict{String,Any}("x" => x, "age" => age, "year" => year, "level" => lvl, "logmult" => lm,
      "static" => Dict(kk => P.bau_static(m.kinds[kk], x) for kk in m.order), "log_rate" => Dict(kk => P.bau_log_rate(m.kinds[kk], x, age, year) for kk in m.order),
      "year_part" => Dict(kk => P.bau_year(m.kinds[kk], year, lvl, lm) for kk in m.order), "year_none" => Dict(kk => P.bau_year(m.kinds[kk], nothing, lvl, lm) for kk in m.order),
      "field" => P._bau_field(k, Float64(x["lat"]), Float64(x["lon"])), "along_age" => P._bau_along(k.age, age)))
  end
  verify = joinpath(ROOT, "results", "bau_verify.json")
  bau_out[name] = Dict{String,Any}("about" => m.about, "order" => m.order, "selftest" => P.bau_selftest(m), "said" => P.bau_said(m), "verify_file" => isfile(verify), "cases" => bcases,
    "edges" => m.edges, "takes" => Dict(o => Dict(k => Dict("shares" => t.shares, "take" => t.take) for (k, t) in ks) for (o, ks) in m.takes), "removal" => m.removal,
    "planted_share" => m.planted_share, "species_region" => m.species_region, "trees_per_acre" => m.trees_per_acre, "survival_percent" => m.survival_percent)
end
pts = Any[[32.5, -83.5], [28.0, -81.5], [NaN, NaN], [32.5, -87.0], [33.56, -81.72], [34.85, -82.4], [32.6, -85.4], [31.0, -88.0], [33.45, -82.1], [31.2, -81.6], [34.8, -85.4], [30.5, -87.2], [25.4, -80.7]]
append!(pts, Any[[24 + 12 * rand(rng), -90 + 12 * rand(rng)] for _ in 1:150])
bau_out["covered"] = Any[Dict("lat" => p[1], "lon" => p[2], "answer" => P.bau_covered(p[1], p[2])) for p in pts]
bau_out["groups"] = Any[Dict("code" => c, "soft" => s, "sym" => y, "group" => P.bau_group(c, s), "group_sym" => P.bau_group_sym(c, s, y))
  for (c, s, y) in ((131, true, "PITA"), (111, true, "PIEL"), (121, true, "PIPA"), (110, true, "PIEC"), (802, false, "QUAL"), (800, false, "QU"), (899, false, "QX"), (900, false, "X"), (611, false, "LIST"), (316, false, "ACRU"),
                    (-1, true, "_S"), (-2, false, "_H"), (0, false, "_GRP_28_LST"), (0, false, "_GRP_25_HST"), (0, false, "_GRP_41_HST"), (0, false, "_GRP_3_LST"), (0, true, "_GRP_3_LST"), (0, false, "_H_LST"), (0, true, "_GRP_26"), (0, false, "_GRP_x"))]
lead = Any[]
for i in 1:60
  n = rand(rng, 0:7); gs = String[rand(rng, vcat(collect(P.BAU_GROUPS), ["other"])) for _ in 1:n]; w = Float64[rand(rng) < 0.2 ? 5.0 : 10 * rand(rng) for _ in 1:n]; h = Float64[80 * rand(rng) for _ in 1:n]; ba = 150 * rand(rng)
  push!(lead, Dict{String,Any}("groups" => gs, "w" => w, "h" => h, "ba" => ba, "answer" => P.bau_leading(gs, w, h, ba)))
end
push!(lead, Dict{String,Any}("groups" => ["oak", "loblolly pine"], "w" => [5.0, 5.0], "h" => [40.0, 70.0], "ba" => 10.0, "answer" => P.bau_leading(["oak", "loblolly pine"], [5.0, 5.0], [40.0, 70.0], 10.0)))
push!(lead, Dict{String,Any}("groups" => ["oak", "loblolly pine", "oak"], "w" => [0.1, 0.2, 0.1], "h" => [40.0, 70.0, 50.0], "ba" => 10.0, "answer" => P.bau_leading(["oak", "loblolly pine", "oak"], [0.1, 0.2, 0.1], [40.0, 70.0, 50.0], 10.0)))
bau_out["leading"] = lead
allt = Any[]
for i in 1:60
  n = rand(rng, 0:7); A_ = Tuple{Float64,Float64,Float64,Bool}[(rand(rng) < 0.2 ? 100.0 : 1000 * rand(rng), 2.54 + 40 * rand(rng), rand(rng) < 0.3 ? 20.0 : 30 * rand(rng), rand(rng, Bool)) for _ in 1:n]
  push!(allt, Dict{String,Any}("A" => [collect(a) for a in A_], "answer" => P.bau_all_trees(A_)))
end
bau_out["all_trees"] = allt
save("bau_pieces", bau_out)

# ---- the runs' parts: the units' records, cycles with stand-in stands (fixed states; every cut and planting recorded), the logs, several runs as one
const PS = P.load_paramset(read(joinpath(ROOT, "results", "params_yaml", "gafl_hbad4p.yaml"), String), P.ScenarioConfig())
unit_d(b) = Dict{String,Any}(string(f) => getfield(b, f) for f in fieldnames(typeof(b)))
ev_d(e) = e === nothing ? nothing : Dict{String,Any}(string(k) => v for (k, v) in pairs(e))
clean(d) = Dict{String,Any}(k => (v isa AbstractFloat && isnan(v) ? nothing : v) for (k, v) in d)
L4R = ["8.3.5.65g", "8.5.3.75f", "8.3.4.45a", "", "9.9.9.99z"]
function plots_meta(r, n; place=:gafl, stands=true, owners=("family", "corporate", "timber investment", "federal", "state and local", "private", "unknown forest", nothing))
  plots = Any[]; meta = Any[]
  for i in 1:n
    cn = "s$i"; st = stands && rand(r) < 0.4 ? "st" * string(rand(r, 1:4)) : nothing
    lat, lon = place == :gafl ? (30.5 + 3.5 * rand(r), -84.8 + 3.0 * rand(r)) : place == :mixed ? (i == 1 ? (32.5, -87.0) : (31 + 3 * rand(r), -84 + 2 * rand(r))) : (NaN, NaN)
    pd = Dict{String,Any}("cn" => cn, "acres" => rand(r) < 0.05 ? 0.0 : round(1 + 30 * rand(r); digits=1))
    st === nothing || (pd["stand"] = st)
    o = rand(r, owners); o === nothing || (pd["owner"] = o)
    rand(r) < 0.15 && (pd["reserved"] = rand(r, Bool))
    rand(r) < 0.3 && (pd["state"] = rand(r, ("Georgia", "Florida")))
    rand(r) < 0.2 ? (pd["planted"] = rand(r, Bool)) : rand(r) < 0.4 && (pd["planted_chance"] = rand(r, (0.0, 1.0, 0.5, 0.3)))
    rand(r) < 0.2 && (pd["forest_type"] = rand(r, TYPES))
    rand(r) < 0.2 && (pd["stand_age"] = round(80 * rand(r); digits=1))
    rand(r) < 0.2 && (pd["l4"] = rand(r, L4R))
    rand(r) < 0.2 && (pd["site_class"] = rand(r, 1:7))
    push!(plots, pd)
    push!(meta, Dict{String,Any}("cn" => cn, "l4" => get(pd, "l4", rand(r, L4R)), "l3" => "8.3.5", "lat" => lat, "lon" => lon, "key" => "k$i", "siteclcd" => get(pd, "site_class", rand(r, 0:7))))      # (gen_units: the plot's own l4 and site class)
  end
  plots, meta
end
nt(d) = NamedTuple{Tuple(Symbol.(collect(keys(d))))}(Tuple(values(d)))
rx_state(r) = (b = rand(r) < 0.1 ? 0.0 : 150 * rand(r); (ba=b, qmd=b == 0 ? 0.0 : 4 + 10 * rand(r), height=b == 0 ? 0.0 : 30 + 60 * rand(r), softwood_share=rand(r, (0.0, 1.0, rand(r))),
               big_ba=b == 0 ? 0.0 : (rand(r) < 0.1 ? 0.0 : b * rand(r)), mean_age=b == 0 ? NaN : 60 * rand(r)))
bau_state(r) = (b = rand(r) < 0.1 ? 0.0 : 150 * rand(r); big = b == 0 ? 0.0 : (rand(r) < 0.1 ? 0.0 : b * rand(r));
  (ba=b, tree_dia=big == 0 ? NaN : 5 + 8 * rand(r), tree_height=big == 0 ? NaN : 30 + 60 * rand(r), softwood_share=big == 0 ? NaN : rand(r), big_ba=big, mean_age=b == 0 ? NaN : 60 * rand(r),
   all_dia=b == 0 ? NaN : 2 + 8 * rand(r), all_height=b == 0 ? NaN : 20 + 60 * rand(r), all_softwood=b == 0 ? NaN : rand(r),
   leading=big == 0 ? "none" : rand(r, collect(P.BAU_GROUPS)), leading_share=big == 0 ? 0.0 : rand(r), leading_ba=big == 0 ? 0.0 : big * rand(r), leading_height=big == 0 ? 0.0 : 40 + 40 * rand(r)))
KNOWN = Dict(131 => "PITA", 111 => "PIEL", 121 => "PIPA2")
function rx_run(name, act, n, per, ncyc, oc, known, seed, place)
  r = MersenneTwister(length(name)); plots, meta = plots_meta(r, n; place=place)
  states = [rx_state(r) for _ in 1:n]; acr = [Float64(p["acres"]) for p in plots]
  j = deepcopy(RAW); oc === nothing || (j["owner_classes"] = oc); m = P.rx_parse(j; classes=get(act, "rules", nothing))
  pl = [nt(p) for p in plots]; um = [merge(nt(x), (gen=true,)) for x in meta]
  w = String[]; local units; e = err(() -> (units = P.rx_units(PS, m, act, um, pl, states, w; seed=seed)))
  rec = Dict{String,Any}("name" => name, "act" => act, "drop_unknown" => oc !== nothing, "known" => Dict(string(k) => v for (k, v) in known), "seed" => seed, "period" => per, "plots" => plots, "meta" => meta, "states" => states)
  if e !== nothing; rec["error"] = e; return rec; end
  rec["units0"] = [unit_d(b) for b in units]; rec["warnings0"] = copy(w)
  ned = sum(length(v) for v in values(m.about["edited"]); init=0)       # run_scenario_hbad4p's words
  push!(rec["warnings0"], "harvest prescriptions are experimental: stands are cut at random at the yearly rates of the first rule of their owner class they meet " *
                    "(rules fitted to FIA remeasurements, $(m.about["region"]); conv/DECISIONS.md C34)" * (ned > 0 ? "; $ned rule(s) of this run were edited" : "") *
                    "; with HBAD4P a planted clearcut shows its trees $(P.H4_PLANT_LAG) years later, at 1 inch")
  groups = P.bau_groups(pl, um); rec["groups"] = [Any[k, us .- 1] for (k, us) in groups]
  start = [clean(merge(Dict{String,Any}(String(k) => v for (k, v) in pairs(states[u])), Dict{String,Any}("stand_age" => units[u].age, "forest_type" => units[u].forest_type,
            "planted" => units[u].planted, "owner" => units[u].owner, "reserved" => units[u].reserved, "state" => units[u].state))) for u in 1:n]
  log = Any[]; cyc = Any[]
  for c in 0:ncyc-1
    calls = Any[]; wc = String[]
    evs, Hs, at = P.rx_cycle!(m, units, u -> states[u], act, c, per, seed, groups, acr, (u, a) -> push!(calls, Any["cut", u - 1, a]), (u, a) -> push!(calls, Any["plant", u - 1, a]), known, wc)
    push!(log, (cycle=c, events=evs, H=Hs, rule=at)); push!(cyc, Dict{String,Any}("events" => [ev_d(x) for x in evs], "H" => Hs, "at" => at, "calls" => calls, "warnings" => wc, "units" => c == ncyc - 1 ? [unit_d(b) for b in units] : nothing))
    c == 0 && n > 2 && (units[3].reserved = true)                     # land that left forest (RxRun::reserve)
  end
  rec["cycles"] = cyc; rec["reserve_after_0"] = 2
  rec["log"] = P._rx_log(m, act, log, [x["cn"] for x in meta], acr, per, start, units)
  rec
end
RXC = (
    ("the file, map owners", Dict{String,Any}("kind" => "rx_harvest", "owner" => "map", "multiplier" => 6.0, "diagnostics" => true, "federal_class" => "other federal"), 20, 10, 3, nothing, KNOWN, 7, :gafl),
    ("the file, a run's edited class", Dict{String,Any}("kind" => "rx_harvest", "owner" => "family", "multiplier" => 3.0, "diagnostics" => true, "state" => "Georgia",
       "rules" => fam(Any[withtake(T0), mk("Z", Dict{String,Any}(), Dict{String,Any}("clearcut" => 30.0, "partial" => 20.0); share=0.3, from="above")])), 30, 5, 3, nothing, KNOWN, 3, :gafl),
    ("no species to plant", Dict{String,Any}("kind" => "rx_harvest", "owner" => "corporate", "multiplier" => 8.0, "reserved" => false), 24, 7, 2, nothing, Dict(999 => "XX"), 11, :none),
    ("no class unknown, private recorded", Dict{String,Any}("kind" => "rx_harvest", "owner" => "recorded", "private_class" => "timber investment", "multiplier" => 5.0, "diagnostics" => true), 24, 5, 2,
       Dict{String,Any}(k => v for (k, v) in RAW["owner_classes"] if k != "unknown"), KNOWN, 5, :gafl),
    ("reserved", Dict{String,Any}("kind" => "rx_harvest", "owner" => "unknown", "reserved" => true, "diagnostics" => true), 6, 5, 1, nothing, KNOWN, 1, :gafl))
rx_runs = Any[rx_run(c...) for c in RXC]
for (name, act) in (("an owner not known", Dict{String,Any}("owner" => "nobody")), ("a private class not known", Dict{String,Any}("owner" => "recorded", "private_class" => "tribal")),
                    ("a federal class not known", Dict{String,Any}("owner" => "map", "federal_class" => "federal")))
  r = MersenneTwister(1); plots, meta = plots_meta(r, 3); states = [rx_state(r) for _ in 1:3]
  push!(rx_runs, Dict{String,Any}("name" => name, "act" => act, "drop_unknown" => false, "known" => Dict(), "seed" => 1, "period" => 5, "plots" => plots, "meta" => meta, "states" => states,
    "error" => err(() -> P.rx_units(PS, M, act, [merge(nt(x), (gen=true,)) for x in meta], [nt(p) for p in plots], states, String[]; seed=1))))
end
let r = MersenneTwister(2); plots, meta = plots_meta(r, 2); plots[1]["planted_chance"] = 1.5; delete!(plots[1], "planted"); states = [rx_state(r) for _ in 1:2]
  push!(rx_runs, Dict{String,Any}("name" => "a chance that is no chance", "act" => Dict{String,Any}(), "drop_unknown" => false, "known" => Dict(), "seed" => 1, "period" => 5, "plots" => plots, "meta" => meta, "states" => states,
    "error" => err(() -> P.rx_units(PS, M, Dict{String,Any}(), [merge(nt(x), (gen=true,)) for x in meta], [nt(p) for p in plots], states, String[]; seed=1))))
end
save("rx_runs", rx_runs)

function bau_run(name, act, n, per, ncyc, seed, place)
  r = MersenneTwister(length(name)); plots, meta = plots_meta(r, n; place=place)
  states = [bau_state(r) for _ in 1:n]; acr = [Float64(p["acres"]) for p in plots]; y0 = [rand(r, 2015:2024) for _ in 1:n]
  pl = [nt(p) for p in plots]; um = [merge(nt(x), (gen=true,)) for x in meta]
  w = String[]; local units; e = err(() -> (units = P.bau_units(PS, act, um, pl, states, w; seed=seed)))
  rec = Dict{String,Any}("name" => name, "act" => act, "seed" => seed, "period" => per, "plots" => plots, "meta" => meta, "states" => states, "year0" => y0)
  if e !== nothing; rec["error"] = e; return rec; end
  m = P.bau_model(PS.scen, units); rec["model"] = m.about["states"]
  rec["units0"] = [unit_d(b) for b in units]; rec["warnings0"] = vcat(w, [P.bau_said(m) * "; with HBAD4P a planted clearcut shows its trees $(P.H4_PLANT_LAG) years later, at 1 inch"])
  groups = P.bau_groups(pl, um); rec["groups"] = [Any[k, us .- 1] for (k, us) in groups]
  start = [clean(merge(Dict{String,Any}(String(k) => v for (k, v) in pairs(states[u])), Dict{String,Any}("stand_age" => units[u].age, "forest_type" => units[u].forest_type,
            "planted" => units[u].planted, "owner" => units[u].owner, "site_class" => units[u].site_class))) for u in 1:n]
  log = Any[]; cyc = Any[]
  for c in 0:ncyc-1
    calls = Any[]
    evs, Hs = P.bau_cycle!(m, PS, units, u -> states[u], act, c, per, y0, seed, groups, acr, (u, a) -> push!(calls, Any["cut", u - 1, a]), (u, a) -> push!(calls, Any["plant", u - 1, a]))
    push!(log, (cycle=c, events=evs, H=Hs)); push!(cyc, Dict{String,Any}("events" => [ev_d(x) for x in evs], "H" => Hs, "calls" => calls, "units" => c == ncyc - 1 ? [unit_d(b) for b in units] : nothing))
  end
  rec["cycles"] = cyc; rec["log"] = P._bau_log(m, act, log, [x["cn"] for x in meta], acr, per, start)
  rec
end
BAUC = (
    ("Georgia and Florida, map owners", Dict{String,Any}("kind" => "bau_harvest", "owner" => "map", "multiplier" => 6.0, "diagnostics" => true), 20, 10, 3, 7, :gafl),
    ("Georgia and Florida, calendar years, long run", Dict{String,Any}("kind" => "bau_harvest", "owner" => "private", "multiplier" => 4.0, "year_effects" => "calendar", "level" => "long_run", "diagnostics" => true), 30, 5, 3, 3, :gafl),
    ("a stand in Alabama: the eight States", Dict{String,Any}("kind" => "bau_harvest", "owner" => "map", "multiplier" => 6.0, "federal_class" => "other federal", "diagnostics" => true), 30, 10, 3, 5, :mixed),
    ("no place given", Dict{String,Any}("kind" => "bau_harvest", "owner" => "recorded", "reserved" => "recorded", "multiplier" => 5.0), 20, 7, 2, 2, :none))
bau_runs = Any[bau_run(c...) for c in BAUC]
for (name, act) in (("an owner not known", Dict{String,Any}("owner" => "family")), ("a federal class not known", Dict{String,Any}("owner" => "map", "federal_class" => "federal")),
                    ("a level not known", Dict{String,Any}("level" => "soon")), ("a multiplier of 0", Dict{String,Any}("multiplier" => 0.0)))
  r = MersenneTwister(1); plots, meta = plots_meta(r, 3); states = [bau_state(r) for _ in 1:3]; pl = [nt(p) for p in plots]; um = [merge(nt(x), (gen=true,)) for x in meta]
  e = err(() -> (us = P.bau_units(PS, act, um, pl, states, String[]; seed=1); m = P.bau_model(PS.scen, us);
                 P.bau_cycle!(m, PS, us, u -> states[u], act, 0, 5, [2020, 2020, 2020], 1, P.bau_groups(pl, um), ones(3), (u, a) -> nothing, (u, a) -> nothing)))
  push!(bau_runs, Dict{String,Any}("name" => name, "act" => act, "seed" => 1, "period" => 5, "plots" => plots, "meta" => meta, "states" => states, "year0" => [2020, 2020, 2020], "error" => e))
end
save("bau_runs", bau_runs)

# several runs as one: the logs (both generators) and the plots' rows
sums = Any[]          # the logs of runs of rx_runs' / bau_runs' cases with other seeds, as one (the test makes the logs itself)
for (gen, i, seeds) in (("rx", 1, [7, 8, 9]), ("bau", 1, [7, 8, 9]), ("rx", 3, [1, 2]), ("bau", 2, [3]))
  logs = gen == "rx" ? [rx_run(RXC[i][1:7]..., sd, RXC[i][9])["log"] for sd in seeds] : [bau_run(BAUC[i][1:5]..., sd, BAUC[i][7])["log"] for sd in seeds]
  push!(sums, Dict{String,Any}("generator" => gen, "case" => i - 1, "seeds" => seeds, "answer" => P._bau_summary(logs)))
end
r = MersenneTwister(9); runs = Any[]
for i in 1:3
  d = Dict{String,Any}()
  for cn in ("a", "b", "c")
    d[cn] = cn == "c" ? (status="no_data", message="none", metrics=P.SCMetrics[], dist=Dict{Int,Any}(), spsym=Dict{Int16,String}()) :
      (status="ok", message=cn == "b" ? "left forest after 2030 (land-use change)" : "", metrics=[P.SCMetrics(2020 + 5t, (100 * rand(r) for _ in 2:fieldcount(P.SCMetrics))...) for t in 0:3],
       dist=Dict(2020 + 5t => Dict{Tuple{Int16,Int},NTuple{2,Float64}}((Int16(sp), cl) => (10 * rand(r), rand(r)) for sp in (131, 802) for cl in (2, 4) if rand(r) < 0.8) for t in 0:3), spsym=Dict{Int16,String}(131 => "PITA", 802 => "QUAL"))
  end
  push!(runs, d)
end
runs_d(x) = Dict(cn => Dict{String,Any}("status" => v.status, "message" => v.message, "metrics" => [Dict(string(f) => getfield(m, f) for f in fieldnames(P.SCMetrics)) for m in v.metrics],
                                       "dist" => Dict(string(y) => [Any[k[1], k[2], a, b] for (k, (a, b)) in sort(collect(d))] for (y, d) in v.dist)) for (cn, v) in x)
mean = Dict("runs" => [runs_d(x) for x in runs], "answer" => runs_d(P._bau_mean(runs)))
acts = Any[]
for plan in (Dict("actions" => Any[]), Dict("cycles" => 2), Dict("actions" => Any[Dict("kind" => "plant"), Dict("kind" => "rx_harvest", "owner" => "family")]),
             Dict("actions" => Any[Dict("kind" => "bau_harvest"), Dict("kind" => "harvest")]), Dict("actions" => Any[Dict("kind" => "bau_harvest"), Dict("kind" => "rx_harvest")]))
  local a; e = err(() -> (a = P._bau_action(plan)))
  push!(acts, Dict("plan" => plan, "answer" => e === nothing ? a : Dict("error" => e)))
end
planted = Any[]
for (i, pd) in enumerate((Dict("cn" => "x", "planted" => true), Dict("cn" => "x", "planted" => false, "planted_chance" => 1.0), Dict("cn" => "p1", "planted_chance" => 0.5),
                          Dict("cn" => "p2", "planted_chance" => 0.5, "stand" => "A"), Dict("cn" => "p3", "planted_chance" => 0.5, "stand" => "A"), Dict("cn" => "x"),
                          Dict("cn" => "x", "planted_chance" => -0.1)))
  for seed in (1, 2, 7, 123)
    local a; e = err(() -> (a = P._unit_planted(nt(pd), nothing, seed)))
    push!(planted, Dict("plot" => pd, "seed" => seed, "answer" => e === nothing ? a : Dict("error" => e)))
  end
end
save("runs_misc", Dict("summary" => sums, "mean" => mean, "actions" => acts, "planted" => planted))
println("HARVEST_PIECES_DONE")
