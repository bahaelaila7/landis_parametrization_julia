# Harvest prescriptions (CONV C34, C35; format conv-harvest-rx/3): the rules themselves. Nothing here knows a Pan type: a stand is a NamedTuple
# of the rules' columns, so this file is tested alone (tools/rx_selftest.jl).
#
# Per owner class two ORDERED lists of rules, `harvest` (a clearcut) and `thinning` (thinning, partial and other cuts); a stand takes the FIRST
# rule it meets in EACH list (LANDIS-II Biomass Harvest's reading: a stand qualifies, then cohorts are removed, then it may be planted). A rule:
# conditions (ranges `over` < x <= `up_to`, planted yes / no, forest type and State in / not in), per kind of cutting the per cent of such stands
# cut in a year, what a cutting of the kind removes (the share of the basal area of the trees of 5 in and more; from below, across, or from above).
# A list's yearly chances are multiplied by its factor of the stand's level IV ecoregion and by its factor of the stand's site class (the list's
# `areas`, as LANDIS-II's management areas; an area not in the table, or not known: 1). A class's planting step says what follows a clearcut.
# A class given as one list (`rules` in place of `sets`: a run's own hand-made class) is one list of every kind.

const RX_FORMAT = "conv-harvest-rx/3"
const RX_SETS = ("harvest", "thinning")
const RX_AREAS = ("l4", "site_class")
const RX_KINDS = ("clearcut", "thinning", "partial", "other cut")
const RX_OWNERS = ("family", "corporate", "timber investment", "state and local", "national forest", "other federal")
const RX_UNKNOWN = "unknown"            # CONV C34 am. 4: the class of a stand whose owner is not known (every owner together); a file of before it has none
const RX_PRIVATE = ("family", "corporate", "timber investment")      # what a plot recorded as private can be (FIADB tells no private class)
const RX_COLUMNS = ("stand_age", "ba", "qmd", "height", "softwood_share", "dstrb_years", "cut_years")
const RX_STEP = 5                    # the stand's age is read again every 5 years of a cycle: the rules were fitted on intervals of about that length

struct RxRule
  name::String
  ranges::Vector{Tuple{Symbol,Float64,Float64}}          # column, over (-Inf: no bound), up to (Inf: no bound)
  planted::Union{Nothing,Bool}
  type_in::Union{Nothing,Vector{String}}; type_not::Union{Nothing,Vector{String}}
  state_in::Union{Nothing,Vector{String}}; state_not::Union{Nothing,Vector{String}}
  rate::NTuple{4,Float64}                                # per cent of such stands cut in a year, by RX_KINDS
  share::NTuple{4,Float64}                               # the share of the basal area a cutting of the kind removes (NaN: not given)
  from::NTuple{4,String}                                 # below | across | above
  edited::Bool                                           # a number or a condition differs from the rule's fitted copy (or the rule has none)
end

struct RxPlanting
  share::Float64                                         # of the clearcut stands, planted
  species::Vector{Pair{Int,Float64}}                     # FIA species code => share of the planted stands
end

struct RxSet
  name::String                                           # harvest | thinning | all (a class given as one list)
  kinds::NTuple{4,Bool}                                  # the RX_KINDS this list cuts
  rules::Vector{RxRule}
  areas::Dict{String,Dict{String,Float64}}               # l4 | site_class => the area's code => the factor on this list's yearly chances
  edited::Bool                                           # a factor differs from the list's fitted copy
end

struct RxModel
  classes::Dict{String,Vector{RxSet}}                    # a class's lists, in the order of RX_SETS
  planting::Dict{String,Dict{String,RxPlanting}}         # class => "softwood before" | "hardwood before" => what follows a clearcut
  trees_per_acre::Float64; survival_percent::Float64
  none_years::Float64                                    # "no cutting / disturbance on record", as years
  about::Dict{String,Any}
end

"JSON (JSON3 objects or Dicts, Symbol or String keys) as plain Dicts with String keys and Vectors."
_rx_plain(x) = x isa AbstractDict ? Dict{String,Any}(String(k) => _rx_plain(v) for (k, v) in pairs(x)) : x isa AbstractVector ? Any[_rx_plain(v) for v in x] : x

_rx_num(x) = x === nothing ? NaN : Float64(x)
_rx_list(c, k) = haskey(c, k) && c[k] !== nothing ? String[String(v) for v in c[k]] : nothing

function _rx_rule(r::Dict{String,Any}, where::String; types=nothing)
  cond = get(r, "if", Dict{String,Any}()); cond === nothing && (cond = Dict{String,Any}())
  ranges = Tuple{Symbol,Float64,Float64}[]; planted = nothing; ft = Dict{String,Any}(); st = Dict{String,Any}()
  for (k, c) in cond
    if k == "planted"; planted = Bool(c)
    elseif k == "forest_type"; ft = c
    elseif k == "state"; st = c
    elseif k in RX_COLUMNS
      lo = get(c, "over", nothing); hi = get(c, "up_to", nothing)
      push!(ranges, (Symbol(k), lo === nothing ? -Inf : Float64(lo), hi === nothing ? Inf : Float64(hi)))
      ranges[end][2] < ranges[end][3] || error("$where: the condition on $k leaves no stand (over $(ranges[end][2]), up to $(ranges[end][3]))")
    else error("$where: '$k' is not a condition a rule can read ($(join(RX_COLUMNS, ", ")), planted, forest_type, state)")
    end
  end
  for (what, c) in (("forest_type", ft), ("state", st))
    isempty(c) && continue
    names = something(get(c, "in", nothing), get(c, "not_in", nothing), Any[])
    isempty(names) && error("$where: the condition on $what names nothing (in / not_in with one name at least)")
    if what == "forest_type" && types !== nothing
      for x in names; (String(x) in types || String(x) == "unknown") || error("$where: '$x' is not a forest-type group of the rules file"); end
    end
  end
  rates = get(r, "cut_a_year_pct", Dict{String,Any}()); rem = get(r, "removal", Dict{String,Any}())
  rate = ntuple(j -> Float64(something(get(rates, RX_KINDS[j], 0.0), 0.0)), 4)
  all(x -> 0 <= x <= 100, rate) || error("$where: a yearly rate is not between 0 and 100 per cent")
  one(j) = (m = get(rem, RX_KINDS[j], nothing); m === nothing ? (NaN, "across") : (_rx_num(get(m, "share_of_basal_area", nothing)), String(something(get(m, "from", "across"), "across"))))
  rm = ntuple(one, 4)
  for j in 1:4
    (isnan(rm[j][1]) || 0 <= rm[j][1] <= 1) || error("$where: the share removed by a $(RX_KINDS[j]) is not between 0 and 1")
    rm[j][2] in ("below", "across", "above") || error("$where: a $(RX_KINDS[j]) removes from '$(rm[j][2])': below, across or above")
    (j > 1 && rate[j] > 0 && isnan(rm[j][1])) && error("$where: $(RX_KINDS[j]) has a rate and no share to remove")
  end
  f = get(r, "fitted", nothing)
  same = f !== nothing && _rx_plain(get(f, "if", nothing)) == _rx_plain(cond) && all(j -> isapprox(Float64(something(get(get(f, "cut_a_year_pct", Dict()), RX_KINDS[j], 0.0), 0.0)), rate[j]; atol=1e-9), 1:4) &&
         all(1:4) do j
           m = get(get(f, "removal", Dict()), RX_KINDS[j], nothing)
           a = m === nothing ? NaN : _rx_num(get(m, "share_of_basal_area", nothing)); fr = m === nothing ? "across" : String(something(get(m, "from", "across"), "across"))
           (isnan(a) && isnan(rm[j][1]) || isapprox(a, rm[j][1]; atol=1e-9)) && fr == rm[j][2]
         end
  RxRule(String(get(r, "name", where)), ranges, planted, _rx_list(ft, "in"), _rx_list(ft, "not_in"), _rx_list(st, "in"), _rx_list(st, "not_in"),
         rate, ntuple(j -> rm[j][1], 4), ntuple(j -> rm[j][2], 4), !same)
end

"""
The rules of a file's content `j` (format conv-harvest-rx/3). `classes`: a run's own owner classes (lists and planting, as the file's
`owner_classes`) in place of the file's: the page's edited rules. A class the run does not give keeps the file's.
"""
function _rx_sets(c::Dict{String,Any}, o::String; types=nothing)
  areas(st) = Dict{String,Dict{String,Float64}}(String(a) => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in t) for (a, t) in something(get(st, "areas", nothing), Dict{String,Any}()))
  if !haskey(c, "sets")                                  # one list of every kind
    return RxSet[RxSet("all", (true, true, true, true), RxRule[_rx_rule(r, "$o, rule $i"; types=types) for (i, r) in enumerate(get(c, "rules", Any[]))], areas(c), false)]
  end
  out = RxSet[]
  for sn in keys(c["sets"]); sn in RX_SETS || error("harvest prescriptions: $o has a list '$sn' ($(join(RX_SETS, ", ")))"); end
  for sn in RX_SETS
    st = get(c["sets"], sn, nothing); st === nothing && continue
    kinds = ntuple(j -> RX_KINDS[j] in String.(get(st, "kinds", Any[])), 4); any(kinds) || error("harvest prescriptions: $o, the list $sn cuts no kind")
    rules = RxRule[_rx_rule(r, "$o, $sn, rule $i"; types=types) for (i, r) in enumerate(get(st, "rules", Any[]))]
    for r in rules, j in 1:4; (kinds[j] || r.rate[j] == 0) || error("harvest prescriptions: $o, rule $(r.name) of the list $sn has a rate for $(RX_KINDS[j]), a kind of another list"); end
    ar = areas(st)
    for (a, t) in ar
      a in RX_AREAS || error("harvest prescriptions: $o, $sn: '$a' is not an area a list can have a factor by ($(join(RX_AREAS, ", ")))")
      all(v -> isfinite(v) && v >= 0, values(t)) || error("harvest prescriptions: $o, $sn: a factor by $a is not a number of 0 or more")
    end
    f = get(get(st, "fitted", Dict{String,Any}()), "areas", nothing)
    same = f !== nothing && Set(keys(f)) == Set(keys(ar)) && all(a -> Set(keys(f[a])) == Set(keys(ar[a])) && all(k -> isapprox(Float64(f[a][k]), ar[a][k]; atol=1e-9), keys(ar[a])), keys(ar))
    push!(out, RxSet(sn, kinds, rules, ar, !same && !(f === nothing && isempty(ar))))
  end
  for j in 1:4; count(s -> s.kinds[j], out) <= 1 || error("harvest prescriptions: $o has two lists that cut $(RX_KINDS[j])"); end
  out
end

_rx_names(c) = haskey(c, "sets") ? String[String(get(r, "name", "")) for sn in RX_SETS if haskey(c["sets"], sn) for r in get(c["sets"][sn], "rules", Any[])] : String[String(get(r, "name", "")) for r in get(c, "rules", Any[])]

function rx_parse(j; classes=nothing)
  j = _rx_plain(j); String(get(j, "format", "")) == RX_FORMAT || error("harvest prescriptions: format '$(get(j, "format", ""))' is not $RX_FORMAT")
  oc = copy(j["owner_classes"]); given = String[]; changed = Dict{String,Vector{String}}()
  if classes !== nothing
    for (o, c) in _rx_plain(classes)
      (o in RX_OWNERS || o == RX_UNKNOWN) || error("harvest prescriptions: '$o' is not an owner class ($(join(RX_OWNERS, ", ")), $RX_UNKNOWN)")
      # what the run's class changes beside the rules' own numbers (those show in each rule's `edited`): the list itself and the planting step
      f = get(oc, o, Dict{String,Any}()); what = String[]
      _rx_names(c) == _rx_names(f) || push!(what, "the order or the number of the rules")
      plan(x) = Dict(String(k) => (v === nothing ? nothing : (Float64(v["share_planted"]), Dict(String(a) => Float64(b) for (a, b) in get(v, "species", Dict{String,Any}())))) for (k, v) in something(get(x, "planting", nothing), Dict{String,Any}()) if k != "all")
      plan(c) == plan(f) || push!(what, "the planting step")
      isempty(what) || (changed[o] = what)
      oc[o] = c; push!(given, o)
    end
  end
  cls = Dict{String,Vector{RxSet}}(); pl = Dict{String,Dict{String,RxPlanting}}()
  types = haskey(j, "forest_types") ? Set(String.(j["forest_types"])) : nothing          # the forest-type groups the rules were fitted with: a name outside them would never match
  for (o, c) in oc
    sets = _rx_sets(c, o; types=types)
    allunique(r.name for st in sets for r in st.rules) || error("harvest prescriptions: two rules of $o have the same name (the log counts by name)")
    cls[o] = sets; pl[o] = Dict{String,RxPlanting}()
    for (before, p) in something(get(c, "planting", nothing), Dict{String,Any}())
      (p === nothing || before == "all") && continue
      sh = Float64(p["share_planted"]); 0 <= sh <= 1 || error("harvest prescriptions: $o, planted share after a clearcut ($before) is not between 0 and 1")
      sp = Pair{Int,Float64}[parse(Int, String(k)) => Float64(v) for (k, v) in get(p, "species", Dict{String,Any}()) if parse(Int, String(k)) > 0 && Float64(v) > 0]
      pl[o][before] = RxPlanting(sh, sort(sp; by=x -> (-x.second, x.first)))
    end
  end
  d = get(j, "planting_defaults", Dict{String,Any}()); nn = [Float64(v["none_on_record"]) for (_, v) in get(j, "columns", Dict{String,Any}()) if haskey(v, "none_on_record")]
  med = get(j, "years_on_record_without_a_year", Dict{String,Any}())
  RxModel(cls, pl, Float64(get(d, "trees_per_acre", 600)), Float64(get(d, "survival_percent", 80)), isempty(nn) ? 99.0 : nn[1],
          Dict{String,Any}("format" => RX_FORMAT, "region" => String(get(j, "region", "")), "rules" => Dict(o => sum(length(st.rules) for st in ss; init=0) for (o, ss) in cls),
                           "edited" => Dict(o => String[r.name for st in ss for r in st.rules if r.edited] for (o, ss) in cls if any(st -> any(r -> r.edited, st.rules), ss)),
                           "edited_factors" => Dict(o => String[st.name for st in ss if st.edited] for (o, ss) in cls if any(st -> st.edited, ss)), "classes_given_by_the_run" => given, "changed" => changed,
                           "grid" => Dict{String,Float64}(String(k) => Float64(v["grid"]) for (k, v) in get(j, "columns", Dict{String,Any}()) if haskey(v, "grid")),
                           "owner_raster" => get(j, "owner_raster", nothing), "years_without_a_year" => Dict{String,Any}(String(k) => Float64(v) for (k, v) in med)))
end

"Does the stand `x` (a NamedTuple: the RX_COLUMNS, planted, forest_type, state) meet the rule's conditions? A value that is not a number meets no range."
function rx_meets(r::RxRule, x)
  for (f, lo, hi) in r.ranges
    v = Float64(getproperty(x, f)); (v > lo && v <= hi) || return false
  end
  (r.planted === nothing || r.planted == x.planted) || return false
  (r.type_in === nothing || x.forest_type in r.type_in) || return false
  (r.type_not === nothing || !(x.forest_type in r.type_not)) || return false
  (r.state_in === nothing || x.state in r.state_in) || return false
  (r.state_not === nothing || !(x.state in r.state_not)) || return false
  true
end

"The first rule of the list the stand meets: its place, 0 where none (a list whose last rule has no conditions leaves none)."
function rx_match(rules::Vector{RxRule}, x)
  for (i, r) in enumerate(rules); rx_meets(r, x) && return i; end
  0
end

"""
A stand's chance of each kind of cutting over a cycle of `period` years, as summed yearly rates (a stand is cut in the cycle with probability
1 - exp(-sum)): the rule is read at the cycle's start and again every RX_STEP years with the stand older by that much (and its last cutting and
disturbance older); the other measures are the cycle's start's. -> (H by kind, the rule at the start)
"""
function rx_period(rules::Vector{RxRule}, x, period::Int, mult::Float64, none_years::Float64)
  st = rx_steps(rules, x, period, mult, none_years); H = zeros(4)
  for (_, h) in st, j in 1:4; H[j] += h[j]; end
  (H[1], H[2], H[3], H[4]), (isempty(st) ? 0 : st[1][1])
end

"The steps of a cycle (every RX_STEP years, the stand older by the step): the rule the stand meets there (0 = none) and that step's summed yearly rates by kind."
function rx_steps(rules::Vector{RxRule}, x, period::Int, mult::Float64, none_years::Float64)
  out = Tuple{Int,NTuple{4,Float64}}[]
  for s in 0:RX_STEP:(period - 1)
    older(v) = v >= none_years ? v : min(v + s, none_years - 1)
    xs = merge(x, (stand_age=x.stand_age + s, cut_years=older(x.cut_years), dstrb_years=older(x.dstrb_years)))
    i = rx_match(rules, xs); yrs = min(RX_STEP, period - s)
    push!(out, (i, i > 0 ? ntuple(j -> mult * rules[i].rate[j] / 100 * yrs, 4) : (0.0, 0.0, 0.0, 0.0)))
  end
  out
end

"""
The steps of a cycle for a class's lists: per step the rule the stand meets in each list (0 = none) and that step's summed yearly rates by kind
(a kind's rate is that of the rule of the list that cuts it, times the list's factor `fac`: rx_factors).
"""
function rx_steps(sets::Vector{RxSet}, x, period::Int, mult::Float64, none_years::Float64, fac::Vector{Float64}=ones(length(sets)))
  out = Tuple{Vector{Int},NTuple{4,Float64}}[]
  for s in 0:RX_STEP:(period - 1)
    older(v) = v >= none_years ? v : min(v + s, none_years - 1)
    xs = merge(x, (stand_age=x.stand_age + s, cut_years=older(x.cut_years), dstrb_years=older(x.dstrb_years)))
    idx = Int[rx_match(st.rules, xs) for st in sets]; yrs = min(RX_STEP, period - s)
    push!(out, (idx, ntuple(j -> sum((st.kinds[j] && idx[a] > 0) ? fac[a] * mult * st.rules[idx[a]].rate[j] / 100 * yrs : 0.0 for (a, st) in enumerate(sets); init=0.0), 4)))
  end
  out
end

"A list's factor for a stand: the product of its factors of the stand's areas (`areas`: l4 => the code, site_class => the code; an area not in the list's table, or not known: 1), per list."
rx_factors(sets::Vector{RxSet}, areas) = Float64[prod(get(t, String(get(areas, a, "")), 1.0) for (a, t) in st.areas; init=1.0) for st in sets]

"The rule that gives a stand its cutting of kind `j`: that of the list that cuts the kind (`idx`: the rule the stand meets in each list); nothing where it meets none there."
function rx_kind_rule(sets::Vector{RxSet}, idx::Vector{Int}, j::Int)
  for (a, st) in enumerate(sets); (st.kinds[j] && idx[a] > 0) && return st.rules[idx[a]]; end
  nothing
end

"A stand's values on the grid the rules were fitted on (the file's `columns`: stand age and years to 1, diameter to 0.1, ...), so that a rule's bound means in a run what it meant in the fit: an age of 22.3 is 22, not over 22."
function rx_snap(x, grid::Dict{String,Float64})
  f(k, v) = (v isa Real && isfinite(v) && haskey(grid, k) && grid[k] > 0) ? round(v / grid[k]) * grid[k] : v
  merge(x, NamedTuple{Tuple(Symbol.(RX_COLUMNS))}(Tuple(f(k, getproperty(x, Symbol(k))) for k in RX_COLUMNS)))
end

"One draw over a cycle's steps: (0, 0) = not cut, else (the step, the kind's place in RX_KINDS). `H`: per step the rates by kind. A cutting falls in a step and a kind in proportion to their rates."
function rx_draw_step(H::Vector{NTuple{4,Float64}}, u1::Float64, u2::Float64)
  total = sum(sum, H; init=0.0); (total > 0 && u1 < -expm1(-total)) || return (0, 0)
  z = u2 * total; acc = 0.0; last = (0, 0)
  for (s, h) in enumerate(H), j in 1:4
    h[j] > 0 || continue
    acc += h[j]; last = (s, j); z < acc && return (s, j)
  end
  last
end

"One draw: 0 (not cut in the cycle) or the kind's place in RX_KINDS. `u1`, `u2`: two uniform numbers."
function rx_draw(H::NTuple{4,Float64}, u1::Float64, u2::Float64)
  total = sum(H); (total > 0 && u1 < -expm1(-total)) || return 0
  z = u2 * total; acc = 0.0
  for j in 1:4; acc += H[j]; z < acc && return j; end
  4
end

"What follows a clearcut: \"\" (left to seed in) or the FIA species code planted, by the class's planting step. `known`: the codes the engine can plant."
function rx_planting(m::RxModel, owner::AbstractString, softwood_before::Bool, u1::Float64, u2::Float64, known)
  p = get(get(m.planting, owner, Dict{String,RxPlanting}()), softwood_before ? "softwood before" : "hardwood before", nothing)
  (p === nothing || u1 >= p.share) && return 0
  sp = [s for s in p.species if s.first in known]; isempty(sp) && return -1            # planted, but none of the species is in the engine's roster
  z = u2 * sum(s.second for s in sp); acc = 0.0
  for s in sp; acc += s.second; z < acc && return s.first; end
  sp[end].first
end
