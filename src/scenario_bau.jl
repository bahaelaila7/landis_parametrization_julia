# "Business as usual" harvest: stands are cut at the yearly rates of CONV's survival model.
#
# The model comes as one file. Georgia and Florida (conv/DECISIONS.md, C42): data/bau_harvest_gafl.json, a copy of conv/results/survival_sim_gafl.json
# (tools/export_survival_joint.py): four kinds of cutting (clearcut, thinning, partial, other cut) fitted together, the leading species group among
# the inputs; which trees a cutting takes is the prescriptions' table of the stand's owner class (as scenario_rx.jl), how much one of ten equally
# likely shares. A run with a stand outside those two States takes the former file of the eight States, data/bau_harvest_r4.json (C18; three kinds;
# thinning from below, other cutting from above). `PAN_BAU_MODEL` names another file for every run.
# For each kind of cutting a file gives the log yearly rate of a stand as a sum of tables:
#     level + age(stand age) + curves(basal area, the trees' diameter, height, softwood share) + lines(site class)
#           + classes(forest type group, planted, cut before, disturbed before, owner, reserved) + field(place) + year
# and, from the same inventory intervals, how much a cutting removes (deciles of the share of the basal area of the trees of
# 5 inches and more) and what follows a clearcut (the share planted, and the species).
#
# Plan action (docs/scenario_engine.md §3b):
#   {"kind":"bau_harvest", "owner":"private|national forest|other federal|state and local|recorded|map" (map: each plot's own `owner`, given by the caller from an ownership map; "federal_class" names its federal land), "reserved":false|true|"recorded",
#    "level":"recent|long_run", "multiplier":1.0, "year_effects":"level|calendar", "replicates":1, "diagnostics":false}
# At the start of every cycle each unit is cut with probability 1 - exp(-H), H = the kinds' yearly rates summed over the
# cycle's years (age moving on, the rest as at the start); the kind is drawn in proportion to its share of H.

import JSON3

const BAU_KINDS = ("clearcut", "thinning", "other cutting")                 # the eight States' file
const BAU_KINDS2 = ("clearcut", "thinning", "partial", "other cut")        # Georgia and Florida: the prescriptions' kinds
const BAU_OWNERS = ("private", "national forest", "other federal", "state and local")

struct BauCurve
  x::Vector{Float64}; y::Vector{Float64}; missing_value::Float64
end

struct BauKind
  level::Float64
  age::BauCurve
  curves::Dict{String,BauCurve}
  lines::Dict{String,NTuple{4,Float64}}          # mean, sd, slope, value when missing
  classes::Dict{String,Dict{String,Float64}}
  lat0::Float64; lon0::Float64; half_x::Float64; half_y::Float64; weight::Matrix{Float64}     # the field: a sum of products of sines over a box (km), weight[i, j]
  year_first::Int; year_effect::Vector{Float64}; year_recent::Float64; year_long_run::Float64
end

struct BauTake                                   # how a kind of cutting is done by one owner class: ten equally likely shares of the basal area (trees of 5 in and more), and the table of which trees
  shares::Vector{Float64}; take::Matrix{Float64}
end

struct BauModel
  order::Vector{String}                          # the kinds, in the order of the draw; the first is the clearcut
  kinds::Dict{String,BauKind}
  takes::Dict{String,Dict{String,BauTake}}       # owner class => kind => how (empty: the eight States' file); "unknown": every owner together
  edges::Vector{Float64}                         # the tables' size classes, lower edges, in
  removal::Dict{String,Vector{Float64}}          # per kind: ten shares of the basal area (trees of 5 in and more) a cutting removes
  planted_share::Dict{String,Float64}            # "private|public, softwood|hardwood" -> share of clearcut stands planted
  species_by_cell::Dict{String,String}           # "floor(lat),floor(lon)" -> the species planted there
  species_region::String
  forest_type_of_planted::Dict{String,String}
  trees_per_acre::Float64; survival_percent::Float64
  about::Dict{String,Any}                        # made, records, plots, fitted_on, bars
  tests::Vector{Any}
end

_bau_curve(t) = BauCurve(Float64.(collect(t["x"])), Float64.(collect(t["y"])), Float64(t["missing"]))

function load_bau_model(path::AbstractString)
  isfile(path) || error("the business-as-usual harvest model is not at $path (PAN_BAU_MODEL; made by conv/tools/export_survival.py)")
  j = JSON3.read(read(path, String))
  fmt = String(j["format"]); fmt in ("conv-survival-sim/1", "conv-survival-sim/2") || error("$path: format $fmt is not conv-survival-sim/1 or /2")
  order = String[(fmt == "conv-survival-sim/1" ? BAU_KINDS : BAU_KINDS2)...]
  kinds = Dict{String,BauKind}()
  for (name, t) in pairs(j["kinds"])
    f = t["field"]; n = length(f["weight"])
    weight = Matrix{Float64}(undef, n, n)
    for (a, row) in enumerate(f["weight"]), (b, v) in enumerate(row); weight[a, b] = Float64(v); end
    y = t["years"]
    kinds[String(name)] = BauKind(Float64(t["level"]), _bau_curve(t["age"]),
      Dict(String(c) => _bau_curve(v) for (c, v) in pairs(t["curves"])),
      Dict(String(c) => (Float64(v["mean"]), Float64(v["sd"]), Float64(v["slope"]), Float64(v["missing"])) for (c, v) in pairs(t["lines"])),
      Dict(String(c) => Dict(String(l) => Float64(x) for (l, x) in pairs(v)) for (c, v) in pairs(t["classes"])),
      Float64(f["lat0"]), Float64(f["lon0"]), Float64(f["half_x"]), Float64(f["half_y"]), weight, Int(y["first"]), Float64.(collect(y["effect"])), Float64(y["recent"]), Float64(y["long_run"]))
  end
  Set(keys(kinds)) == Set(order) || error("$path: the kinds $(collect(keys(kinds))) are not $(order)")
  takes = Dict{String,Dict{String,BauTake}}(); edges = Float64[]; deciles = Dict{String,Vector{Float64}}()
  if fmt == "conv-survival-sim/1"
    deciles = Dict(String(k) => Float64.(collect(v["deciles"])) for (k, v) in pairs(j["removal"]))
  else
    edges = Float64.(collect(j["removal"]["lower_edges_in"])); g = j["leading_groups"]
    (Tuple(String.(collect(g["order"]))) == BAU_GROUPS && Dict(parse(Int, String(k)) => String(v) for (k, v) in pairs(g["codes"])) == BAU_GROUP_OF && Int.(collect(g["oaks"])) == [BAU_OAKS[1], BAU_OAKS[2]] && String(g["none"]) == "none") ||
      error("$path: the species groups are not the engine's")
    for (o, ks) in pairs(j["removal"]["classes"])
      takes[String(o)] = Dict(String(k) => (sh = Float64.(collect(v["shares"])); all(x -> 0 <= x <= 1, sh) && !isempty(sh) || error("$path: $o, $k: a share taken is not between 0 and 1");
                                            BauTake(sh, _rx_take(Dict{String,Any}("take" => Dict{String,Any}(String(p) => collect(w) for (p, w) in pairs(v["take"]))), "$path: $o, $k", length(edges)))) for (k, v) in pairs(ks))
    end
    all(k -> haskey(get(takes, "unknown", Dict{String,BauTake}()), k), order[2:end]) || error("$path: no shares and tables for every owner together")
  end
  ac = j["after_clearcut"]
  BauModel(order, kinds, takes, edges, deciles,
    Dict(String(k) => Float64(v["share"]) for (k, v) in pairs(ac["planted_share"])),
    Dict(String(k) => String(v) for (k, v) in pairs(ac["species_by_cell"])), String(ac["species_region"]),
    Dict(String(k) => String(v) for (k, v) in pairs(ac["forest_type_of_planted"])),
    Float64(ac["trees_per_acre"]), Float64(ac["survival_percent"]),
    Dict{String,Any}("made" => String(j["made"]), "records" => String(j["records"]), "plots" => String(j["plots"]),
                     "intervals" => Int(j["fitted_on"]["intervals"]), "states" => String.(collect(j["fitted_on"]["states"])),
                     "bars" => Dict(String(k) => Bool(v) for (k, v) in pairs(j["bars"])), "kinds" => order,
                     "held_out" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in pairs(get(j, "held_out_expected_over_recorded", Dict{String,Float64}())))),
    collect(j["tests"]))
end

const BAU_R4 = normpath(joinpath(@__DIR__, "..", "data", "bau_harvest_r4.json"))
const BAU_GAFL = normpath(joinpath(@__DIR__, "..", "data", "bau_harvest_gafl.json"))
include_dependency(normpath(joinpath(@__DIR__, "..", "data", "gafl_outline.json")))
const BAU_OUTLINE = [[(Float64(p[1]), Float64(p[2])) for p in r] for r in JSON3.read(read(normpath(joinpath(@__DIR__, "..", "data", "gafl_outline.json")), String))["rings"]]      # Georgia and Florida (tools/make_gafl_outline.py): rings of (lon, lat)
"Inside a ring: an odd number of its sides lie to the right of the point."
_bau_inside(r, lon, lat) = (c = false; for i in eachindex(r); (x1, y1), (x2, y2) = r[i], r[i == lastindex(r) ? firstindex(r) : i + 1]; ((y1 > lat) != (y2 > lat)) && lon < x1 + (lat - y1) / (y2 - y1) * (x2 - x1) && (c = !c); end; c)
bau_covered(lat, lon) = isnan(lat) || isnan(lon) || any(r -> _bau_inside(r, lon, lat), BAU_OUTLINE)

"The model file of a run: the one named by PAN_BAU_MODEL; else Georgia and Florida's where every unit lies there (a unit without a place counts as there), else the eight States'."
function bau_model_path(units=nothing)
  haskey(ENV, "PAN_BAU_MODEL") && return ENV["PAN_BAU_MODEL"]
  (isfile(BAU_GAFL) && (units === nothing || all(b -> bau_covered(b.lat, b.lon), units))) ? BAU_GAFL : BAU_R4
end
function bau_model(scen::ScenarioConfig, units=nothing)
  p = bau_model_path(units); isfile(p) || load_bau_model(p); stamp = (p, mtime(p), filesize(p))
  lock(scen.cache.lock) do
    d = scen.cache.bau_model; d === nothing && (d = scen.cache.bau_model = Dict{Any,BauModel}())
    get!(() -> load_bau_model(p), d, stamp)
  end
end

"What a run says of the model it used."
function bau_said(m::BauModel)
  base = "business-as-usual harvest is experimental: stands are cut at random at the rates of a survival model fitted to FIA remeasurements ($(m.about["intervals"]) intervals, $(join(m.about["states"], " ")))"
  if isempty(m.takes)
    v = bau_verified(m)
    return base * "; the model of the eight States, as a stand of this run lies outside Georgia and Florida or the run names it" * (isempty(v) ? "" : "; " * v)
  end
  h = m.about["held_out"]; r(k) = haskey(h, k) ? string(round(h[k]; digits=2)) : "?"
  base * "; on held-out plots it expects $(r("any cutting, shared held-out plots")) cuttings for each one recorded, on the years after 2017 $(r("any cutting, forward in time")) (thinnings $(r("thinning, forward in time"))): too many"
end

"What tools/bau_verify.jl found for this model file (results/bau_verify.json), in a few words; \"\" when it was not run for this file."
function bau_verified(m::BauModel)
  path = normpath(joinpath(@__DIR__, "..", "results", "bau_verify.json"))
  isfile(path) || return ""
  v = JSON3.read(read(path, String))
  (String(v.model.made) == m.about["made"] && Int(v.model.intervals) == m.about["intervals"]) || return ""
  said = String[]
  for r in v.B3.readings
    r.low === nothing && continue
    push!(said, "$(r.what) $(round(Float64(r.ratio); digits=2))" * (Float64(r.low) <= Float64(r.ratio) <= Float64(r.high) ? "" : " (outside $(r.low) to $(r.high))"))
  end
  "against the inventory over $(round(Float64(v.B3.mean_years); digits=0)) years on $(v.B3.plots) plots, simulated over recorded: " * join(said, ", ")
end

# ---- the rate from the tables

function _bau_interp(xs::Vector{Float64}, ys::Vector{Float64}, x::Float64)      # linear, held flat beyond the ends (numpy.interp)
  x <= xs[1] && return ys[1]
  x >= xs[end] && return ys[end]
  i = searchsortedlast(xs, x); t = (x - xs[i]) / (xs[i + 1] - xs[i])
  ys[i] + t * (ys[i + 1] - ys[i])
end
_bau_along(c::BauCurve, x::Float64) = isnan(x) ? c.missing_value : _bau_interp(c.x, c.y, x)
_bau_level(v) = v isa Bool ? (v ? "True" : "False") : String(v)

function _bau_field(k::BauKind, lat::Float64, lon::Float64)
  (isnan(lat) || isnan(lon)) && return 0.0
  x = clamp(6371.0 * deg2rad(lon - k.lon0) * cos(deg2rad(k.lat0)), -k.half_x, k.half_x)       # km from the middle of the box; beyond the box the field is held at its edge value (zero)
  y = clamp(6371.0 * deg2rad(lat - k.lat0), -k.half_y, k.half_y)
  n = size(k.weight, 1); v = 0.0
  for i in 1:n
    sx = sin(i * pi / 2 * (x / k.half_x + 1))
    for j in 1:n; v += k.weight[i, j] * sx * sin(j * pi / 2 * (y / k.half_y + 1)); end
  end
  v
end

"The part of a stand's log yearly rate that does not move within a cycle. `x`: column => value (numbers Float64 with NaN for missing; classes Bool or String; lat, lon)."
function bau_static(k::BauKind, x::AbstractDict)
  v = k.level
  for (c, t) in k.curves; v += _bau_along(t, Float64(x[c])); end
  for (c, (mean, sd, slope, miss)) in k.lines
    z = Float64(x[c]); v += isnan(z) ? miss : slope * (z - mean) / sd
  end
  for (c, t) in k.classes; v += get(t, _bau_level(x[c]), 0.0); end
  v + _bau_field(k, Float64(x["lat"]), Float64(x["lon"]))
end

"The year's part: a fitted calendar year's effect; before the fitted years the first one's; after them (or when `year` is nothing) the level asked for."
function bau_year(k::BauKind, year::Union{Nothing,Int}, level::AbstractString, logmult::Float64)
  last = k.year_first + length(k.year_effect) - 1
  (year === nothing || year > last) && return (level == "long_run" ? k.year_long_run : k.year_recent) + logmult
  k.year_effect[max(year, k.year_first) - k.year_first + 1] + logmult
end

bau_log_rate(k::BauKind, x::AbstractDict, age::Float64, year::Int) = bau_static(k, x) + _bau_along(k.age, age) + bau_year(k, year, "recent", 0.0)

"B1 of conv/DECISIONS.md C18: the file's test rows give the yearly rates the file says. -> the largest difference of the log rates."
function bau_selftest(m::BauModel)
  worst = 0.0
  for t in m.tests
    x = Dict{String,Any}()
    for (c, v) in pairs(t)
      c = String(c); (c == "log_rate" || c == "age" || c == "year") && continue
      x[c] = v === nothing ? NaN : v isa Bool ? v : v isa Number ? Float64(v) : String(v)
    end
    age = t["age"] === nothing ? NaN : Float64(t["age"])
    for kind in m.order
      worst = max(worst, abs(bau_log_rate(m.kinds[kind], x, age, Int(t["year"])) - Float64(t["log_rate"][kind])))
    end
  end
  worst
end

# ---- what the simulator knows of a unit

const BAU_GROUPS = ("loblolly pine", "slash pine", "longleaf pine", "other softwood", "oak", "sweetgum", "other hardwood")      # as conv/python/harvest_rx.py GROUPS; a tie goes to the first
const BAU_GROUP_OF = Dict(131 => "loblolly pine", 111 => "slash pine", 121 => "longleaf pine", 611 => "sweetgum")
const BAU_OAKS = (800, 899)
"The oaks among the cohort engines' lumps: FIA's species groups 25 to 28 (`_GRP_28_LST`, ...). Oaks inside a wider lump (`_H_...`) cannot be told: other hardwood."
bau_group_sym(code::Integer, soft::Bool, sym::AbstractString) = (m = match(r"^_GRP_(\d+)", sym); m !== nothing && 25 <= parse(Int, m[1]) <= 28 ? "oak" : bau_group(code, soft))

"A species' group: `code` its FIA code (0 or less: a lump of species, known only as softwood or hardwood)."
bau_group(code::Integer, soft::Bool) = haskey(BAU_GROUP_OF, code) ? BAU_GROUP_OF[code] : soft ? "other softwood" : BAU_OAKS[1] <= code <= BAU_OAKS[2] ? "oak" : "other hardwood"

"The leading species group of the trees of 5 in and more: `w` their basal area (any one unit), `h` heights [ft], `ba` the stand's basal area [ft2/ac]. -> its name, its share of `w`, that share of `ba`, its height weighted by `w`; no such tree: \"none\" and zeros."
function bau_leading(groups::Vector{String}, w::Vector{Float64}, h::Vector{Float64}, ba::Float64)
  tot = sum(w; init=0.0); tot > 0 || return (leading="none", leading_share=0.0, leading_ba=0.0, leading_height=0.0)
  by = [sum(w[k] for k in eachindex(w) if groups[k] == g; init=0.0) for g in BAU_GROUPS]; a = argmax(round.(by ./ tot; digits=12)); s = by[a] / tot
  (leading=BAU_GROUPS[a], leading_share=s, leading_ba=s * ba, leading_height=sum(w[k] * h[k] for k in eachindex(w) if groups[k] == BAU_GROUPS[a]) / by[a])
end

_bau_soft(ps::ParamSet, sym::AbstractString) =
  startswith(sym, "_GRP_") ? (something(tryparse(Int, split(sym, '_')[3]), 99) <= 24) : _gen_grp(ps.scen, sym) == "S"

"""What the Georgia and Florida file's fit read of a stand's trees of 1 inch and more (conv, the notebook's definitions; the eight States' file reads those of 5 inches and more): the quadratic mean
diameter by trees per acre (in), the height 80 % of their basal area lies at or below (ft), the softwoods' share of it. `A`: (trees per area, diameter cm, height m, softwood) of each cohort."""
function bau_all_trees(A::Vector{Tuple{Float64,Float64,Float64,Bool}})
  isempty(A) && return (all_dia=NaN, all_height=NaN, all_softwood=NaN)
  w = [a[1] * a[2]^2 for a in A]; tot = sum(w); o = sortperm([a[3] for a in A]); cum = cumsum(w[o]) ./ tot
  (all_dia=sqrt(tot / sum(a[1] for a in A)) / 2.54, all_height=A[o[something(findfirst(>=(0.8 - 1e-12), cum), length(o))]][3] * 3.280839895, all_softwood=sum((w[k] for k in eachindex(A) if A[k][4]); init=0.0) / tot)
end

"From a unit's cohorts, with the inventory's definitions: basal area (ft²/ac, all trees); of the trees of 5 inches and more the quadratic mean diameter (in), the height 80 % of them are below (ft), the softwoods' share of basal area; and the basal-area-weighted mean age of all cohorts."
function _bau_state(ps::ParamSet, sites)
  ns = length(sites); ba = 0.0; aw = 0.0; A = Tuple{Float64,Float64,Float64,Bool}[]
  T = Float64[]; D = Float64[]; Hh = Float64[]; S = Bool[]; G = String[]
  for s in sites, k in 1:Int(s.live)
    t, dq, h = _cohort_struct(ps, s, k); t > 0 || continue
    b = pi / 4 * (dq / 100)^2 * t / ns; ba += b; aw += b * Float64(s.c_age[k])
    if dq >= 12.7
      push!(T, t / ns); push!(D, dq); push!(Hh, h)
      sym = String(ps.params.SPECIES_LIST[_gsp(ps, s.eco_id, s.c_species[k])]); push!(S, _bau_soft(ps, sym)); push!(G, bau_group_sym(get(ps.spcd, sym, 0), S[end], sym))
    end
    dq >= 2.54 && (push!(A, (t / ns, dq, h, _bau_soft(ps, String(ps.params.SPECIES_LIST[_gsp(ps, s.eco_id, s.c_species[k])])))))
  end
  mean_age = ba > 0 ? aw / ba : NaN
  isempty(T) && return (ba=ba * SC_M2HA_TO_FT2AC, tree_dia=NaN, tree_height=NaN, softwood_share=NaN, big_ba=0.0, mean_age=mean_age, bau_all_trees(A)..., bau_leading(G, T, Hh, 0.0)...)
  w = T .* D .^ 2; order = sortperm(Hh); cum = cumsum(T[order]) ./ sum(T)
  h80 = Hh[order[something(findfirst(>=(0.8 - 1e-12), cum), length(order))]]
  (ba=ba * SC_M2HA_TO_FT2AC, tree_dia=sqrt(sum(w) / sum(T)) / 2.54, tree_height=h80 * 3.280839895, softwood_share=sum(w[S]) / sum(w),
   big_ba=sum(pi / 4 .* (D ./ 100) .^ 2 .* T) * SC_M2HA_TO_FT2AC, mean_age=mean_age, bau_all_trees(A)..., bau_leading(G, w, Hh .* 3.280839895, ba * SC_M2HA_TO_FT2AC)...)
end

"The crew's record of the visit a unit's vegetation comes from: its largest forested condition (ties: the lowest CONDID). cn => (stand_age, planted, forest_type, cut_before, disturbed_before, owner, reserved)."
function bau_records(scen::ScenarioConfig, cns::Vector{String})
  out = Dict{String,Any}()
  (isempty(cns) || !isfile(scen.fia_db)) && return out
  db = DuckDB.DB(); con = DuckDB.DBInterface.connect(db)
  DuckDB.execute(con, "ATTACH '$(PanCore.sql_quote_path(scen.fia_db))' AS src (READ_ONLY)")
  try
    DuckDB.register_data_frame(con, DataFrame(cn=unique(cns)), "req_cns")
    df = DataFrame(DuckDB.DBInterface.execute(con, """
      WITH req AS (SELECT p.CN cn, p.STATECD s, p.UNITCD u, p.COUNTYCD c, p.PLOT p, p.INVYR y, p.LAT lat, p.LON lon FROM src.PLOT p JOIN req_cns r ON p.CN = r.cn),
           cd AS (SELECT q.cn, q.lat, q.lon, co.CONDID condid, co.CONDPROP_UNADJ w, co.STDAGE stdage, co.STDORGCD org, co.OWNGRPCD own, co.RESERVCD res, co.FORTYPCD ft,
                         coalesce(10 IN (co.TRTCD1, co.TRTCD2, co.TRTCD3), false) cutb, coalesce(co.DSTRBCD1, 0) > 0 dist
                  FROM req q JOIN src.COND co ON (co.STATECD, co.UNITCD, co.COUNTYCD, co.PLOT, co.INVYR) = (q.s, q.u, q.c, q.p, q.y)
                  WHERE co.COND_STATUS_CD = 1),
           rk AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY cn ORDER BY w DESC, condid) rn FROM cd)
      SELECT rk.cn, rk.lat, rk.lon, rk.stdage, rk.org, rk.own, rk.res, rk.cutb, rk.dist, coalesce(g.MEANING, 'unknown') ftype
      FROM rk LEFT JOIN src.REF_FOREST_TYPE t ON t.VALUE = rk.ft LEFT JOIN src.REF_FOREST_TYPE_GROUP g ON g.VALUE = t.TYPGRPCD
      WHERE rk.rn = 1"""))
    for r in eachrow(df)
      own = ismissing(r.own) ? 0 : Int(r.own)
      out[String(r.cn)] = (stand_age=ismissing(r.stdage) ? NaN : Float64(r.stdage), planted=!ismissing(r.org) && Int(r.org) == 1, forest_type=String(r.ftype),
        cut_before=Bool(r.cutb), disturbed_before=Bool(r.dist),
        owner=own == 10 ? "national forest" : own == 20 ? "other federal" : own == 30 ? "state and local" : own == 40 ? "private" : "unknown",
        reserved=!ismissing(r.res) && Int(r.res) == 1, lat=ismissing(r.lat) ? NaN : Float64(r.lat), lon=ismissing(r.lon) ? NaN : Float64(r.lon))
    end
  finally
    DuckDB.DBInterface.close!(con); DuckDB.close(db)
  end
  out
end

mutable struct BauUnit
  age::Float64            # the stand's age at elapsed `since`
  since::Int
  planted::Bool; forest_type::String; cut_before::Bool; disturbed_before::Bool
  owner::String; reserved::Bool
  site_class::Float64; lat::Float64; lon::Float64
  taker::String           # the owner class whose way of cutting it takes (the model's `takes`): the map's own class, where `owner` knows private land as one
end

"""A unit's origin (planted or not) at the start of a run: the caller's own word (`planted`); else a draw from the caller's chance
(`planted_chance` in [0, 1]: a map stand's, standmap G57 am. 1), one draw a run, the same for a seed and a stand whatever the order of the
units, another for another seed (so every replicate draws its own); else the inventory record's; without any: not planted. The plots of one
stand (`stand`) draw together. The stream is seeded from a text (the stand or plot and the seed), not from `hash`, whose values change
between Julia versions."""
function _unit_planted(x, r, seed::Integer)
  x !== nothing && get(x, :planted, nothing) !== nothing && return Bool(x.planted)
  if x !== nothing && get(x, :planted_chance, nothing) !== nothing
    p = Float64(x.planted_chance); 0 <= p <= 1 || error("a plot's planted_chance is $(p): not a chance")
    key = get(x, :stand, nothing) !== nothing ? "stand " * string(x.stand) : "plot " * String(x.cn)
    return rand(Random.Xoshiro("origin|" * key * "|" * string(Int(seed)))) < p
  end
  r !== nothing && r.planted
end
_drawn_origin(x) = x !== nothing && get(x, :planted, nothing) === nothing && get(x, :planted_chance, nothing) !== nothing

"The units' starting records: the crew's (or, where there is none, the cohorts' basal-area-weighted mean age and nothing else), with the scenario's owner or the plot's own; the origin of a plot that comes with a chance of being planted is drawn with the run's seed."
function bau_units(ps::ParamSet, act, umeta, plots, unit_state, warnings; seed::Integer=1)
  cns = String[String(something(get(m, :veg_cn, nothing), m.cn)) for m in umeta]
  rec = any(m -> get(m, :gen, nothing) === nothing, umeta) ? bau_records(ps.scen, cns) : Dict{String,Any}()
  owner = String(get(act, "owner", "private")); res = get(act, "reserved", false)
  (owner in BAU_OWNERS || owner in ("recorded", "map")) || error("bau_harvest: owner '$owner' is not one of $(BAU_OWNERS), 'recorded' or 'map'")
  fclass = String(get(act, "federal_class", "national forest"))            # an ownership map knows federal land only as one class
  fclass in ("national forest", "other federal") || error("bau_harvest: federal_class '$fclass' is not national forest or other federal")
  given = Dict(String(x.cn) => x for x in plots)
  units = BauUnit[]; none = 0; drawn = 0
  for (u, m) in enumerate(umeta)
    r = get(rec, cns[u], nothing); r === nothing && (none += 1)
    x = get(given, m.cn, nothing); _drawn_origin(x) && (drawn += 1)
    own = x !== nothing && get(x, :owner, nothing) !== nothing ? String(x.owner) : owner == "recorded" ? (r === nothing ? "unknown" : r.owner) :
          owner == "map" ? "unknown" : owner                               # "map": the caller gives each plot its owner class (read from an ownership map)
    own == "federal" && (own = fclass); taker = own; own in ("family", "corporate", "timber investment") && (own = "private")      # the map's classes as this model's (it has one private class)
    rsv = x !== nothing && get(x, :reserved, nothing) !== nothing ? Bool(x.reserved) : res == "recorded" ? (r !== nothing && r.reserved) : Bool(res)
    push!(units, BauUnit(x !== nothing && get(x, :stand_age, nothing) !== nothing ? Float64(x.stand_age) : r === nothing ? unit_state[u].mean_age : r.stand_age, 0, _unit_planted(x, r, seed), r === nothing ? "unknown" : r.forest_type,
                         r !== nothing && r.cut_before, r !== nothing && r.disturbed_before, own, rsv,
                         Float64(get(m, :siteclcd, 0)) > 0 ? Float64(m.siteclcd) : NaN,
                         (isnan(Float64(m.lon)) && r !== nothing) ? r.lat : Float64(m.lat), (isnan(Float64(m.lon)) && r !== nothing) ? r.lon : Float64(m.lon), taker))    # no place given: the plot's own
  end
  none > 0 && push!(warnings, "business-as-usual harvest: $none of $(length(umeta)) units have no inventory record of their stand (age, origin, forest type); " *
                              "their age is the mean age of their trees and their forest type is unknown to the model")
  odd = owner == "map" ? count(b -> !(b.owner in BAU_OWNERS), units) : 0
  odd > 0 && push!(warnings, "business-as-usual harvest: $odd of $(length(umeta)) stands have an owner on the map that the survival model does not know (no owner data, tribal); " *
                             "they are cut at the model's rates without an owner's effect (the prescriptions give such stands the rules of their class 'unknown')")
  drawn > 0 && push!(warnings, "business-as-usual harvest: the origin (planted or not) of $drawn of $(length(umeta)) stands is drawn at the start of every run from the chance their source gives (a map stand's chance of being planted)")
  units
end

# which trees the model's three descriptors are of: the Georgia and Florida file (it has cutting tables) 1 inch and more, the eight States' 5 inches and more
_bau_inputs(m::BauModel, b::BauUnit, s) = Dict{String,Any}("ba" => s.ba, "tree_dia" => isempty(m.takes) ? s.tree_dia : s.all_dia, "tree_height" => isempty(m.takes) ? s.tree_height : s.all_height,
  "softwood_share" => isempty(m.takes) ? s.softwood_share : s.all_softwood,
  "site_class" => b.site_class, "forest_type" => b.forest_type, "planted" => b.planted, "cut_before" => b.cut_before, "disturbed_before" => b.disturbed_before,
  "owner" => b.owner, "reserved" => b.reserved, "lat" => b.lat, "lon" => b.lon,
  "leading" => s.leading, "leading_share" => s.leading_share, "leading_ba" => s.leading_ba, "leading_height" => s.leading_height)

"Units decided together: the plots of a request that carry the same `stand` are one stand (one draw); a plot without one stands alone. -> [(key of the draw, its units)]"
function bau_groups(plots, umeta)
  given = Dict(String(x.cn) => x for x in plots); keys_ = String[]; members = Dict{String,Vector{Int}}()
  for (u, m) in enumerate(umeta)
    x = get(given, m.cn, nothing); st = x === nothing ? nothing : get(x, :stand, nothing)
    key = st === nothing ? String(m.cn) : "stand:" * string(st)
    haskey(members, key) || (push!(keys_, key); members[key] = Int[])
    push!(members[key], u)
  end
  [(k, members[k]) for k in keys_]
end

"""
One cycle of business as usual, at elapsed `c * period` years: each group of units (a stand, or a plot alone) is cut or not for the cycle to come; a cutting is applied now.
A group's H is the area-weighted mean of its units' H. -> per unit `nothing` or (kind, share removed, planted species or ""), and the units' H by kind.
`apply!(u, removal action)`; `plant!(u, plant action)`.
"""
function bau_cycle!(m::BauModel, ps::ParamSet, units::Vector{BauUnit}, state::Function, act, c::Int, period::Int, year0::Vector{Int}, seed::Integer,
                    groups, acr::Vector{Float64}, apply!::Function, plant!::Function)
  level = String(get(act, "level", "recent")); level in ("recent", "long_run") || error("bau_harvest: level '$level' is not recent or long_run")
  mult = Float64(get(act, "multiplier", 1.0)); mult > 0 || error("bau_harvest: multiplier must be above 0")
  logmult = log(mult); calendar = String(get(act, "year_effects", "level")) == "calendar"
  t0 = c * period; events = Vector{Any}(nothing, length(units)); NK = length(m.order); Hs = Vector{NTuple{NK,Float64}}(undef, length(units))
  for (key, us) in groups
    ss = [state(u) for u in us]
    for (a, u) in enumerate(us)
      b = units[u]; x = _bau_inputs(m, b, ss[a])
      age = isnan(b.age) ? NaN : b.age + (t0 - b.since)
      Hs[u] = ntuple(NK) do j
        k = m.kinds[m.order[j]]; fixed = bau_static(k, x); h = 0.0
        for yy in 0:(period - 1)
          h += exp(fixed + _bau_along(k.age, age + yy + 0.5) + bau_year(k, calendar ? year0[u] + t0 + yy : nothing, level, logmult))
        end
        h
      end
      b.cut_before = false                                # the record said what came before the start; from here on: cut in the cycle before or not (set below)
      b.disturbed_before = false                          # no disturbance is simulated
    end
    w = [acr[u] for u in us]; sum(w) > 0 || (w = ones(length(us)))
    H = ntuple(j -> sum(w[a] * Hs[u][j] for (a, u) in enumerate(us)) / sum(w), NK)
    rng = RNGType(hash((Int(seed), c, key)) % UInt32)
    total = sum(H)
    rand(rng) < -expm1(-total) || continue
    z = rand(rng) * total; j = something(findfirst(>(z), cumsum(collect(H))), NK); kind = m.order[j]
    if j == 1
      soft = sum(w[a] * (isnan(ss[a].softwood_share) ? 0.0 : ss[a].softwood_share) for a in eachindex(us)) / sum(w) >= 0.5
      b1 = units[us[1]]; sym = ""
      if rand(rng) < get(m.planted_share, (b1.owner == "private" ? "private" : "public") * ", " * (soft ? "softwood" : "hardwood"), 0.0)
        sym = (isnan(b1.lat) || isnan(b1.lon)) ? m.species_region : get(m.species_by_cell, string(floor(Int, b1.lat), ",", floor(Int, b1.lon)), m.species_region)
      end
      for u in us
        b = units[u]
        apply!(u, Dict{String,Any}("removal" => Dict{String,Any}("type" => "clearcut")))
        if !isempty(sym)
          plant!(u, Dict{String,Any}("species" => sym, "tpa" => m.trees_per_acre, "survival" => m.survival_percent))
          b.forest_type = get(m.forest_type_of_planted, sym, b.forest_type)
        end
        b.planted = !isempty(sym); b.age = 0.0; b.since = t0; b.cut_before = true
        events[u] = (kind=kind, share=1.0, planted=sym)
      end
    else
      tenth = rand(rng, 1:10)                             # one draw for the stand: how heavy the cutting is, among those of the kind (and the owner class)
      for (a, u) in enumerate(us)
        s = ss[a]; way = isempty(m.takes) ? nothing : get(get(m.takes, units[u].taker, m.takes["unknown"]), kind, m.takes["unknown"][kind])
        shares = way === nothing ? m.removal[kind] : way.shares; share = shares[tenth]
        if s.big_ba > 0 && share > 0 && way !== nothing   # which trees: the prescriptions' table of the owner class and the kind (CONV C39, C42)
          apply!(u, Dict{String,Any}("selection" => Dict{String,Any}("dbh_lo" => 5.0),
            "removal" => Dict{String,Any}("type" => "residual_ba", "value" => s.ba - share * s.big_ba, "direction" => "table", "table" => Dict{String,Any}("edges" => m.edges, "take" => way.take))))
        elseif s.big_ba > 0 && share > 0                      # of the trees of 5 inches and more: thinning from below, other cutting from above
          apply!(u, Dict{String,Any}("selection" => Dict{String,Any}("dbh_lo" => 5.0),
            "removal" => Dict{String,Any}("type" => "residual_ba", "value" => s.ba - share * s.big_ba, "direction" => j == 2 ? "below" : "above")))
        end
        units[u].cut_before = true
        events[u] = (kind=kind, share=share, planted="")
      end
    end
  end
  events, Hs
end

"The plan's harvest generator (business as usual by the survival model, `bau_harvest`, or the prescriptions, `rx_harvest`: scenario_rx.jl) as a Dict with String keys, or nothing."
function _bau_action(plan)
  as = [Dict{String,Any}(String(k) => v for (k, v) in pairs(a)) for a in get(plan, "actions", Any[])]
  as = [a for a in as if String(get(a, "kind", "")) in ("bau_harvest", "rx_harvest")]
  length(as) > 1 && error("a plan holds at most one of bau_harvest and rx_harvest")
  isempty(as) ? nothing : as[1]
end

"What one run did: per cycle the acres and the units cut, by kind; with `diagnostics` every cutting and the units' starting inputs and H."
function _bau_log(m::BauModel, act, log, cns, acr, period::Int, start)
  cycles = Any[]; events = Any[]
  for l in log
    acres = Dict(k => 0.0 for k in m.order); units = Dict(k => 0 for k in m.order)
    for (u, e) in enumerate(l.events)
      e === nothing && continue
      acres[e.kind] += acr[u]; units[e.kind] += 1
      push!(events, Dict{String,Any}("cn" => cns[u], "cycle" => l.cycle, "kind" => e.kind, "share" => e.share, "planted" => e.planted))
    end
    push!(cycles, Dict{String,Any}("cycle" => l.cycle, "acres" => acres, "acres_min" => copy(acres), "acres_max" => copy(acres),
                                   "acres_runs" => Dict(k => [v] for (k, v) in acres), "units" => units))       # one run: the same shape as several (_bau_summary)
  end
  out = Dict{String,Any}("generator" => "survival model", "kinds" => copy(m.order), "model" => m.about, "replicates" => 1, "period" => period, "area_acres" => sum(values(acr); init=0.0), "units" => length(cns), "cycles" => cycles,
    "settings" => Dict{String,Any}(k => get(act, k, d) for (k, d) in (("owner", "private"), ("reserved", false), ("level", "recent"), ("multiplier", 1.0), ("year_effects", "level"))))
  if Bool(get(act, "diagnostics", false))
    out["events"] = events
    isempty(log) || (out["start"] = Dict{String,Any}(cns[u] => Dict{String,Any}("H" => collect(log[1].H[u]), "inputs" => start[u]) for u in eachindex(cns)))
  end
  out
end

"The logs of several runs as one: per cycle and kind the mean, the least and the most acres cut; the diagnostics of every run, numbered."
function _bau_summary(logs)
  out = copy(logs[1]); n = length(logs); out["replicates"] = n; KS = haskey(out, "kinds") ? Tuple(String.(out["kinds"])) : BAU_KINDS      # (the prescriptions' log names its own kinds)
  out["cycles"] = [Dict{String,Any}("cycle" => c["cycle"],
      "acres" => Dict(k => sum(l["cycles"][i]["acres"][k] for l in logs) / n for k in KS),
      "acres_min" => Dict(k => minimum(l["cycles"][i]["acres"][k] for l in logs) for k in KS),
      "acres_max" => Dict(k => maximum(l["cycles"][i]["acres"][k] for l in logs) for k in KS),
      "acres_runs" => Dict(k => [l["cycles"][i]["acres"][k] for l in logs] for k in KS),
      "units" => Dict(k => sum(l["cycles"][i]["units"][k] for l in logs) / n for k in KS)) for (i, c) in enumerate(logs[1]["cycles"])]
  if haskey(out, "cut_by_rule")                                 # the prescriptions: the runs' mean acres and units cut by rule
    names = unique(reduce(vcat, [collect(keys(l["cut_by_rule"])) for l in logs]; init=String[]))
    out["cut_by_rule"] = Dict{String,Any}(r => Dict{String,Any}("acres" => sum(get(l["cut_by_rule"], r, Dict("acres" => 0.0))["acres"] for l in logs) / n,
                                                               "units" => sum(get(l["cut_by_rule"], r, Dict("units" => 0))["units"] for l in logs) / n) for r in names)
  end
  if haskey(out, "acres_by_rule_at_start")                      # (a stand's origin may be drawn anew in every run: the rule it starts under differs between runs)
    names = unique(reduce(vcat, [collect(keys(l["acres_by_rule_at_start"])) for l in logs]; init=String[]))
    out["acres_by_rule_at_start"] = Dict{String,Any}(r => sum(Float64(get(l["acres_by_rule_at_start"], r, 0.0)) for l in logs) / n for r in names)
  end
  haskey(out, "start") && (out["start_of"] = "the first of the $n runs (a stand's drawn origin and its rule at the start are that run's)")
  haskey(out, "events") && (out["events"] = [merge(e, Dict{String,Any}("run" => r)) for (r, l) in enumerate(logs) for e in l["events"]])
  out
end

"Several runs of a plan that differ in their draws, as one: every number is the mean over the runs."
function _bau_mean(runs)
  first_run = runs[1]; out = Dict{String,Any}()
  for (cn, r) in first_run
    r.status == "ok" || (out[cn] = r; continue)
    n = length(runs); mets = SCMetrics[]
    for i in eachindex(r.metrics)
      ms = [run[cn].metrics[i] for run in runs]
      push!(mets, SCMetrics(ms[1].year, (sum(getfield(m, f) for m in ms) / n for f in fieldnames(SCMetrics)[2:end])...))
    end
    dist = Dict{Int,Dict{Tuple{Int16,Int},NTuple{2,Float64}}}()
    for y in keys(r.dist)
      d = Dict{Tuple{Int16,Int},NTuple{2,Float64}}()
      for run in runs, (k, v) in run[cn].dist[y]
        a, b = get(d, k, (0.0, 0.0)); d[k] = (a + v[1] / n, b + v[2] / n)
      end
      dist[y] = d
    end
    out[cn] = (status="ok", message=r.message, metrics=mets, dist=dist, spsym=merge((run[cn].spsym for run in runs)...))
  end
  out
end
