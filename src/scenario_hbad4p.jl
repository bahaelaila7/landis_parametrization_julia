# HBAD4P in the scenario engine (docs/hbad4p_engine.md).
# HBAD4P is the stand-level process cohort model of the hbad4p branch: a stand table per species key x FIA 2-inch class x 3 vigour lanes, each cell a few
# diameter "atoms" (trees / forested ha at a diameter), a mean height and a mean age. It is NOT a Pan SoA plugin: the kernel (plugins/HBAD4P/HBAD4P.jl, the
# file of the hbad4p branch unchanged) owns its state, so this file is the model's own path through `run_scenario`:
#   parameters   a roster with plugin "hbad4p" (written by landis_hbad4 tools/hbad4/export_yaml4.jl): the keys' six values, every global, the lane mode
#   start state  a stand's cohort table (sym, tph, qmd_cm, ht_m, age: the 'stands' vegetation sources) -> cells by key and 2-inch class of the cohort QMD,
#                trees merged to the kernel's atoms, split over the lanes by their weights; a cohort without a height takes the key's allometric height
#   growth       cycle by cycle with the kernel's annual step; the climate of a cycle is its mean (the model was fitted to interval means): water index
#                and its normal (the HBAD3P bucket at the stand's location), mean annual temperature of the L4, CO2
#   management   the engine's harvest and planting actions, acting on the cells (key x class; the lanes are cut alike). A planting is a seeding event
#                ("HBAD4P+S"): its trees are in the 1-inch class after a lag (default 4 years; `lag` in the action, 0 = at once)
#   outputs      the engine's metrics and species x 2-inch tally, from the cells
# FIA plot visits are not wired (the model needs the tree list by forested fraction: owed); business-as-usual harvest is not available yet.

include("plugins/HBAD4P/HBAD4P.jl")
const H4 = HBAD4P

"The marker `plugin` of an hbad4p parameter set."
struct HBAD4PEngine end

struct HBAD4PSet
  keys::Vector{String}; P::Vector{H4.SpP4}; G::H4.GlobP4; lanemode::Symbol
  wn_median::Float64; t_median::Float64      # train medians: the water normal and the temperature of a stand without a climate
  calibrated::Bool; l3::Set{String}
  ceiling::Float64                           # a ceiling on a stand's density index (metric SDI) for the self-thinning (landis_hbad4 H34); Inf = none (the fit alone)
end

_hbad4p_yaml(text::AbstractString) = occursin(r"^\s*plugin:\s*\"?hbad4p\"?\s*$"m, text)

"An hbad4p roster as a ParamSet (params = the keys as the species list, one region cell, and `h4` = the model's parameters)."
function _hbad4p_paramset(text::AbstractString, scen::ScenarioConfig)
  doc = YAML.load(text); h = doc["pan_params"]
  fv = Int(get(h, "format_version", 1)); fv <= PARAMS_FORMAT_VERSION || error("format_version $fv is newer than this Pan ($(PARAMS_FORMAT_VERSION))")
  rows = doc["keys"]; keys_ = String[String(r["name"]) for r in rows]; allunique(keys_) || error("hbad4p roster: a key is listed twice")
  need(d, f, what) = haskey(d, String(f)) ? Float64(d[String(f)]) : error("hbad4p roster: $what has no value for $(f)")
  P = [H4.SpP4((need(r, f, "key $(r["name"])") for f in fieldnames(H4.SpP4))...) for r in rows]
  later = (:βS, :βSm)                                                    # the site term (H32): a roster written before it has none, and runs without it (0)
  G = H4.GlobP4(((f in later && !haskey(doc["global"], String(f))) ? 0.0 : need(doc["global"], f, "global") for f in fieldnames(H4.GlobP4))...)
  ("_S" in keys_ && "_H" in keys_) || error("hbad4p roster: the group keys _S and _H are needed (every species without its own key goes to one of them)")
  w = something(get(doc, "water", nothing), Dict()); region = get(h, "region", Dict())
  set = HBAD4PSet(keys_, P, G, Symbol(String(get(doc, "lanes", "sym"))), Float64(get(w, "wn_median", 0.9)), Float64(get(w, "t_median", 18.0)),
                  Bool(get(h, "calibrated", false)), Set(String.(string.(get(region, "l3", String[])))),
                  (c = get(something(get(doc, "density_ceiling", nothing), Dict()), "sdi", nothing); c === nothing ? Inf : Float64(c)))
  set.ceiling > 0 || error("hbad4p roster: density_ceiling.sdi is $(set.ceiling): not a density")
  H4.lanes(set.lanemode)                                                   # (an unknown lane mode fails here)
  warnings = String[]
  set.calibrated || push!(warnings, Bool(get(h, "fitted", false)) ?
    "HBAD4P: this parameter set is a fit that was not accepted as a calibration (its optimizer seeds do not reach the same fit); it is not a calibration. It was fitted to changes over 5 to 10 years; over longer spans its stands grow past the basal area that stands hold (" * (isfinite(set.ceiling) ? "its density ceiling, SDI $(set.ceiling), holds only the densest" : "it has no density ceiling") * "), so read levels beyond thirty years as high and compare runs rather than read one" :
    "HBAD4P: this parameter set is a warm start from HBAD3P, not a calibration; its projections are for testing the engine only")
  nk = length(keys_); ids = [collect(1:nk)]; codes = _species_codes(scen); spcd = Dict{String,Int}(); k = 0
  for s in keys_; c = get(codes, uppercase(s), 0); spcd[s] = c > 0 ? c : (k -= 1); end
  params = (SPECIES_LIST=keys_, ECO_LIST=["GAFL"], ECO_SPECIES_IDS=ids, h4=set)
  meta = (; plugin="hbad4p", name=String(get(h, "name", "")), description=String(get(h, "description", "")), region=region, provenance=get(h, "provenance", Dict()),
          species_map=Dict{String,String}(), eco_mapping=Dict{String,Any}(), warnings=warnings)
  ParamSet(string(hash(text); base=16, pad=16), params, meta, HBAD4PEngine, Dict(s => i for (i, s) in enumerate(keys_)), Dict("GAFL" => 1), [Dict(i => i for i in 1:nk)], spcd, scen,
           HBADPlugin.HBADContext(keys_, ids), nothing, nothing)
end

"Key index of a FIA species symbol: its own key, else the softwood / hardwood group key."
function _h4_key(ps::ParamSet, sym::AbstractString)
  s = uppercase(strip(String(sym))); k = get(ps.sp_index, s, 0); k > 0 && return k
  ps.sp_index[_gen_grp(ps.scen, s) == "S" ? "_S" : "_H"]
end

# ---------------------------------------------------------------------------------------------------------------------
# State of a stand
# ---------------------------------------------------------------------------------------------------------------------
"One stand: the occupied cells' atoms [(trees / forested ha, D cm), …] by LOCAL cell index ((k − 1)·NCLS + (j − 1))·NL + v, the cells' mean height and age."
mutable struct H4Stand
  atoms::Dict{Int,Vector{Tuple{Float64,Float64}}}
  H::Vector{Float64}; A::Vector{Float64}
  planted::Bool
end
@inline _h4_cell(k, j, v) = ((k - 1) * H4.NCLS + (j - 1)) * H4.NL + v
_h4_ncell(set::HBAD4PSet) = length(set.keys) * H4.NCLS * H4.NL

"Trees [(N, D), …] merged down to the kernel's atoms (N and N·D² conserved, the kernel's own merge)."
function _h4_merge(trees)
  cap = max(1024, length(trees) + 1); bn = zeros(cap); bd = zeros(cap); c = 0
  for (n, d) in trees; n > 0 || continue; c = H4.buf_add!(bn, bd, 0, c, cap, n, d); end
  c = H4.compact!(bn, bd, 0, c)
  Tuple{Float64,Float64}[(bn[m], bd[m]) for m in 1:c]
end

"A stand from its cohort table (sym, tph, qmd_cm, ht_m, age). Returns the stand and the trees / ha below 1 inch that were left out."
function _h4_stand(ps::ParamSet, t)
  set = ps.params.h4; lz, lw = H4.lanes(set.lanemode); nc = _h4_ncell(set)
  st = H4Stand(Dict{Int,Vector{Tuple{Float64,Float64}}}(), zeros(nc), zeros(nc), false)
  trees = Dict{Tuple{Int,Int},Vector{Tuple{Float64,Float64}}}(); acc = Dict{Tuple{Int,Int},NTuple{4,Float64}}(); small = 0.0   # (k, j) -> ΣN·H, ΣN|H, ΣN·A, ΣN
  for r in eachrow(t)
    n = Float64(r.tph); d = Float64(r.qmd_cm); (n > 0 && d > 0) || continue
    j = H4.dclass(d); j == 0 && (small += n; continue)
    k = _h4_key(ps, r.sym); push!(get!(trees, (k, j), Tuple{Float64,Float64}[]), (n, d))
    h = Float64(r.ht_m); hok = isfinite(h) && h > 0; a = get(acc, (k, j), (0.0, 0.0, 0.0, 0.0))
    acc[(k, j)] = (a[1] + (hok ? n * h : 0.0), a[2] + (hok ? n : 0.0), a[3] + n * max(Float64(r.age), 1.0), a[4] + n)
  end
  for ((k, j), tr) in trees
    at = _h4_merge(tr); a = acc[(k, j)]; n = sum(first, at); dq = sqrt(sum(x -> x[1] * x[2]^2, at) / n)
    h = a[2] > 0 ? a[1] / a[2] : H4.hstar(set.P[k], set.G, dq)
    for v in 1:H4.NL
      li = _h4_cell(k, j, v); st.atoms[li] = [(x[1] * lw[v], x[2]) for x in at]; st.H[li] = h; st.A[li] = a[3] / a[4]
    end
  end
  st, small
end

"The cells of a stand with the lanes put together: (k, j) -> (trees / ha, QMD cm, height m, age yr)."
function _h4_cells(set::HBAD4PSet, st::H4Stand)
  out = Dict{Tuple{Int,Int},NTuple{4,Float64}}(); acc = Dict{Tuple{Int,Int},NTuple{4,Float64}}()
  for (li, at) in st.atoms
    k = (li - 1) ÷ (H4.NCLS * H4.NL) + 1; j = ((li - 1) ÷ H4.NL) % H4.NCLS + 1
    n = 0.0; d2 = 0.0; for (x, d) in at; n += x; d2 += x * d^2; end
    n > 0 || continue
    a = get(acc, (k, j), (0.0, 0.0, 0.0, 0.0)); acc[(k, j)] = (a[1] + n, a[2] + d2, a[3] + n * st.H[li], a[4] + n * st.A[li])
  end
  for (kj, a) in acc; out[kj] = (a[1], sqrt(a[2] / a[1]), a[3] / a[1], a[4] / a[1]); end
  out
end

_h4_agb(key::AbstractString, n, dq) = n * _gen_mass_lb(key, dq) * 453.592 / 10000          # g/m² (the generative stands' biomass basis: HBAD v1 mass at the QMD)

"Stand summary in the engine's form (`_site_summary`): densities are per ha of the stand."
function _h4_summary(ps::ParamSet, st::H4Stand)
  set = ps.params.h4; veq = volume_eqs(ps); ba = 0.0; tph = 0.0; vol = 0.0; bd = 0.0; agb = 0.0; amax = 0.0
  dist = Dict{Tuple{Int16,Int},NTuple{2,Float64}}()
  for ((k, j), (n, dq, h, a)) in _h4_cells(set, st)
    bak = pi / 4 * (dq / 100)^2 * n; v, bf = cohort_volume(veq[k], n, dq, h)
    ba += bak; tph += n; vol += v; bd += bf; agb += _h4_agb(set.keys[k], n, dq); amax = max(amax, a)
    key = (Int16(ps.spcd[set.keys[k]]), min(2 * floor(Int, dq / 2.54 / 2), 40)); c, bb = get(dist, key, (0.0, 0.0))
    dist[key] = (c + n * SC_HA_PER_AC, bb + bak * SC_M2HA_TO_FT2AC)
  end
  tpa = tph * SC_HA_PER_AC; baf = ba * SC_M2HA_TO_FT2AC
  (ba=baf, tpa=tpa, qmd=tpa > 0 ? sqrt(baf / (0.005454154 * tpa)) : 0.0, tcuft=vol, bdft=bd, agb=agb, c_ag=agb * SC_CARBON * 0.01, dist=dist, age=amax)
end

# ---------------------------------------------------------------------------------------------------------------------
# Management
# ---------------------------------------------------------------------------------------------------------------------
"""One removal on a stand, with the engine's semantics (`_apply_removal!`; a cohort = a cell, key x class): selection by species, age and DBH; clearcut,
percent, or a residual basal area / trees / SDI met from below, from above or in proportion. Returns the removed (AGB g/m², ft³/ac, board feet/ac)."""
function _h4_remove!(ps::ParamSet, st::H4Stand, act, sym_ok::Function)
  set = ps.params.h4; cells = _h4_cells(set, st); isempty(cells) && return 0.0, 0.0, 0.0
  ks = sort(collect(keys(cells))); n = length(ks); veq = volume_eqs(ps)
  sl = get(act, "selection", Dict{String,Any}())
  alo = Float64(get(sl, "age_lo", 0)); ahi = Float64(get(sl, "age_hi", 9999))
  dlo = Float64(get(sl, "dbh_lo", get(act, "dbh_lo", 0.0))); dhi = Float64(get(sl, "dbh_hi", get(act, "dbh_hi", 999.0)))
  sel = [i for i in 1:n if sym_ok(set.keys[ks[i][1]]) && alo <= cells[ks[i]][4] <= ahi && dlo <= cells[ks[i]][2] / 2.54 <= dhi]
  isempty(sel) && return 0.0, 0.0, 0.0
  rm = get(act, "removal", Dict{String,Any}())
  typ = String(get(rm, "type", "percent_biomass")); val = Float64(get(rm, "value", 0.0)); dir = String(get(rm, "direction", "below"))
  f = zeros(n)
  metric(i) = (c = cells[ks[i]]; typ == "residual_ba" ? pi / 4 * (c[2] / 100)^2 * c[1] * SC_M2HA_TO_FT2AC :
                                 typ == "residual_tpa" ? c[1] * SC_HA_PER_AC : c[1] * SC_HA_PER_AC * (c[2] / 25.4)^1.605)
  if typ == "clearcut"
    f[sel] .= 1.0
  elseif typ == "percent_biomass"
    f[sel] .= clamp(val / 100, 0.0, 1.0)
  else
    excess = sum(metric(i) for i in 1:n) - val
    if excess > 0
      if dir == "proportional"
        s = sum(metric(i) for i in sel); f[sel] .= s > 0 ? clamp(excess / s, 0.0, 1.0) : 0.0
      elseif dir == "table"                                # which trees, by a table (the harvest prescriptions, CONV C39): the tree's part in the stand x its size class
        tb = get(rm, "table", nothing); tb === nothing && error("a removal by a table (direction \"table\") gives no table (edges, take)"); mt = [metric(i) for i in sel]; names = [String(set.keys[ks[i][1]]) for i in sel]
        wt = rx_table_weights(names, Bool[_h4_soft(ps, x) for x in names], [cells[ks[i]][2] / 2.54 for i in sel], mt, tb["edges"], tb["take"])
        f[sel] .= rx_fill(mt, wt, excess)
      else
        for i in sort(sel; by=i -> cells[ks[i]][2], rev=(dir == "above"))
          excess <= 1e-9 && break
          c = metric(i); c > 0 || continue
          f[i] = min(1.0, excess / c); excess -= f[i] * c
        end
      end
    end
  end
  rb = 0.0; rv = 0.0; rs = 0.0
  for i in 1:n
    f[i] > 0 || continue
    (k, j) = ks[i]; nn, dq, h, _ = cells[ks[i]]; v, bf = cohort_volume(veq[k], nn, dq, h)
    rb += _h4_agb(set.keys[k], nn, dq) * f[i]; rv += v * f[i]; rs += bf * f[i]
    for vv in 1:H4.NL
      li = _h4_cell(k, j, vv); haskey(st.atoms, li) || continue
      f[i] >= 1.0 ? delete!(st.atoms, li) : (st.atoms[li] = [(x[1] * (1 - f[i]), x[2]) for x in st.atoms[li]])
    end
  end
  rb, rv, rs
end

_h4_soft(ps::ParamSet, key::AbstractString) = key == "_S" ? true : key == "_H" ? false : _gen_grp(ps.scen, key) == "S"

"""The stand as the harvest generators read it, from the stand table (a cohort = a cell, key x class; the trees "of 5 in and more" are the cells whose
mean diameter is 5 in and more, as the other engines' cohorts): `form = :rx` the prescriptions' columns (`_rx_state`: the height is weighted by basal
area), `form = :bau` the survival model's (`_bau_state`: the height 80 % of those trees are below; and the same three of the trees of 1 in and more, `bau_all_trees`). Basal area ft2/ac, diameters in, heights ft."""
function _h4_harvest_state(ps::ParamSet, st::H4Stand, form::Symbol)
  set = ps.params.h4; ba = 0.0; aw = 0.0; T = Float64[]; D = Float64[]; Hh = Float64[]; S = Bool[]; G = String[]; A = Tuple{Float64,Float64,Float64,Bool}[]
  for ((k, j), (n, dq, h, a)) in _h4_cells(set, st)
    b = pi / 4 * (dq / 100)^2 * n; ba += b; aw += b * a; dq >= 2.54 && push!(A, (n, dq, h, _h4_soft(ps, set.keys[k])))
    dq >= 12.7 && (push!(T, n); push!(D, dq); push!(Hh, h); push!(S, _h4_soft(ps, set.keys[k])); push!(G, bau_group(get(ps.spcd, set.keys[k], 0), S[end])))
  end
  mean_age = ba > 0 ? aw / ba : NaN; baf = ba * SC_M2HA_TO_FT2AC
  if isempty(T)
    return form === :rx ? (ba=baf, qmd=0.0, height=0.0, softwood_share=0.0, big_ba=0.0, mean_age=mean_age) :
                          (ba=baf, tree_dia=NaN, tree_height=NaN, softwood_share=NaN, big_ba=0.0, mean_age=mean_age, bau_all_trees(A)..., bau_leading(G, T, Hh, 0.0)...)
  end
  w = T .* D .^ 2; big = sum(pi / 4 .* (D ./ 100) .^ 2 .* T) * SC_M2HA_TO_FT2AC; qmd = sqrt(sum(w) / sum(T)) / 2.54; soft = sum(w[S]) / sum(w)
  form === :rx && return (ba=baf, qmd=qmd, height=sum(w .* Hh) / sum(w) * 3.280839895, softwood_share=soft, big_ba=big, mean_age=mean_age)
  order = sortperm(Hh); cum = cumsum(T[order]) ./ sum(T); h80 = Hh[order[something(findfirst(>=(0.8 - 1e-12), cum), length(order))]]
  (ba=baf, tree_dia=qmd, tree_height=h80 * 3.280839895, softwood_share=soft, big_ba=big, mean_age=mean_age, bau_all_trees(A)..., bau_leading(G, w, Hh .* 3.280839895, baf)...)
end

# HBAD4P+S (landis_hbad4 docs/hbad4p_decisions.md, H30): a planting is a seeding EVENT. The trees are in the 1-inch class H4_PLANT_LAG years after it
# (FIA's planted stands of Georgia + Florida: the planted species is at 1 in in 57 % of the stands at age 3, 90 % at age 4); the stand counts as
# planted from the event on; the kernel's own recruitment goes on beside it. Defaults where the action gives none (tools/hbad4/planted_stands.py):
# the trees an acre of the planted species that are at 1 in at ages 4 to 7, and the species most planted in the unit's ecoregion.
const H4_PLANT_LAG = 4
const H4_PLANT_TPA = Dict(131 => 480.0, 111 => 395.0, 121 => 260.0)       # FIA species code => trees an acre at 1 in (loblolly, slash, longleaf); another species: 480
const H4_PLANT_SPCD = Dict("8.5.3" => 111)                                 # EPA level 3 => the species planted where none is given (slash on the Southern Coastal Plain); elsewhere loblolly (131)

"Plant `tpa` trees/ac (× survival) of a species: trees of 1 inch in class 1 of its key, at the key's height there, aged as the kernel's recruits; the stand is then a planted one."
function _h4_plant!(ps::ParamSet, st::H4Stand, sym::AbstractString, tpa::Real, survival::Real)
  set = ps.params.h4; n = Float64(tpa) / SC_HA_PER_AC * clamp(Float64(survival), 0, 100) / 100; n > 0 || return
  k = _h4_key(ps, sym); _, lw = H4.lanes(set.lanemode); h0 = H4.hstar(set.P[k], set.G, H4.D_REC)
  for v in 1:H4.NL
    li = _h4_cell(k, 1, v); old = get(st.atoms, li, Tuple{Float64,Float64}[]); n0 = sum(first, old; init=0.0); nv = n * lw[v]
    st.H[li] = (n0 * st.H[li] + nv * h0) / (n0 + nv); st.A[li] = (n0 * st.A[li] + nv * H4.A_REC) / (n0 + nv)
    st.atoms[li] = _h4_merge(vcat(old, [(nv, H4.D_REC)]))
  end
  st.planted = true
  nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# Climate and growth
# ---------------------------------------------------------------------------------------------------------------------
"""Climate of every stand by cycle: W (the mean over the cycle's years of the HBAD3P water index series at the stand's location), its normal Wn, T (mean
annual temperature of the stand's L4 over the cycle, °C) and C (CO2 ppm). Without a climate database, or for a stand without an L4: the set's train medians
and the kernel's CO2 reference (no climate response)."""
function _h4_climate(ps::ParamSet, meta, cycles::Int, period::Int, climate, warnings)
  set = ps.params.h4; np = length(meta); scen = ps.scen
  W = [fill(set.wn_median, cycles) for _ in 1:np]; Wn = fill(set.wn_median, np); T = [fill(set.t_median, cycles) for _ in 1:np]; C = [fill(H4.CREF, cycles) for _ in 1:np]
  if !isfile(scen.climate_db)
    push!(warnings, "HBAD4P: $(scen.climate_db) not found; water, temperature and CO2 stay at the fit's typical values (no climate response)")
    return W, Wn, T, C
  end
  w3 = String[]; fake = (n=np, scalar=(mapcode=[m.plot_id for m in meta], Wn=copy(Wn), W=zeros(np)))       # (_hbad3p_water! writes the normals into the sites' scalars)
  water = _hbad3p_water!(ps, fake, meta, cycles * period, climate, w3); append!(warnings, replace.(w3, "HBAD3P" => "HBAD4P"))
  ms = [m for m in meta if !isempty(m.l4)]; isempty(ms) && return W, Wn, T, C
  y1 = minimum(Dates.year(m.measdate) for m in ms); y2 = maximum(Dates.year(m.measdate) for m in ms) + cycles * period
  _, cs, co2 = scenario_climate(scen, sort(unique(String(m.l4) for m in ms)), y1, y2, climate)
  ta = Dict(l => vec(Statistics.mean(0.5 .* (d["tmin"] .+ d["tmax"]); dims=1)) for (l, d) in cs)
  for (i, m) in enumerate(meta)
    isempty(m.l4) && continue
    w = water === nothing ? nothing : get(water.W, m.plot_id, nothing); w === nothing || (Wn[i] = fake.scalar.Wn[i])
    for c in 1:cycles
      ya = Dates.year(m.measdate) + (c - 1) * period; idx = (ya - y1 + 1):(ya - y1 + period)
      C[i][c] = Statistics.mean(co2[idx]); T[i][c] = Statistics.mean(ta[String(m.l4)][idx])
      w === nothing || (W[i][c] = Statistics.mean(w[clamp(ya + t - water.first_year + 1, 1, length(w))] for t in 0:period-1))      # (the cycle's own years ya .. ya + period - 1, as its temperature and CO2: W[1] is first_year; before, one year behind)
    end
  end
  W, Wn, T, C
end

"""The site covariate of the kernel's site term (H32) for FIA's site productivity class: ln of the class's middle over class 5's (cubic feet an acre a
year: landis_hbad4 tools/hbad4/site_table.py, the same numbers); 0 for class 5 and where the class is not known."""
h4_site_q(class::Integer) = 1 <= class <= 7 ? log((250.0, 195.0, 142.0, 102.0, 67.0, 35.0, 10.0)[class] / 67.0) : 0.0

"""Grow every stand `years` years with the kernel's annual step (threaded over the stands). A seed source of a key at the start of the call: at least the
kernel's SEED_MIN trees / ha of 12.7 cm and more (the fit's rule was a tree of that size on the plot at the first visit)."""
function _h4_grow!(set::HBAD4PSet, P::Vector{H4.SpP4}, tabs, stands::Vector{H4Stand}, years::Int, W, Wn, T, C; Q=zeros(length(stands)))
  ns = length(stands); nk = length(set.keys); nc = _h4_ncell(set); lz, lw = H4.lanes(set.lanemode)
  off = [1 + (s - 1) * nc for s in 1:ns+1]
  sp = Int32[k for _ in 1:ns for k in 1:nk for _ in 1:H4.NCLS for _ in 1:H4.NL]; cl = Int8[j for _ in 1:ns for _ in 1:nk for j in 1:H4.NCLS for _ in 1:H4.NL]
  ln = Int8[v for _ in 1:ns for _ in 1:nk for _ in 1:H4.NCLS for v in 1:H4.NL]
  H0 = zeros(ns * nc); A0 = zeros(ns * nc); at0 = Pair{Int,Vector{Tuple{Float64,Float64}}}[]; seed0 = falses(nk, ns)
  for (s, st) in enumerate(stands)
    b = off[s] - 1; H0[b+1:b+nc] .= st.H; A0[b+1:b+nc] .= st.A; big = zeros(nk)
    for (li, at) in st.atoms
      isempty(at) && continue
      push!(at0, (b + li) => at); k = (li - 1) ÷ (H4.NCLS * H4.NL) + 1
      for (n, d) in at; d >= H4.DSEED && (big[k] += n); end
    end
    for k in 1:nk; seed0[k, s] = big[k] >= H4.SEED_MIN; end
  end
  S = H4.make_sites4(off, nk, sp, cl, ln, at0, H0, A0, fill(years, ns), zeros(ns), Bool[st.planted for st in stands], W, Wn, T, C, seed0, lz, lw; Q=Q, cap=fill(set.ceiling, ns))
  XS = [H4.Scratch(nc) for _ in 1:Threads.maxthreadid()]
  Threads.@threads :static for s in 1:ns
    X = XS[Threads.threadid()]; H4.load_site!(S, X, s)
    for _ in 1:years; H4.step_site!(S, P, set.G, X, s, 1.0, tabs); end
    st = stands[s]; b = off[s] - 1; empty!(st.atoms)
    for q in 1:X.no
      li = X.occ[q]; at = Tuple{Float64,Float64}[(X.an[(li-1)*H4.NATOM+m], X.ad[(li-1)*H4.NATOM+m]) for m in 1:X.ac[li] if X.an[(li-1)*H4.NATOM+m] > 0]
      isempty(at) || (st.atoms[li] = at)
    end
    st.H .= view(S.H, b+1:b+nc); st.A .= view(S.A, b+1:b+nc)
  end
  nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------------------------------
"`run_scenario` for an hbad4p parameter set: the same plan, the same result rows."
function run_scenario_hbad4p(ps::ParamSet, plots, plan; climate=nothing, seed::Integer=1, establishment::Bool=true, progress=nothing, bau_out=nothing)
  set = ps.params.h4::HBAD4PSet; warnings = String[]; results = Dict{String,Any}()
  cycles = Int(get(plan, "cycles", 10)); period = Int(get(plan, "period", 10))
  none(status, msg) = (status=status, message=msg, metrics=SCMetrics[], dist=Dict{Int,Any}(), spsym=Dict{Int16,String}())
  if !_is_gen(plots)
    _any_gen(plots) && error("a scenario request cannot mix generative stands (with cohorts) and FIA / TreeMap plots")
    for x in plots; results[String(x.cn)] = none("no_data", "HBAD4P starts from stand cohort tables (the 'stands' vegetation sources); FIA plot visits are not wired yet"); end
    return results, ["HBAD4P: this engine starts from stand cohort tables; the plots of this request are FIA plot visits and were not simulated"]
  end
  append!(warnings, ps.meta.warnings)
  info = gen_units(ps.scen, plots, warnings); acres = Dict(String(x.cn) => Float64(x.acres) for x in plots)
  meta = NamedTuple[]; stands = H4Stand[]; small = 0.0
  for r in info
    r.status == "ok" || (results[r.cn] = none(r.status, "no location for this stand"); continue)
    (isempty(set.l3) || r.l3 in set.l3) || (results[r.cn] = none("out_of_region", "EPA L3 $(r.l3) is outside the parameter set's region"); continue)
    st, sm = _h4_stand(ps, r.gen); small += sm
    push!(meta, (cn=r.cn, plot_id=length(meta) + 1, measdate=r.measdate, l4=r.l4, l3=r.l3, lat=r.lat, lon=r.lon, key=r.key, siteclcd=r.siteclcd)); push!(stands, st)
  end
  isempty(meta) && return results, unique(warnings)
  small > 0 && push!(warnings, "HBAD4P: cohorts below 1 inch are not part of the stand table and were left out")
  nu = length(stands); W, Wn, T, C = _h4_climate(ps, meta, cycles, period, climate, warnings)
  P = establishment ? set.P : [H4.SpP4(p.lnε, -Inf, p.Hmax, p.ST, p.longevity, p.Tref) for p in set.P]          # (no establishment: no fecundity)
  tabs = H4.Tabs(P, set.G); events = _plan_events(plan, cycles); acr = [acres[m.cn] for m in meta]
  mets = [SCMetrics[] for _ in 1:nu]; dists = [Dict{Int,Dict{Tuple{Int16,Int},NTuple{2,Float64}}}() for _ in 1:nu]; rem = [zeros(3) for _ in 1:nu]
  y0 = [Dates.year(m.measdate) for m in meta]
  Qs = [h4_site_q(Int(m.siteclcd)) for m in meta]                              # the site term's covariate, from each stand's site class (0: none known)
  gone = zeros(Int, nu)                                                      # the year a stand left forest in this run (`land_use_change`; 0: it has not): from then on no trees, no recruits, no cutting, no planting
  # The basal area (ft2/ac) a stand holds NOW of the trees an action selects (its species and its diameter range): the host of a pest, the pines of a thinning.
  function host_ba(act, u)
    sl = get(act, "selection", Dict{String,Any}()); spf = _sel_species(get(sl, "species", "all"))
    dlo = Float64(get(sl, "dbh_lo", get(act, "dbh_lo", 0.0))); dhi = Float64(get(sl, "dbh_hi", get(act, "dbh_hi", 999.0)))
    sd = something(get(act, "stands", nothing), Dict())
    hs = get(sd, "host_species", nothing); hs === nothing || (spf = _sel_species(hs))      # the host named apart from the trees the action takes,
    dlo = Float64(get(sd, "host_dbh_lo", dlo)); dhi = Float64(get(sd, "host_dbh_hi", dhi))    # and its sizes (in): a thinning of every size in stands heavy with pines of 5 in and more
    hit(key) = spf === nothing || any(x -> set.keys[_h4_key(ps, x)] == key, spf)
    sum((pi / 4 * (dq / 100)^2 * n for ((k, _), (n, dq, _, _)) in _h4_cells(set, stands[u]) if hit(set.keys[k]) && dlo <= dq / 2.54 <= dhi); init=0.0) * SC_M2HA_TO_FT2AC
  end
  # The stands an action applies to (`_select_stands`), of those still forest. `stands.min_host_ba`: only stands that hold now at least this basal area of
  # the selected trees (a stand cut earlier in the cycle no longer does). `stands.area_pct`: the share of the area taken in the order of `rank`: of ALL the
  # area (the default: a capacity), or with `stands.area_pct_of` = "eligible" of the area of the stands that pass (a share of the susceptible stands).
  function selected(act, sms, c)
    sd = Dict{String,Any}(String(k) => v for (k, v) in pairs(something(get(act, "stands", nothing), Dict())))
    rank = String(get(sd, "rank", "all")); pct = Float64(get(sd, "area_pct", 100.0)); floor = Float64(get(sd, "min_host_ba", 0.0))
    of = String(get(sd, "area_pct_of", "all")); of in ("all", "eligible") || error("stands.area_pct_of is \"$of\": all or eligible")
    rank in ("all", "random", "max_biomass", "oldest") || error("stands.rank is \"$rank\": all, random, max_biomass or oldest")
    ids = [u for u in 1:nu if gone[u] == 0 && (floor <= 0 || host_ba(act, u) >= floor)]
    rank == "all" && pct >= 100 && return ids
    score(u) = rank == "max_biomass" ? sms[u].agb : rank == "oldest" ? sms[u].age : Float64(hash((Int(seed), c, meta[u].plot_id, :stands)) % 1_000_000)      # (the seed and the cycle apart: seed + c gave one replicate's cycle 3 the stands of another's cycle 1)
    target = pct / 100 * (of == "eligible" ? sum(acr[ids]; init=0.0) : sum(acr)); out = Int[]; got = 0.0
    for u in sort(ids; by=score, rev=true); got >= target && break; push!(out, u); got += acr[u]; end
    out
  end
  pending = [Tuple{Int,String,Float64}[] for _ in 1:nu]                       # seedings on their way: (years until the trees are at 1 in, species, trees/ac then)
  symof = Dict(v => k for (k, v) in ps.spcd)
  function plant!(units, act)                                                # HBAD4P+S: the seeding event (see H4_PLANT_LAG)
    syms = [uppercase(strip(x)) for x in split(String(something(get(act, "species", ""), "")), ',') if !isempty(strip(x))]
    tpa = get(act, "tpa", nothing); surv = Float64(something(get(act, "survival", 100.0), 100.0)); lag = Int(something(get(act, "lag", nothing), H4_PLANT_LAG))
    lag >= 0 || error("HBAD4P: a planting's lag must be 0 or more years")
    for u in units
      gone[u] > 0 && continue
      us = syms
      if isempty(us)                                                         # no species given: the one most planted in the unit's ecoregion
        code = get(H4_PLANT_SPCD, meta[u].l3, 131); haskey(symof, code) || (push!(warnings, "HBAD4P: a planting without a species, and the default one (FIA $code) is not in this parameter set; nothing planted"); continue)
        us = [symof[code]]
      end
      for sym in us
        n = (tpa === nothing ? get(H4_PLANT_TPA, Int(get(ps.spcd, sym, 0)), 480.0) : Float64(tpa)) * clamp(surv, 0, 100) / 100
        n > 0 || continue
        lag == 0 ? _h4_plant!(ps, stands[u], sym, n, 100.0) : (push!(pending[u], (lag, String(sym), n)); stands[u].planted = true)
      end
    end
  end
  # a clearcut ends what the stand was: it is no planted stand any more (a planting that follows makes it one again) and the seedings on their way are gone
  function cleared!(u, act, r3)                                              # judged by what the cut left, not by how the action is written (the page always sends size and age ranges): something was taken and no tree of 1 inch stands
    (String(get(get(act, "removal", Dict{String,Any}()), "type", "")) == "clearcut" && any(>(0), r3) && isempty(_h4_cells(set, stands[u]))) && (stands[u].planted = false; empty!(pending[u]))
    nothing
  end
  function grow!(c)                                                          # one cycle's growth; the trees of a seeding enter in the year they reach 1 in
    left = period
    while left > 0
      due = minimum((p[1] for u in 1:nu for p in pending[u]); init=left); step = min(left, due)
      _h4_grow!(set, P, tabs, stands, step, [W[u][c] for u in 1:nu], Wn, [T[u][c] for u in 1:nu], [C[u][c] for u in 1:nu]; Q=Qs); left -= step
      for u in 1:nu; gone[u] > 0 && empty!(stands[u].atoms); end            # land that left forest grows no trees (the kernel's recruits there are dropped)
      for u in 1:nu
        isempty(pending[u]) && continue
        keep = Tuple{Int,String,Float64}[]
        for (y, sym, n) in pending[u]; y <= step ? _h4_plant!(ps, stands[u], sym, n, 100.0) : push!(keep, (y - step, sym, n)); end
        pending[u] = keep
      end
    end
  end
  # the harvest generators (scenario_rx.jl, scenario_bau.jl), as the other engines run them: the stand table gives the state, a cutting is a removal
  # on the stand, a planting after a clearcut is a seeding event (HBAD4P+S)
  let given = Dict(String(x.cn) => x for x in plots)                        # the kernel grows a planted stand as one: the plot's own word or a draw from its chance, the same draw the harvest generators make
    for u in 1:nu; stands[u].planted = _unit_planted(get(given, String(meta[u].cn), nothing), nothing, seed); end
  end
  bact = _bau_action(plan); rx = nothing; bau = nothing; umeta = [merge(m, (gen=true,)) for m in meta]      # (`gen`: a stand of a map, no inventory record)
  clean(d) = Dict{String,Any}(k => (v isa AbstractFloat && isnan(v) ? nothing : v) for (k, v) in d)
  cut!(u, a) = (gone[u] > 0 && return nothing; r3 = _h4_remove!(ps, stands[u], a, key -> true); rem[u] .+= r3; cleared!(u, a, r3); nothing)
  if bact !== nothing && String(bact["kind"]) == "rx_harvest"
    rxm = rx_model(ps.scen, bact); start = [_h4_harvest_state(ps, st, :rx) for st in stands]; runits = rx_units(ps, rxm, bact, umeta, plots, start, warnings; seed=seed)
    rx = (model=rxm, units=runits, log=Any[], groups=bau_groups(plots, umeta), known=Dict{Int,String}(Int(v) => String(k) for (k, v) in ps.spcd if Int(v) > 0),
          start=[clean(merge(Dict{String,Any}(String(k) => v for (k, v) in pairs(start[u])), Dict{String,Any}("stand_age" => runits[u].age, "forest_type" => runits[u].forest_type,
                       "planted" => runits[u].planted, "owner" => runits[u].owner, "reserved" => runits[u].reserved, "state" => runits[u].state))) for u in 1:nu])
    ned = sum(length(v) for v in values(rxm.about["edited"]); init=0)
    push!(warnings, "harvest prescriptions are experimental: stands are cut at random at the yearly rates of the first rule of their owner class they meet " *
                    "(rules fitted to FIA remeasurements, $(rxm.about["region"]); conv/DECISIONS.md C34)" * (ned > 0 ? "; $ned rule(s) of this run were edited" : "") *
                    "; with HBAD4P a planted clearcut shows its trees $(H4_PLANT_LAG) years later, at 1 inch")
  elseif bact !== nothing
    start = [_h4_harvest_state(ps, st, :bau) for st in stands]; bunits = bau_units(ps, bact, umeta, plots, start, warnings; seed=seed)
    bau = (model=bau_model(ps.scen, bunits), units=bunits, log=Any[], groups=bau_groups(plots, umeta),
           start=[clean(merge(Dict{String,Any}(String(k) => v for (k, v) in pairs(start[u])), Dict{String,Any}("stand_age" => bunits[u].age, "forest_type" => bunits[u].forest_type,
                        "planted" => bunits[u].planted, "owner" => bunits[u].owner, "site_class" => bunits[u].site_class))) for u in 1:nu])
    push!(warnings, bau_said(bau.model) * "; with HBAD4P a planted clearcut shows its trees $(H4_PLANT_LAG) years later, at 1 inch")
  end
  function manage!(c, sms)
    for (ec, kind, act) in events
      ec == c || continue
      if kind == "rx_harvest"
        c < cycles || continue                                  # nothing follows the last row
        evs, Hs, at = rx_cycle!(rx.model, rx.units, u -> _h4_harvest_state(ps, stands[u], :rx), act, c, period, seed, rx.groups, acr, cut!, (u, a) -> plant!([u], a), rx.known, warnings)
        push!(rx.log, (cycle=c, events=evs, H=Hs, rule=at))
      elseif kind == "bau_harvest"
        c < cycles || continue
        evs, Hs = bau_cycle!(bau.model, ps, bau.units, u -> _h4_harvest_state(ps, stands[u], :bau), act, c, period, y0, seed, bau.groups, acr, cut!, (u, a) -> plant!([u], a))
        push!(bau.log, (cycle=c, events=evs, H=Hs))
      elseif kind == "plant"
        plant!(1:nu, act)
      elseif kind == "harvest"
        spf = _sel_species(get(get(act, "selection", Dict()), "species", "all"))
        ok(key) = spf === nothing || any(s -> set.keys[_h4_key(ps, s)] == key, spf)
        us = selected(act, sms, c)
        for u in us; r3 = _h4_remove!(ps, stands[u], act, ok); rem[u] .+= r3; cleared!(u, act, r3); end
        pa = get(act, "plant_after", nothing)
        pa === nothing || plant!(us, Dict{String,Any}(String(k) => v for (k, v) in pairs(pa)))
      elseif kind == "disturb"                                 # a mortality that is no cutting (a pest, a storm): the selected trees die at this share; nothing is counted as removed for use
        share = Float64(get(act, "mortality_pct", NaN)); 0 <= share <= 100 || error("disturb: mortality_pct must be between 0 and 100")
        spf = _sel_species(get(get(act, "selection", Dict()), "species", "all"))
        hit(key) = spf === nothing || any(s -> set.keys[_h4_key(ps, s)] == key, spf)
        kill = merge(Dict{String,Any}(String(k) => v for (k, v) in pairs(act)), Dict{String,Any}("removal" => Dict{String,Any}("type" => "percent_biomass", "value" => share)))
        for u in selected(act, sms, c); _h4_remove!(ps, stands[u], kill, hit); end      # (stands.min_host_ba: only stands that hold that much of the selected trees: a pest's hazard grows with its host's density)
      elseif kind == "land_use_change"                         # forest land lost: each stand still forest leaves it with the chance of the cycle's years at the yearly rate; its trees go with it (not counted as a harvest)
        c < cycles || continue                                 # nothing follows the last row
        rate = Float64(get(act, "rate_pct_per_year", NaN)); 0 <= rate <= 100 || error("land_use_change: rate_pct_per_year must be between 0 and 100")
        chance = 1 - (1 - rate / 100)^period
        for u in 1:nu
          (gone[u] == 0 && rand(RNGType(hash((Int(seed), c, meta[u].plot_id, :land_use_change)) % UInt32)) < chance) || continue
          gone[u] = y0[u] + c * period; empty!(stands[u].atoms); empty!(pending[u]); stands[u].planted = false
          rx === nothing || (rx.units[u].reserved = true)      # the prescriptions cut no land that left forest (their log lists it with the reserved land); the survival model's draws may still name it: nothing is cut there
        end
      end
    end
  end
  for c in 0:cycles
    c > 0 && grow!(c)
    sms = [_h4_summary(ps, st) for st in stands]
    manage!(c, sms)
    for u in 1:nu
      sm = sms[u]; r_ = rem[u]; t = c * period
      push!(mets[u], SCMetrics(y0[u] + t, sm.ba, sm.tpa, sm.qmd, sm.tcuft, sm.bdft, r_[2], r_[3], sm.c_ag * (1 + SC_ROOT_FRAC), sm.c_ag, r_[1] * SC_CARBON * 0.01, sm.agb))
      dists[u][y0[u] + t] = sm.dist; fill!(r_, 0.0)
    end
    progress === nothing || progress(c, cycles)
  end
  (bau === nothing || bau_out === nothing) || merge!(bau_out, _bau_log(bau.model, bact, bau.log, [m.cn for m in meta], acr, period, bau.start))
  (rx === nothing || bau_out === nothing) || merge!(bau_out, _rx_log(rx.model, bact, rx.log, [m.cn for m in meta], acr, period, rx.start, rx.units))
  spsym = Dict{Int16,String}(Int16(v) => k for (k, v) in ps.spcd)
  for u in 1:nu; results[meta[u].cn] = (status="ok", message=gone[u] > 0 ? "left forest after $(gone[u]) (land-use change)" : "", metrics=mets[u], dist=dists[u], spsym=spsym); end
  any(>(0), gone) && push!(warnings, "land-use change: $(count(>(0), gone)) of $nu stands, $(round(sum(acr[gone .> 0]); digits=1)) of $(round(sum(acr); digits=1)) acres, left forest in this run; their rows are empty from then on")
  results, unique(warnings)
end
