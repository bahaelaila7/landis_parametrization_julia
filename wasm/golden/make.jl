# The golden cases of the browser engine (docs/WASM_ENGINES.md "How equality is shown"): the Julia of this branch run on a list of requests, and kept
# as wasm/golden/cases/<name>.json.gz = {"name", "op", "yaml" (a table name of the parameter set), "request" (as the Rust side gets it: soil and site
# class resolved per plot), "answer" (as tools/pan_worker.jl op_simulate writes it, numbers unrounded) or "error" (its text, as the worker says it)}.
# The tables the Rust side loads (pan_load) go to wasm/golden/tables/<name>[.gz].
#   cd <worktree> && source ./wt_env.sh && ./julia_gdal.sh --project=. --threads=1 wasm/golden/make.jl [case names ...]
# With names, only those cases are made again (the tables always). Data paths: the PAN_* variables as Forest Explorer's serve_pan.sh sets them,
# defaults relative to WORKSPACE (the folder holding this worktree).
#
# MORE CASES (the harvest part): put them in wasm/golden/cases_more.jl, which this file includes after its own list if it exists. It pushes onto
# CASES with `case!(name; plots, plan, yaml=K02, climate=nothing, seed=1, establishment=true)` (plots from `stands(FL, n)` / `stands(GA, n)`, or
# your own plot dicts built with `plot_of`), or `raw_case!(name, op, request)` for any other op. Each case is run here exactly as the worker runs it.
using Pan, JSON3, Dates, DuckDB, DataFrames, CSV, ArchGDAL
const P = Pan
const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", ".."))
const WS = get(ENV, "WORKSPACE", normpath(joinpath(ROOT, "..")))
for (k, v) in ("PAN_FIA_DB" => "FIA/truth/fia_truth_r4.duckdb", "PAN_CLIMATE_DB" => "pan_climate/pan_climate.duckdb", "PAN_SOIL_CSV" => "landis_region4/data_r4/plot_soil_r4.csv",
               "PAN_CO2_CSV" => "landis_region4/data_r4/co2_annual.csv", "PAN_SOLUS" => "SOLUS/SOLUS100")
  haskey(ENV, k) || (ENV[k] = joinpath(WS, v))
end
const SCEN = P.ScenarioConfig()
const STANDS = get(ENV, "GOLDEN_STANDS", joinpath(WS, "standmap", "data", "fe_staging", "stands_gaflj"))
const L4SHP = get(ENV, "ECO_L4_SHP", joinpath(WS, "EPA_ECOREGIONS", "us_eco_l4", "us_eco_l4_no_st.shp"))
const K02 = "gafl_hbad4p_h33s2_k02.yaml"; const WARM = "gafl_hbad4p.yaml"
const YAMLS = Dict(K02 => joinpath(WS, "landis_hbad4", "results", "hbad4p", "roster", K02), WARM => joinpath(ROOT, "results", "params_yaml", WARM))
const OUT = joinpath(HERE, "cases"); const TAB = joinpath(HERE, "tables"); mkpath(OUT); mkpath(TAB)
const FL = "12003"; const GA = "13281"        # Baker County, Florida (Southern Coastal Plain); Towns County, Georgia (Blue Ridge)

enc(x::AbstractFloat) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Inf" : "-Inf") : Float64(x)
enc(x::AbstractDict) = Dict{String,Any}(string(k) => enc(v) for (k, v) in x)
enc(x::NamedTuple) = Dict{String,Any}(string(k) => enc(v) for (k, v) in pairs(x))
enc(x::Union{AbstractVector,Tuple}) = Any[enc(v) for v in x]
enc(x::Symbol) = string(x)
enc(x) = x
function gzsave(path, bytes::Vector{UInt8})
  open(path * ".tmp", "w") do io; write(io, bytes); end
  run(pipeline(`gzip -n -9 -c $(path * ".tmp")`; stdout=path * ".gz")); rm(path * ".tmp")
end

# ---------------------------------------------------------------- the stands: rows [sym, age, tph, qmd_cm, ht_m, cr], centres (public polygon centres), L4 there
const _COUNTY = Dict{String,Any}()
county(c) = get!(_COUNTY, c) do
  j = JSON3.read(read(joinpath(STANDS, c * "_cohorts.ae.json"), String)); g = JSON3.read(read(joinpath(STANDS, c * ".geojson"), String))
  props = Dict(Int(f.properties.stand_id) => f.properties for f in g.features)
  (stands=Dict(parse(Int, String(k)) => v for (k, v) in pairs(j.stands)), records=Dict(parse(Int, String(k)) => v for (k, v) in pairs(get(j, :records, (;)))), props=props)
end
function l4_at(lon, lat)
  ArchGDAL.read(L4SHP) do ds
    lyr = ArchGDAL.getlayer(ds, 0); src = ArchGDAL.importEPSG(4326; order=:trad); dst = ArchGDAL.importWKT(ArchGDAL.toWKT(ArchGDAL.getspatialref(lyr)))
    p = ArchGDAL.createpoint(lon, lat); ArchGDAL.createcoordtrans(ct -> ArchGDAL.transform!(p, ct), src, dst)
    x, y = ArchGDAL.getx(p, 0), ArchGDAL.gety(p, 0); ArchGDAL.setspatialfilter!(lyr, x - 1, y - 1, x + 1, y + 1)
    for f in lyr; ArchGDAL.contains(ArchGDAL.getgeom(f), p) && return string(ArchGDAL.getfield(f, "NA_L3CODE"), ".", ArchGDAL.getfield(f, "US_L4CODE")); end
    ""
  end
end
const _L4 = Dict{Tuple{Float64,Float64},String}()
"A map stand as Forest Explorer's request holds it (src/Server.jl _gen_stand, src/PanEngine.jl _plot_records); soil and site class resolved here."
function plot_of(c, id)
  C = county(c); p = C.props[id]; rows = get(C.stands, id, Any[]); rec = get(C.records, id, nothing)
  lon = Float64(p.lon); lat = Float64(p.lat); l4 = get!(() -> l4_at(lon, lat), _L4, (lon, lat))
  d = Dict{String,Any}("cn" => "stand:$(id)", "acres" => Float64(p.area_ha) * 1e4 / 4046.8564224, "stand" => string(id), "l4" => l4, "lon" => lon, "lat" => lat,
                       "cohorts" => [Dict{String,Any}("sym" => String(r[1]), "age" => Float64(r[2]), "tph" => Float64(r[3]), "qmd_cm" => Float64(r[4]), "ht_m" => Float64(r[5]), "cr" => Float64(r[6])) for r in rows])
  rec === nothing || (haskey(rec, :age) && (d["stand_age"] = Float64(rec.age)); haskey(rec, :planted_chance) && (d["planted_chance"] = Float64(rec.planted_chance)))
  d
end
"`n` stands of a county spread over its ids (every one with trees but the first bare one found, kept as the last)."
function stands(c, n; bare=true)
  C = county(c); ids = sort(collect(keys(C.props))); out = Int[]
  for i in 1:n - (bare ? 1 : 0); push!(out, ids[1 + round(Int, (i - 1) * (length(ids) - 1) / max(n - 1, 1))]); end
  if bare
    b = findfirst(id -> isempty(get(C.stands, id, Any[])), ids); b === nothing || push!(out, ids[b])
  end
  [plot_of(c, id) for id in unique(out)]
end
"Soil (SOLUS at the plot's place: [saturation, 33 kPa, 1500 kPa, rooting depth mm]) and site class (the vote of the nearest FIA plots) resolved per plot, as the engine reads them."
function resolve!(plots)
  loc = [i for (i, x) in enumerate(plots) if isfinite(Float64(something(get(x, "lon", NaN), NaN)))]
  so = P.soil_at(SCEN, Float64[plots[i]["lon"] for i in loc], Float64[plots[i]["lat"] for i in loc])
  for x in plots; x["soil"] = nothing; end
  for (k, i) in enumerate(loc); v = so[k]; plots[i]["soil"] = v === nothing ? nothing : [v.soil_por, v.soil_fc, v.soil_wp, v.soil_rd]; end
  for x in plots
    l4 = String(something(get(x, "l4", ""), "")); l3 = isempty(l4) ? "" : P.l3_of_l4(l4)
    sc = isempty(l3) ? 0 : P.site_class_at(SCEN, l3, Float64(something(get(x, "lon", NaN), NaN)), Float64(something(get(x, "lat", NaN), NaN)))
    x["site_class"] = sc > 0 ? sc : nothing
  end
  plots
end

# ---------------------------------------------------------------- the worker's ops (tools/pan_worker.jl, unchanged but for the rounding of `seconds`)
_plots(req) = [(cn=String(p["cn"]), acres=Float64(get(p, "acres", 1.0)), l4=String(something(get(p, "l4", ""), "")), cohorts=get(p, "cohorts", nothing),
                owner=get(p, "owner", nothing), reserved=get(p, "reserved", nothing), stand=get(p, "stand", nothing),
                state=get(p, "state", nothing), planted=get(p, "planted", nothing), forest_type=get(p, "forest_type", nothing), stand_age=get(p, "stand_age", nothing), planted_chance=get(p, "planted_chance", nothing),
                lon=Float64(something(get(p, "lon", NaN), NaN)), lat=Float64(something(get(p, "lat", NaN), NaN))) for p in req["plots"]]
_d(x) = x isa JSON3.Object ? Dict{String,Any}(String(k) => _d(v) for (k, v) in pairs(x)) : x isa JSON3.Array ? Any[_d(v) for v in x] : x
function op_simulate(ps, req)
  plots = _plots(req); plan = req["plan"]; climate = get(req, "climate", nothing); bau = Dict{String,Any}()
  res, warns = P.run_scenario(ps, plots, plan; climate=climate, seed=Int(get(req, "seed", 1)), bau_out=bau, establishment=Bool(get(req, "establishment", true)))
  out = Dict{String,Any}()
  for (cn, r) in res
    out[cn] = (status=r.status, message=r.message,
      metrics=[(year=m.year, ba=m.ba, tpa=m.tpa, qmd=m.qmd, tcuft=m.tcuft, bdft=m.bdft, rem_tcuft=m.rem_tcuft, rem_bdft=m.rem_bdft,
                carbon_total=m.carbon_total, carbon_live_ag=m.carbon_live_ag, carbon_removed=m.carbon_removed, agb=m.agb) for m in r.metrics],
      dist=Dict(string(y) => [[Int(k[1]), k[2], v[1], v[2]] for (k, v) in d] for (y, d) in r.dist), spsym=Dict(string(k) => v for (k, v) in r.spsym))
  end
  approx = "Pan volumes: FIA Region-4 species equations at each cohort's QMD and height (total-stem ft³; board feet International ¼-inch); carbon_total = live above + belowground (roots $(P.SC_ROOT_FRAC)×AG); no dead-wood pools"
  (plots=out, warnings=vcat(warns, [approx]), engine_info=(params_name=ps.meta.name, plugin=ps.meta.plugin, params_id=ps.id), bau=(isempty(bau) ? nothing : bau))
end
describe(ps) = (params_id=ps.id, plugin=ps.meta.plugin, name=ps.meta.name, description=ps.meta.description, n_species=length(ps.params.SPECIES_LIST), n_ecos=length(ps.params.ECO_LIST),
                region=ps.meta.region, provenance=ps.meta.provenance, species=String.(ps.params.SPECIES_LIST), ecos=String.(ps.params.ECO_LIST), warnings=ps.meta.warnings)

# ---------------------------------------------------------------- the cases
const CASES = Any[]
case!(name; plots, plan, yaml=K02, climate=nothing, seed=1, establishment=true) =
  push!(CASES, (name=name, op="simulate", yaml=yaml, request=Dict{String,Any}("op" => "simulate", "plugin" => "hbad4p", "plots" => plots, "plan" => plan,
                "climate" => climate, "seed" => seed, "establishment" => establishment)))
raw_case!(name, op, request; yaml=K02) = push!(CASES, (name=name, op=op, yaml=yaml, request=request))
A(kind; kw...) = Dict{String,Any}("kind" => kind, (String(k) => v for (k, v) in kw)...)
plan(cycles, period, acts...) = Dict{String,Any}("cycles" => cycles, "period" => period, "actions" => Any[acts...])

function build_cases()
  fl = resolve!(stands(FL, 40)); ga = resolve!(stands(GA, 40)); fl10 = fl[1:10]; ga8 = ga[1:8]
  case!("grow_fl"; plots=fl, plan=plan(10, 5))
  case!("grow_ga_warm"; plots=ga, plan=plan(10, 5), yaml=WARM)
  case!("grow_ga_noestab"; plots=ga[1:20], plan=plan(6, 5), establishment=false, seed=7)
  # every kind of action, selection and direction
  case!("act_harvest"; plots=fl[1:20], plan=plan(6, 5,
    A("harvest"; cycle=1, selection=Dict("species" => "PIEL, pita", "dbh_lo" => 3.0, "dbh_hi" => 30.0), removal=Dict("type" => "residual_ba", "value" => 40.0, "direction" => "below")),
    A("harvest"; cycle=2, selection=Dict("species" => "all", "age_lo" => 10, "age_hi" => 60), removal=Dict("type" => "residual_tpa", "value" => 150.0, "direction" => "above"),
      stands=Dict("rank" => "random", "area_pct" => 50)),
    A("harvest"; cycle=3, removal=Dict("type" => "residual_sdi", "value" => 120.0, "direction" => "proportional"), stands=Dict("rank" => "max_biomass", "area_pct" => 30)),
    A("harvest"; cycle=4, removal=Dict("type" => "percent_biomass", "value" => 35.0), stands=Dict("rank" => "oldest", "area_pct" => 40, "area_pct_of" => "eligible", "min_host_ba" => 20.0)),
    A("harvest"; cycle=5, removal=Dict("type" => "clearcut"), stands=Dict("rank" => "random", "area_pct" => 25), plant_after=Dict("species" => "PITA", "tpa" => 600, "survival" => 80))))
  case!("act_thin_plant"; plots=ga[1:20], plan=plan(8, 5,
    A("thin"; cycle=1, metric="BA", target=60.0, direction="below", species="all"),
    A("thin"; cycle=2, metric="TPA", target=200.0, direction="above", dbh_lo=2.0),
    A("thin"; cycle=3, metric="SDI", target=150.0, direction="proportional"),
    A("thin"; cycle=4, metric="BA", target=0.0),
    A("plant"; cycle=4, species="PITA,QUAL", tpa=300, survival=90, lag=0),
    A("plant"; cycle=5),
    A("harvest"; cycle=2, repeat_every=2, until_cycle=6, selection=Dict("dbh_lo" => 8.0), removal=Dict("type" => "residual_ba", "value" => 70.0, "direction" => "above"),
      stands=Dict("rank" => "random", "area_pct" => 60, "area_pct_of" => "eligible"))), seed=3)
  case!("act_disturb_luc"; plots=fl[11:30], plan=plan(8, 5,
    A("disturb"; cycle=1, mortality_pct=30, selection=Dict("species" => "PIEL"), stands=Dict("min_host_ba" => 10.0, "host_species" => "PIEL,PITA", "host_dbh_lo" => 5.0)),
    A("disturb"; cycle=3, mortality_pct=60, stands=Dict("rank" => "random", "area_pct" => 30)),
    A("land_use_change"; rate_pct_per_year=2.0),
    A("harvest"; cycle=6, removal=Dict("type" => "clearcut"), plant_after=Dict("lag" => 2)),
    A("plant"; cycle=7, species="PIPA2", lag=1)), seed=11)
  # every climate form
  case!("clim_changes"; plots=fl10, plan=plan(6, 10), climate=Dict("baseline" => Dict("mode" => "forecast"), "co2" => Dict("mode" => "ssp585"),
    "changes" => Any[Dict("var" => "tmean", "kind" => "add", "value" => 2.0, "shape" => "ramp", "start_year" => 2030, "end_year" => 2070),
                     Dict("var" => "ppt", "kind" => "mul", "value" => -15.0, "months" => [6, 7, 8], "start_year" => 2026),
                     Dict("var" => "tmax", "kind" => "add", "value" => 1.0, "shape" => "step", "start_year" => 2040)]))
  case!("clim_repeat"; plots=ga8, plan=plan(6, 5), climate=Dict("baseline" => Dict("mode" => "repeat", "T" => 20), "co2" => Dict("mode" => "linear", "rate_ppm_per_yr" => 3.0), "changes" => Any[]))
  case!("clim_average"; plots=fl10, plan=plan(5, 5), climate=Dict("baseline" => Dict("mode" => "average", "T" => 30, "K" => 3), "co2" => Dict("mode" => "ssp245")))
  case!("clim_average_k1"; plots=ga8, plan=plan(5, 5), climate=Dict("baseline" => Dict("mode" => "average", "T" => 15, "K" => 1), "co2" => Dict("mode" => "constant"),
    "changes" => Any[Dict("var" => "ppt", "kind" => "add", "value" => 5.0, "shape" => "ramp", "start_year" => 2025, "end_year" => 2025)]))
  # stands without trees, without soil, outside the region, without a place
  odd = deepcopy(fl[1:6])
  odd[2]["lon"] = nothing; odd[2]["lat"] = nothing; odd[2]["soil"] = nothing       # a place by its L4 only: no soil, no latitude
  odd[3]["l4"] = "8.1.1.83b"                                                        # outside the parameter set's region
  odd[4]["l4"] = ""                                                                 # no place
  odd[5]["cohorts"] = Any[]                                                         # no trees
  odd[6]["cohorts"] = Any[Dict("sym" => "ZZZZ", "age" => 3.0, "tph" => 900.0, "qmd_cm" => 1.5, "ht_m" => nothing, "cr" => nothing),
                          Dict("sym" => "pinus", "age" => 12.0, "tph" => 300.0, "qmd_cm" => 9.0, "ht_m" => nothing, "cr" => 0.5),
                          Dict("sym" => "QUNI", "age" => 40.0, "tph" => 0.0, "qmd_cm" => 20.0, "ht_m" => 15.0, "cr" => 0.4)]
  odd[1]["acres"] = 0.25; resolve!(odd)                                           # (soil and site class again, for the changed places)
  case!("odd_stands"; plots=odd, plan=plan(4, 5))
  # business as usual and prescriptions (the HBAD4P side of them), replicates
  own(ps, os) = (q = deepcopy(ps); for (i, x) in enumerate(q); x["owner"] = os[1 + (i - 1) % length(os)]; end; q)
  case!("bau_fl"; plots=fl[1:20], plan=plan(10, 5, A("bau_harvest"; owner="private")), seed=5)
  case!("bau_rep"; plots=own(ga[1:12], Any["private", "national forest", "state and local", nothing]), plan=plan(6, 5, A("bau_harvest"; owner="map", replicates=3, level="long_run")), seed=2)
  away = deepcopy(ga[13:18]); for x in away; x["lat"] += 1.5; end; resolve!(away)   # moved out of Georgia: the eight States' file
  case!("bau_r4"; plots=away, plan=plan(6, 5, A("bau_harvest"; owner="private", multiplier=3.0)), seed=4)
  case!("rx_fl"; plots=own(fl[21:40], Any["family", "corporate", "timber investment", "unknown", nothing, "state and local"]), plan=plan(10, 5, A("rx_harvest"; owner="map")), seed=9)
  case!("rx_rep"; plots=ga[9:20], plan=plan(6, 5, A("rx_harvest"; owner="family", replicates=2, multiplier=2.0)), seed=6)
  case!("fia_plots"; plots=Any[Dict{String,Any}("cn" => "123456789", "acres" => 3.0)], plan=plan(3, 5))
  # wrong input
  case!("err_until"; plots=fl[1:2], plan=plan(3, 5, A("harvest"; cycle=2, until_cycle=3, removal=Dict("type" => "clearcut"))))
  case!("err_disturb"; plots=fl[1:2], plan=plan(3, 5, A("disturb"; cycle=1, mortality_pct=150)))
  case!("err_rank"; plots=fl[1:2], plan=plan(3, 5, A("harvest"; cycle=1, removal=Dict("type" => "clearcut"), stands=Dict("rank" => "tallest", "area_pct" => 50))))
  case!("err_luc"; plots=fl[1:2], plan=plan(3, 5, A("land_use_change"; rate_pct_per_year=-1)))
  case!("err_lag"; plots=fl[1:2], plan=plan(3, 5, A("plant"; cycle=1, lag=-2)))
  case!("err_mix"; plots=Any[fl[1], Dict{String,Any}("cn" => "123456789", "acres" => 3.0)], plan=plan(3, 5))
  case!("err_baseline"; plots=fl[1:2], plan=plan(3, 5), climate=Dict("baseline" => Dict("mode" => "persist")))
  case!("err_change"; plots=fl[1:2], plan=plan(3, 5), climate=Dict("changes" => Any[Dict("var" => "tmean", "kind" => "mul", "value" => 5.0)]))
  # the other ops
  raw_case!("preview", "climate_preview", Dict{String,Any}("op" => "climate_preview", "plots" => vcat(fl10, ga8), "start_year" => 2020, "years" => 40,
    "climate" => Dict("baseline" => Dict("mode" => "forecast"), "co2" => Dict("mode" => "ssp245"), "changes" => Any[Dict("var" => "tmean", "kind" => "add", "value" => 1.5, "shape" => "ramp", "start_year" => 2030, "end_year" => 2050)])))
  raw_case!("load_k02", "load_params", Dict{String,Any}("op" => "load_params")); raw_case!("load_warm", "load_params", Dict{String,Any}("op" => "load_params"); yaml=WARM)
end

# ---------------------------------------------------------------- the tables
function write_tables(l4s)
  for (name, f) in (("volume_eqs.csv", SCEN.volume_eqs), ("co2.csv", SCEN.co2_csv), ("harvest_rx.json", joinpath(ROOT, "data", "harvest_rx_gafl.json")),
                    ("bau_gafl.json", joinpath(ROOT, "data", "bau_harvest_gafl.json")), ("bau_r4.json", joinpath(ROOT, "data", "bau_harvest_r4.json")),
                    ("outline.json", joinpath(ROOT, "data", "gafl_outline.json")), ("bau_verify.json", joinpath(ROOT, "results", "bau_verify.json")))
    isfile(f) && gzsave(joinpath(TAB, name), read(f))
  end
  mkpath(joinpath(TAB, "params")); for (k, f) in YAMLS; cp(f, joinpath(TAB, "params", k); force=true); end
  codes = P._species_codes(SCEN); P._gen_grp(SCEN, "PITA"); grp = P._GEN_GRP[]; spg = P._spgrp_codes(SCEN)
  ck = unique(String.(CSV.read(P.HBADPlugin.DEFAULT_COEFS_CSV, DataFrame).key)); sg = String.(CSV.read(joinpath(dirname(P.HBADPlugin.DEFAULT_COEFS_CSV), "species_group.csv"), DataFrame).species)
  keys_ = reduce(vcat, [(y = P.YAML.load_file(f); String.([r["name"] for r in get(y, "keys", get(y, "species", Any[]))])) for f in values(YAMLS)])
  syms = sort(unique(vcat(collect(keys(codes)), ck, sg, keys_)))
  pr = P.HBADPlugin.load_priors(syms; priors_csv=P.HBADPlugin.DEFAULT_PRIORS_CSV, coefs_csv=P.HBADPlugin.DEFAULT_COEFS_CSV).sp
  sp = Dict("codes" => codes, "softwood" => sort([s for (s, g) in grp if g == "S"]), "mass" => Dict(s => [pr[i].mq_a, pr[i].mq_b] for (i, s) in enumerate(syms)),
            "spgrp" => Dict(string(k) => v for (k, v) in spg))
  gzsave(joinpath(TAB, "species.json"), Vector{UInt8}(JSON3.write(sp)))
  # the HBAD v1 translation (AGB, age) -> (trees/ha, QMD, height) of the cohort engines (HBADPlugin.load_priors: its translation part), as the coefficient files give it
  dir = dirname(P.HBADPlugin.DEFAULT_COEFS_CSV); sel = Dict(String(r.item) => String(r.choice) for r in eachrow(CSV.read(joinpath(dir, "translation_selection.csv"), DataFrame)))
  tm = "tpa_" * sel["v_tpa"]; co = Dict{String,Any}()
  for r in eachrow(CSV.read(P.HBADPlugin.DEFAULT_COEFS_CSV, DataFrame))
    String(r.model) in (tm, "mq", "hcr") || continue
    get!(get!(co, String(r.key), Dict{String,Any}()), String(r.model), Dict{String,Any}())[String(r.term)] = Float64(r.value)
  end
  gzsave(joinpath(TAB, "hbad_translation.json"), Vector{UInt8}(JSON3.write(Dict("v_tpa" => sel["v_tpa"], "coefs" => co,
    "group" => Dict(String(r.species) => String(r.grp) for r in eachrow(CSV.read(joinpath(dir, "species_group.csv"), DataFrame)))))))
  mkpath(joinpath(TAB, "climate"))
  db = DuckDB.DB(SCEN.climate_db; readonly=true); con = DuckDB.DBInterface.connect(db)
  try
    for l in l4s
      A_ = fill(NaN, 12, 256, 3)
      for tbl in ("observed_monthly", "forecast_monthly")
        for r in eachrow(DataFrame(DuckDB.DBInterface.execute(con, "SELECT var, year, month, value FROM $tbl WHERE l4 = '$(replace(l, "'" => ""))' AND var IN ('tmin','tmax','ppt') AND year BETWEEN 1895 AND 2150")))
          (tbl == "observed_monthly" ? r.year <= 2024 : r.year >= 2025) || continue
          A_[Int(r.month), Int(r.year) - 1894, findfirst(==(String(r.var)), ("tmin", "tmax", "ppt"))] = Float64(r.value)
        end
      end
      all(isnan, A_) && continue                                                  # (an L4 of no climate record: a stand outside the region)
      gzsave(joinpath(TAB, "climate", l), Vector{UInt8}(reinterpret(UInt8, htol.(vec(A_)))))
    end
  finally
    DuckDB.DBInterface.close!(con); DuckDB.close(db)
  end
end

function run_case(c)
  text = read(YAMLS[c.yaml], String); req = c.request
  ans = try
    if c.op == "simulate"
      ps = P.load_paramset(text, SCEN); (answer=op_simulate(ps, _d(JSON3.read(JSON3.write(req)))),)
    elseif c.op == "climate_preview"
      r = _d(JSON3.read(JSON3.write(req)))
      (answer=P.climate_preview(SCEN, _plots(r), get(r, "climate", nothing); start_year=Int(get(r, "start_year", 2025)), years=Int(get(r, "years", 100))),)
    elseif c.op == "load_params"
      (answer=describe(P.load_paramset(text, SCEN)),)
    else
      error("unknown op $(c.op)")
    end
  catch e
    (error=sprint(showerror, e),)
  end
  d = Dict{String,Any}("name" => c.name, "op" => c.op, "yaml" => "params/" * c.yaml, "request" => req, (String(k) => v for (k, v) in pairs(ans))...)
  gzsave(joinpath(OUT, c.name * ".json"), Vector{UInt8}(JSON3.write(enc(d))))
  println(rpad(c.name, 22), haskey(ans, :error) ? "error: " * first(ans.error, 160) : "ok", "  ", filesize(joinpath(OUT, c.name * ".json.gz")), " bytes")
end

build_cases()
isfile(joinpath(HERE, "cases_more.jl")) && include(joinpath(HERE, "cases_more.jl"))
isfile(joinpath(HERE, "cases_biomass.jl")) && include(joinpath(HERE, "cases_biomass.jl"))
want = Set(ARGS)
l4s = sort(unique(String(x["l4"]) for c in CASES for x in get(c.request, "plots", Any[]) if !isempty(String(something(get(x, "l4", ""), ""))) && !isempty(P.l3_of_l4(String(x["l4"])))))
write_tables(l4s)
for c in CASES; (isempty(want) || c.name in want) && run_case(c); end
println("golden: ", sum(filesize, joinpath.(OUT, readdir(OUT))) + sum(filesize(joinpath(r, f)) for (r, _, fs) in walkdir(TAB) for f in fs), " bytes")
