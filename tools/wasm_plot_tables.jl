# The browser engine's inventory plot table (docs/WASM_ENGINES.md "Tables", plots/<part>): for a list of FIA PLOT.CN, what the scenario run takes from the
# database per plot, as the Julia reads it: `load_scenario_plots` (visit, cohorts, site class, ecoregion, PLOT.LAT), the TreeMap donor of a plot without
# curated cohorts (`_donor_map`) and the donor's own record, `bau_records` (the crew's record the harvest generators read) and the PnET plot soil
# (`load_plot_soil`, by the plot's key). Published coordinates only (PLOT.LAT / LON); nothing of the location posterior. The database is opened read-only.
#   cd <worktree> && source ./wt_env.sh && ./julia_gdal.sh --project=. --threads=1 tools/wasm_plot_tables.jl <file of CNs, one a line> <out.json>
# Data paths: the PAN_* variables (ScenarioConfig), as for the worker. `plot_table(scen, cns)` is what wasm/golden/make.jl calls.
using Pan, JSON3, Dates, DuckDB, DataFrames
const _P = Pan

"PLOT.LON of each CN (published, fuzzed coordinates; `load_scenario_plots` keeps only the latitude)."
function _plot_lon(scen, cns)
  db = DuckDB.DB(); con = DuckDB.DBInterface.connect(db); out = Dict{String,Float64}()     # in memory, the FIA database attached read-only
  DuckDB.execute(con, "ATTACH '$(_P.PanCore.sql_quote_path(scen.fia_db))' AS src (READ_ONLY)")
  try
    DuckDB.register_data_frame(con, DataFrame(cn=unique(cns)), "req_cns")
    for r in eachrow(DataFrame(DuckDB.DBInterface.execute(con, "SELECT p.CN cn, p.LON lon FROM src.PLOT p JOIN req_cns r ON p.CN = r.cn")))
      out[String(r.cn)] = ismissing(r.lon) ? NaN : Float64(r.lon)
    end
  finally
    DuckDB.DBInterface.close!(con); DuckDB.close(db)
  end
  out
end

_num(x) = (x isa Real && isfinite(x)) ? Float64(x) : nothing

"The table (a Dict ready for JSON) of the plots `cns` and of their donors. A CN not in PLOT is left out (the engine reads it as Julia does: no data)."
function plot_table(scen, cns::Vector{String})
  cns = unique(cns)
  info = [r for r in _P.load_scenario_plots(scen, cns) if !isempty(r.key)]
  dm = _P._donor_map(scen); ok = Set(r.cn for r in info if r.status == "ok")
  donors = Dict(c => dm[c] for c in cns if haskey(dm, c) && !(c in ok))          # a plot without curated cohorts (or not in PLOT) and its donor
  dcns = [c for c in unique(collect(values(donors))) if !any(r -> r.cn == c, info)]
  all_ = vcat(info, isempty(dcns) ? Any[] : [r for r in _P.load_scenario_plots(scen, dcns) if !isempty(r.key)])
  rec = _P.bau_records(scen, String[r.cn for r in all_]); lon = _plot_lon(scen, String[r.cn for r in all_])
  soil = isfile(scen.soil_csv) ? _P.PnETPlugin.load_plot_soil(scen.soil_csv) : Dict()
  plots = Dict{String,Any}()
  for r in all_
    k = Tuple(parse.(Int, split(r.key, "_"))); sv = get(soil, k, nothing); b = get(rec, r.cn, nothing)
    plots[r.cn] = Dict{String,Any}("key" => r.key, "status" => r.status, "measdate" => string(r.measdate), "l3" => r.l3, "l4" => r.l4, "siteclcd" => r.siteclcd,
      "lat" => _num(r.lat), "lon" => _num(get(lon, r.cn, NaN)),
      "soil" => sv === nothing ? nothing : [sv.soil_por, sv.soil_fc, sv.soil_wp, sv.soil_rd],
      "cohorts" => [[String(c.sym), Int(c.age), Float64(c.agb)] for c in eachrow(r.cohorts)],
      "record" => b === nothing ? nothing : Dict{String,Any}("stand_age" => _num(b.stand_age), "planted" => b.planted, "forest_type" => b.forest_type, "cut_before" => b.cut_before,
        "disturbed_before" => b.disturbed_before, "owner" => b.owner, "reserved" => b.reserved, "lat" => _num(b.lat), "lon" => _num(b.lon)))
  end
  Dict{String,Any}("format" => 1, "plots" => plots, "donors" => donors)
end

if abspath(PROGRAM_FILE) == @__FILE__
  length(ARGS) == 2 || error("usage: wasm_plot_tables.jl <file of CNs> <out.json>")
  cns = String[strip(l) for l in eachline(ARGS[1]) if !isempty(strip(l))]
  t = plot_table(_P.ScenarioConfig(), cns)
  open(ARGS[2], "w") do io; JSON3.write(io, t); end
  println(length(t["plots"]), " plots (", length(t["donors"]), " donors named) -> ", ARGS[2])
end
