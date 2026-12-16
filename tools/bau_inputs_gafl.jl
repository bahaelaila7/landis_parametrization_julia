# What the engine tells the Georgia and Florida survival model of a stand, against what the model was fitted on (conv results/survival_table/table.parquet: the first visit of each interval).
#   source wt_env.sh; ./julia_gdal.sh --project=. --threads=1 tools/bau_inputs_gafl.jl [visits]      -> results/bau_inputs_gafl.json, exit code 1 when missed
# Set beforehand, as for the eight States' file (bau_verify.jl): the chance of any cutting in five years from the engine's state and from the inventory's record of the same visit: correlation 0.9
# or more, means within 10 %. Each kind's rates are reported too. Sums and medians only: no plot is named.
using Pan, DuckDB, DataFrames, JSON3, Statistics
const P = Pan; const N = isempty(ARGS) ? 1200 : parse(Int, ARGS[1]); const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const SCEN = P.ScenarioConfig(); const TRUTH = get(ENV, "PAN_TRUTH_DB", joinpath(ROOT, "FIA", "truth", "fia_truth_r4.duckdb")); const TABLE = get(ENV, "SURVIVAL_TABLE", joinpath(ROOT, "conv", "results", "survival_table", "table.parquet"))
num(x) = ismissing(x) ? NaN : Float64(x); m = P.load_bau_model(P.BAU_GAFL); ENV["PAN_BAU_MODEL"] = P.BAU_GAFL
con = DBInterface.connect(DuckDB.DB()); DBInterface.execute(con, "ATTACH '$TRUTH' AS t (READ_ONLY)"); DBInterface.execute(con, "ATTACH '$(SCEN.fia_db)' AS f (READ_ONLY)")
G = "CASE spcd WHEN 131 THEN 'loblolly pine' WHEN 111 THEN 'slash pine' WHEN 121 THEN 'longleaf pine' WHEN 611 THEN 'sweetgum' ELSE CASE WHEN sftwd_hrdwd = 'S' THEN 'other softwood' WHEN spcd BETWEEN 800 AND 899 THEN 'oak' ELSE 'other hardwood' END END"
v = DataFrame(DBInterface.execute(con, """
  WITH g AS (SELECT statecd, unitcd, countycd, plot, condid, invyr, $G grp, sum(dia * dia) w, sum(dia * dia * ht) / sum(dia * dia) h FROM t.tree_trajectories WHERE intro_type = 'real' AND dia >= 5 GROUP BY ALL),
       l AS (SELECT *, w / sum(w) OVER (PARTITION BY statecd, unitcd, countycd, plot, condid, invyr) s, row_number() OVER (PARTITION BY statecd, unitcd, countycd, plot, condid, invyr ORDER BY w DESC, grp) k FROM g)
  SELECT CAST(p.CN AS VARCHAR) cn, x.*, coalesce(l.grp, 'none') lead_group, coalesce(l.s, 0) leading_share, coalesce(l.h, 0) leading_height
  FROM (SELECT DISTINCT ON (statecd, unitcd, countycd, plot, prev_invyr) * FROM '$TABLE' WHERE area_share >= 0.999 AND prev_invyr BETWEEN 2005 AND 2019 ORDER BY statecd, unitcd, countycd, plot, prev_invyr, prev_condid) x
  JOIN f.PLOT p ON (p.STATECD, p.UNITCD, p.COUNTYCD, p.PLOT, p.INVYR) = (x.statecd, x.unitcd, x.countycd, x.plot, x.prev_invyr)
  LEFT JOIN l ON l.k = 1 AND (l.statecd, l.unitcd, l.countycd, l.plot, l.condid, l.invyr) = (x.statecd, x.unitcd, x.countycd, x.plot, x.prev_condid, x.prev_invyr)
  ORDER BY hash(x.statecd, x.unitcd, x.countycd, x.plot, x.prev_invyr) LIMIT $N"""))
ps = P.load_paramset(read(joinpath(@__DIR__, "..", "results", "params_yaml", "r4_hbad2_v2j.yaml"), String), SCEN); lg = Dict{String,Any}()
act = Dict{String,Any}("kind" => "bau_harvest", "owner" => "recorded", "reserved" => "recorded", "diagnostics" => true)
res, _ = redirect_stderr(devnull) do; P.run_scenario(ps, [(cn=c, acres=1.0) for c in v.cn], Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[act]); bau_out=lg); end
function H(r)
  x = Dict{String,Any}("ba" => num(r.ba), "tree_dia" => num(r.tree_dia), "tree_height" => num(r.tree_height), "softwood_share" => num(r.softwood_share), "site_class" => num(r.site_class), "forest_type" => String(r.forest_type),
    "planted" => Bool(r.planted), "cut_before" => Bool(r.cut_before), "disturbed_before" => Bool(r.disturbed_before), "owner" => String(r.owner), "reserved" => Bool(r.reserved), "lat" => num(r.lat), "lon" => num(r.lon),
    "leading" => String(r.lead_group), "leading_share" => num(r.leading_share), "leading_ba" => num(r.leading_share) * num(r.ba), "leading_height" => num(r.leading_height))
  [sum(exp(P.bau_static(m.kinds[k], x) + P._bau_along(m.kinds[k].age, num(r.stand_age) + y + 0.5) + P.bau_year(m.kinds[k], nothing, "recent", 0.0)) for y in 0:4) for k in m.order]
end
rows = [(r, lg["start"][r.cn]) for r in eachrow(v) if haskey(res, r.cn) && res[r.cn].status == "ok" && haskey(lg["start"], r.cn) && res[r.cn].metrics[1].year in (r.start_year, r.prev_invyr)]
hi = [H(r) for (r, _) in rows]; he = [Float64.(collect(s["H"])) for (_, s) in rows]; pi_, pe = [-expm1(-sum(h)) for h in hi], [-expm1(-sum(h)) for h in he]
small = [num(r.leading_share) == 0 for (r, _) in rows]; ratio(i, s=trues(length(rows))) = round(sum(h[i] for (h, q) in zip(he, s) if q) / sum(h[i] for (h, q) in zip(hi, s) if q); digits=3)
NAME = Dict("tree_dia" => "all_dia", "tree_height" => "all_height", "softwood_share" => "all_softwood")      # (the state holds both definitions; this model reads the trees of 1 inch and more)
inp(n, c) = (n = get(NAME, n, n); q = [(Float64(s["inputs"][n]), num(r[c])) for (r, s) in rows if s["inputs"][n] !== nothing && !isnan(num(r[c]))]; Dict("visits" => length(q), "median difference" => round(median(abs(a - b) for (a, b) in q); digits=3), "engine mean over inventory mean" => round(mean(first.(q)) / mean(last.(q)); digits=3), "correlation" => round(cor(first.(q), last.(q)); digits=3)))
out = Dict("visits" => length(rows), "of" => nrow(v), "any cutting in five years: correlation" => round(cor(pe, pi_); digits=3), "any cutting in five years: engine mean over inventory mean" => round(mean(pe) / mean(pi_); digits=3),
  "rates, engine over inventory" => Dict(k => ratio(i) for (i, k) in enumerate(m.order)), "stands without a tree of 5 in" => Dict("visits" => sum(small), (sum(small) > 20 ? [k => ratio(i, small) for (i, k) in enumerate(m.order)] : [])...),
  "the same leading group" => round(mean(String(s["inputs"]["leading"]) == String(r.lead_group) for (r, s) in rows); digits=3), "inputs" => Dict(n => inp(n, Symbol(n)) for n in ("ba", "tree_dia", "tree_height", "softwood_share", "leading_share", "leading_height")))
out["met"] = out["any cutting in five years: correlation"] >= 0.9 && 0.9 <= out["any cutting in five years: engine mean over inventory mean"] <= 1.1
open(joinpath(@__DIR__, "..", "results", "bau_inputs_gafl.json"), "w") do io; JSON3.pretty(io, out); end; println(JSON3.write(out)); exit(out["met"] ? 0 : 1)
