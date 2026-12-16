# The business-as-usual harvest against the inventory: bars B2 and B3 of conv/DECISIONS.md, C18.
#
#   source wt_env.sh; julia --project=. --threads=4 tools/bau_verify.jl [--plots 2500] [--runs 10]      -> results/bau_verify.json, exit code 1 when a bar is missed
#
# B2, the simulator's inputs. FIA plots that are one forested condition, each at one visit: the probability of any cutting in the five
#     years after the visit, computed twice with the same model file: by the engine from its own state (basal area and the trees'
#     diameter, height and softwood share from its cohorts) and here from the inventory's record of that visit (BALIVE and the tree
#     records, as in the notebook). Asked: correlation 0.9 or more, means within 10 %.
# B3, hindcast. Plots followed for about 15 years as one forested condition, simulated from their first visit for three cycles of
#     five years under the fitted year effects and their recorded owner: the share of plots with a clearcut, with a thinning, with any
#     cutting, simulated (mean of the runs) over recorded. Asked: clearcut and thinning 0.80 to 1.25, any cutting 0.85 to 1.18, any
#     cutting by owner (private, not private) 0.75 to 1.33.
#
# Reads, read-only: the national FIA database of the engine (PAN_FIA_DB) and the truth database of Region 4
# (PAN_TRUTH_DB, default ../FIA/truth/fia_truth_r4.duckdb beside this checkout). Plots are matched on their natural key and inventory year.
using Pan, DuckDB, DataFrames, JSON3, Statistics, Dates
const P = Pan

arg(name, default) = (i = findfirst(==(name), ARGS); i === nothing ? default : parse(Int, ARGS[i + 1]))
const NPLOTS = arg("--plots", 2500); const RUNS = arg("--runs", 10)
const TRUTH = get(ENV, "PAN_TRUTH_DB", normpath(joinpath(@__DIR__, "..", "..", "FIA", "truth", "fia_truth_r4.duckdb")))
const SCEN = P.ScenarioConfig()
const YAML = get(ENV, "PAN_BAU_PARAMS", normpath(joinpath(@__DIR__, "..", "results", "params_yaml", "r4_hbad2_v2j.yaml")))
isfile(TRUTH) || error("the truth database is not at $TRUTH (PAN_TRUTH_DB)")
isfile(SCEN.fia_db) || error("the national FIA database is not at $(SCEN.fia_db) (PAN_FIA_DB)")
const KEY = "STATECD, UNITCD, COUNTYCD, PLOT"
quoted(path) = replace(path, "'" => "''")
num(x) = ismissing(x) ? NaN : Float64(x)
owner_of(code) = ismissing(code) ? "unknown" : Int(code) == 10 ? "national forest" : Int(code) == 20 ? "other federal" : Int(code) == 30 ? "state and local" : Int(code) == 40 ? "private" : "unknown"

con = DBInterface.connect(DuckDB.DB())
DBInterface.execute(con, "ATTACH '$(quoted(TRUTH))' AS t (READ_ONLY)")
DBInterface.execute(con, "ATTACH '$(quoted(SCEN.fia_db))' AS f (READ_ONLY)")
DBInterface.execute(con, """
  CREATE TEMP TABLE one AS      -- the visits at which a plot is one forested condition, with the crew's record of it
  SELECT c.STATECD, c.UNITCD, c.COUNTYCD, c.PLOT, c.INVYR, c.CONDID, c.STDAGE, c.BALIVE, c.SITECLCD, coalesce(c.STDORGCD = 1, false) planted,
         coalesce(c.RESERVCD = 1, false) reserved, c.OWNGRPCD, coalesce(g.MEANING, 'unknown') forest_type,
         coalesce(10 IN (c.TRTCD1, c.TRTCD2, c.TRTCD3), false) cut, try_cast(c.HARVEST_TYPE1_SRS AS DOUBLE) harvest_type, coalesce(c.DSTRBCD1, 0) > 0 disturbed,
         CAST(p.MEASYEAR AS INTEGER) measyear, p.LAT lat, p.LON lon,
         make_date(CAST(p.MEASYEAR AS INTEGER), CAST(coalesce(p.MEASMON, 6) AS INTEGER), CAST(coalesce(p.MEASDAY, 15) AS INTEGER)) d
  FROM t.COND c
  JOIN t.PLOT p ON (p.STATECD, p.UNITCD, p.COUNTYCD, p.PLOT, p.INVYR) = (c.STATECD, c.UNITCD, c.COUNTYCD, c.PLOT, c.INVYR)
  LEFT JOIN t.REF_FOREST_TYPE ft ON ft.VALUE = c.FORTYPCD
  LEFT JOIN t.REF_FOREST_TYPE_GROUP g ON g.VALUE = ft.TYPGRPCD
  WHERE c.COND_STATUS_CD = 1 AND c.CONDPROP_UNADJ >= 0.999 AND p.MEASYEAR IS NOT NULL AND p.LAT IS NOT NULL""")
DBInterface.execute(con, """
  CREATE TEMP TABLE trees AS    -- the notebook's tree descriptors: trees of 5 inches and more
  SELECT statecd, unitcd, countycd, plot, condid, invyr, sqrt(avg(dia * dia)) tree_dia, quantile_cont(ht, 0.8) tree_height,
         coalesce(sum(dia * dia) FILTER (WHERE sftwd_hrdwd = 'S'), 0) / sum(dia * dia) softwood_share
  FROM t.tree_trajectories WHERE intro_type = 'real' AND dia >= 5 GROUP BY ALL""")

ps = P.load_paramset(read(YAML, String), SCEN)
model = P.load_bau_model(P.BAU_R4); ENV["PAN_BAU_MODEL"] = P.BAU_R4       # (the eight States' file; Georgia and Florida's is read on held-out records, without a growth model: conv tools/survival_joint.py)
recorded = Dict{String,Any}("kind" => "bau_harvest", "owner" => "recorded", "reserved" => "recorded", "year_effects" => "calendar", "diagnostics" => true)
quiet(f) = redirect_stderr(f, devnull)           # the engine warns per plot when a visit has no curated vegetation of its own; those plots are dropped below

# ------------------------------------------------------------------------------------------------ B2
visits = DataFrame(DBInterface.execute(con, """
  SELECT CAST(fp.CN AS VARCHAR) cn, o.*, tr.tree_dia, tr.tree_height, tr.softwood_share
  FROM one o
  JOIN f.PLOT fp ON (fp.STATECD, fp.UNITCD, fp.COUNTYCD, fp.PLOT, fp.INVYR) = (o.STATECD, o.UNITCD, o.COUNTYCD, o.PLOT, o.INVYR)
  LEFT JOIN trees tr ON (tr.statecd, tr.unitcd, tr.countycd, tr.plot, tr.condid, tr.invyr) = (o.STATECD, o.UNITCD, o.COUNTYCD, o.PLOT, o.CONDID, o.INVYR)
  WHERE o.INVYR BETWEEN 2008 AND 2019
  ORDER BY hash(o.STATECD, o.UNITCD, o.COUNTYCD, o.PLOT, o.INVYR) LIMIT $NPLOTS"""))
length(unique(visits.cn)) == nrow(visits) || error("a plot visit appears twice")
log2 = Dict{String,Any}()
res2, _ = quiet() do; P.run_scenario(ps, [(cn=c, acres=1.0) for c in visits.cn], Dict{String,Any}("cycles" => 1, "period" => 5, "actions" => Any[recorded]); bau_out=log2); end

"The form's H over five years on the inventory's record of a visit."
function inventory_H(r)
  x = Dict{String,Any}("ba" => num(r.BALIVE), "tree_dia" => num(r.tree_dia), "tree_height" => num(r.tree_height), "softwood_share" => num(r.softwood_share),
    "site_class" => num(r.SITECLCD), "forest_type" => String(r.forest_type), "planted" => Bool(r.planted), "cut_before" => Bool(r.cut), "disturbed_before" => Bool(r.disturbed),
    "owner" => owner_of(r.OWNGRPCD), "reserved" => Bool(r.reserved), "lat" => num(r.lat), "lon" => num(r.lon))
  sum(sum(exp(P.bau_static(model.kinds[k], x) + P._bau_along(model.kinds[k].age, num(r.STDAGE) + yy + 0.5) + P.bau_year(model.kinds[k], Int(r.measyear) + yy, "recent", 0.0)) for yy in 0:4)
      for k in P.BAU_KINDS)
end

rows2 = [(r, log2["start"][r.cn]) for r in eachrow(visits)
         if haskey(res2, r.cn) && res2[r.cn].status == "ok" && res2[r.cn].metrics[1].year == r.measyear && haskey(log2["start"], r.cn)]   # the engine started from this very visit
p_inv = [-expm1(-inventory_H(r)) for (r, _) in rows2]
p_eng = [-expm1(-sum(s["H"])) for (_, s) in rows2]
differ(name, column) = (pairs_ = [(Float64(s["inputs"][name]), num(r[column])) for (r, s) in rows2 if s["inputs"][name] !== nothing && !isnan(num(r[column]))];
                        (n=length(pairs_), median_abs=median(abs(a - b) for (a, b) in pairs_), correlation=cor(first.(pairs_), last.(pairs_))))
inputs2 = Dict(name => differ(name, column) for (name, column) in (("ba", :BALIVE), ("tree_dia", :tree_dia), ("tree_height", :tree_height), ("softwood_share", :softwood_share), ("stand_age", :STDAGE)))
b2 = (visits=length(rows2), asked=nrow(visits), correlation=cor(p_eng, p_inv), mean_engine=mean(p_eng), mean_inventory=mean(p_inv), ratio=mean(p_eng) / mean(p_inv))
b2_holds = b2.correlation >= 0.9 && 0.9 <= b2.ratio <= 1.1
println("B2, the simulator's inputs: $(b2.visits) of $(b2.asked) visits started from; probability of any cutting in five years, engine $(round(b2.mean_engine; digits=4)) against inventory $(round(b2.mean_inventory; digits=4)) ",
        "(ratio $(round(b2.ratio; digits=3)), 0.90 to 1.10 asked), correlation $(round(b2.correlation; digits=3)) (0.9 asked) -> ", b2_holds ? "holds" : "MISSED")
for (name, d) in sort(collect(inputs2); by=first)
  println("    $(rpad(name, 15)) engine against inventory, $(d.n) visits: median difference $(round(d.median_abs; digits=2)), correlation $(round(d.correlation; digits=3))")
end

# ------------------------------------------------------------------------------------------------ B3
followed = DataFrame(DBInterface.execute(con, """
  WITH every AS (SELECT $KEY, make_date(CAST(MEASYEAR AS INTEGER), CAST(coalesce(MEASMON, 6) AS INTEGER), CAST(coalesce(MEASDAY, 15) AS INTEGER)) d FROM t.PLOT WHERE MEASYEAR IS NOT NULL),
       horizon AS (      -- from a first visit in 2003-2010: the last visit 14 to 16.5 years later
         SELECT s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT, s.INVYR, s.d d0, max(v.d) dh
         FROM one s JOIN one v ON (v.STATECD, v.UNITCD, v.COUNTYCD, v.PLOT) = (s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT)
                              AND date_diff('day', s.d, v.d) BETWEEN 5113 AND 6027
         WHERE s.INVYR BETWEEN 2003 AND 2010 GROUP BY ALL),
       first_start AS (SELECT * FROM horizon QUALIFY row_number() OVER (PARTITION BY $KEY ORDER BY INVYR) = 1),
       visited AS (      -- every visit of the plot on the way, whatever was found there
         SELECT h.STATECD, h.UNITCD, h.COUNTYCD, h.PLOT, count(*) visits
         FROM first_start h JOIN every e ON (e.STATECD, e.UNITCD, e.COUNTYCD, e.PLOT) = (h.STATECD, h.UNITCD, h.COUNTYCD, h.PLOT) AND e.d > h.d0 AND e.d <= h.dh
         GROUP BY ALL),
       seen AS (
         SELECT h.STATECD, h.UNITCD, h.COUNTYCD, h.PLOT, h.INVYR, h.d0, h.dh,
                count(*) as_one, bool_or(v.cut AND v.harvest_type = 11) clearcut, bool_or(v.cut AND v.harvest_type = 14) thinning,
                bool_or(v.cut AND (v.harvest_type IS NULL OR v.harvest_type NOT IN (11, 14))) other, bool_or(v.cut) cutting
         FROM first_start h JOIN one v ON (v.STATECD, v.UNITCD, v.COUNTYCD, v.PLOT) = (h.STATECD, h.UNITCD, h.COUNTYCD, h.PLOT) AND v.d > h.d0 AND v.d <= h.dh
         GROUP BY ALL)
  SELECT CAST(fp.CN AS VARCHAR) cn, s.*, n.visits, o.OWNGRPCD, o.measyear, date_diff('day', s.d0, s.dh) / 365.25 AS followed
  FROM seen s
  JOIN visited n ON (n.STATECD, n.UNITCD, n.COUNTYCD, n.PLOT) = (s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT)
  JOIN one o ON (o.STATECD, o.UNITCD, o.COUNTYCD, o.PLOT, o.INVYR) = (s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT, s.INVYR)
  JOIN f.PLOT fp ON (fp.STATECD, fp.UNITCD, fp.COUNTYCD, fp.PLOT, fp.INVYR) = (s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT, s.INVYR)
  WHERE n.visits = s.as_one          -- one forested condition at every visit on the way
  ORDER BY hash(s.STATECD, s.UNITCD, s.COUNTYCD, s.PLOT) LIMIT $NPLOTS"""))
length(unique(followed.cn)) == nrow(followed) || error("a plot appears twice among the followed ones")
log3 = Dict{String,Any}()
plan3 = Dict{String,Any}("cycles" => 3, "period" => 5, "actions" => Any[merge(recorded, Dict{String,Any}("replicates" => RUNS))])
res3, _ = quiet() do; P.run_scenario(ps, [(cn=c, acres=1.0) for c in followed.cn], plan3; bau_out=log3); end
kept = [r for r in eachrow(followed) if haskey(res3, r.cn) && res3[r.cn].status == "ok" && res3[r.cn].metrics[1].year == r.measyear]
of = Set(r.cn for r in kept)
function simulated(kinds, among)
  hit = Set{Tuple{Int,String}}((Int(get(e, "run", 1)), String(e["cn"])) for e in log3["events"] if e["kind"] in kinds && e["cn"] in among)
  length(hit) / (RUNS * max(length(among), 1))
end
share(column, among) = count(r -> Bool(coalesce(r[column], false)), [r for r in kept if r.cn in among]) / max(length(among), 1)
private = Set(r.cn for r in kept if !ismissing(r.OWNGRPCD) && Int(r.OWNGRPCD) == 40); public = setdiff(of, private)
readings = [
  (what="clearcut", plots=length(of), recorded=share(:clearcut, of), simulated=simulated(("clearcut",), of), low=0.80, high=1.25),
  (what="thinning", plots=length(of), recorded=share(:thinning, of), simulated=simulated(("thinning",), of), low=0.80, high=1.25),
  (what="other cutting (no bar)", plots=length(of), recorded=share(:other, of), simulated=simulated(("other cutting",), of), low=-Inf, high=Inf),
  (what="any cutting", plots=length(of), recorded=share(:cutting, of), simulated=simulated(P.BAU_KINDS, of), low=0.85, high=1.18),
  (what="any cutting, private", plots=length(private), recorded=share(:cutting, private), simulated=simulated(P.BAU_KINDS, private), low=0.75, high=1.33),
  (what="any cutting, not private", plots=length(public), recorded=share(:cutting, public), simulated=simulated(P.BAU_KINDS, public), low=0.75, high=1.33)]
b3_holds = all(r -> r.low <= r.simulated / r.recorded <= r.high, readings)
println("B3, hindcast: $(length(kept)) of $(nrow(followed)) plots started from their first visit and followed $(round(mean(r.followed for r in kept); digits=1)) years on average; $RUNS runs -> ", b3_holds ? "holds" : "MISSED")
for r in readings
  ratio = r.simulated / r.recorded
  println("    $(rpad(r.what, 26)) $(lpad(r.plots, 5)) plots: recorded $(round(100 * r.recorded; digits=1)) %, simulated $(round(100 * r.simulated; digits=1)) %, ratio $(round(ratio; digits=2))",
          isfinite(r.low) ? " ($(r.low) to $(r.high) asked)" * (r.low <= ratio <= r.high ? "" : "  MISSED") : "")
end

out = normpath(joinpath(@__DIR__, "..", "results", "bau_verify.json"))
open(out, "w") do io
  JSON3.pretty(io, JSON3.write((made=string(Dates.today()), model=model.about, parameters=basename(YAML), runs=RUNS, B2=merge(b2, (holds=b2_holds, inputs=inputs2)),
                    B3=(holds=b3_holds, plots=length(kept), asked=nrow(followed), mean_years=mean(r.followed for r in kept),
                        readings=[merge(r, (ratio=r.simulated / r.recorded, low=isfinite(r.low) ? r.low : nothing, high=isfinite(r.high) ? r.high : nothing)) for r in readings])); allow_inf=true))
end
println("written: ", out)
exit(b2_holds && b3_holds ? 0 : 1)
