# The four futures of the PERSEUS manuscript (Threat x Response) as runs of the HBAD4P+S engine on a sample of micro-stands of the vegetation map.
#
#   source wt_env.sh; julia --project=. --threads=4 tools/perseus_scenarios.jl [--stands N] [--only "Forest Decline"] [--out results/perseus/scenarios.json]
#
# Reads: the scenario definitions (tools/perseus/scenarios.json: every lever a written assumption), the sample of micro-stands (standmap
# scripts/g46_scenario_sample.py: forest land of one owner class in one State, drawn by area, so the plain mean of the sample is a mean per acre),
# the micro-stand source of the map (PERSEUS_UNITS: the folder Forest Explorer reads; a stand's cohorts are computed here by Forest Explorer's own
# reader, apps/forest-explorer/src/Units.jl, included from its file), the engine's HBAD4P roster (PERSEUS_PARAMS) and the harvest prescriptions.
# Writes one JSON: for every scenario and year the mean per acre of the land forest AT THE START (a stand that left forest counts as zero): basal
# area, trees, volume, live above-ground carbon, the softwood share of the basal area, the volume cut in the cycle, and the share still forest;
# the replicates' spread beside the mean. Paths come from this file's place or the environment.
using Pan, CSV, DataFrames, JSON3, Statistics, Dates, SHA
const P = Pan
const WS = get(ENV, "WORKSPACE", normpath(joinpath(@__DIR__, "..", "..")))
include(get(ENV, "PERSEUS_UNITS_JL", joinpath(WS, "fe_pan", "apps", "forest-explorer", "src", "Units.jl")))

opt(name, default) = (i = findfirst(==(name), ARGS); i === nothing ? default : ARGS[i + 1])
const DEFS = JSON3.read(read(get(ENV, "PERSEUS_DEFS", joinpath(@__DIR__, "perseus", "scenarios.json")), String), Dict{String,Any})
const SAMPLE = get(ENV, "PERSEUS_SAMPLE", joinpath(WS, "standmap", "data", "derived", "scenario_sample_13_family.csv"))
const UNITS = get(ENV, "PERSEUS_UNITS", joinpath(WS, "standmap", "data", "fe_units", "gafl_2022"))
const PARAMS = get(ENV, "PERSEUS_PARAMS", normpath(joinpath(@__DIR__, "..", "results", "params_yaml", "gafl_hbad4p.yaml")))
const OUT = opt("--out", normpath(joinpath(@__DIR__, "..", "results", "perseus", "scenarios.json")))
const NSTANDS = parse(Int, opt("--stands", "0")); const ONLY = opt("--only", "")

"The plan and the climate of one scenario, from its two levers (nothing: the reference, family owners as on record)."
function plan_of(threat, response, rules; unmanaged=false)
  hz = DEFS["horizon"]; cycles = Int(hz["cycles"]); period = Int(hz["period"]); L = DEFS["levers"]
  unmanaged && return Dict{String,Any}("cycles" => cycles, "period" => period, "actions" => Any[]), nothing
  rx = Dict{String,Any}("kind" => "rx_harvest", "owner" => "family")
  actions = Any[rx]; climate = nothing
  if response !== nothing
    r = L["response"][response]; fam = deepcopy(rules["owner_classes"]["family"]); share = Float64(r["share_planted_after_clearcut"])
    for (_, step) in fam["planting"]; step["share_planted"] = share; end                       # what follows a clearcut: the class's own species, at this share
    rx["rules"] = Dict{String,Any}("family" => fam)
    th = r["thinning"]
    # the stands that hold the pest's host above its hazard line, the heaviest first, thinned from below (all species) to the residual; never at the last row (nothing follows it)
    th === nothing || push!(actions, Dict{String,Any}("kind" => "harvest", "cycle" => Int(th["first_cycle"]), "repeat_every" => Int(th["every_cycles"]), "until_cycle" => cycles - 1,
      "selection" => Dict{String,Any}("species" => "all"), "removal" => Dict{String,Any}("type" => "residual_ba", "value" => Float64(th["residual_ba"]), "direction" => "below"),
      "stands" => Dict{String,Any}("rank" => String(th["rank"]), "area_pct" => Float64(th["area_pct"]), "min_host_ba" => Float64(th["min_host_ba"]), "host_species" => String(th["host_species"]), "host_dbh_lo" => Float64(th["host_dbh_lo"]))))
  end
  if threat !== nothing
    t = L["threat"][threat]; climate = t["climate"]; pest = t["pest"]
    pest === nothing || push!(actions, Dict{String,Any}("kind" => "disturb", "cycle" => Int(pest["first_cycle"]), "repeat_every" => Int(pest["every_cycles"]), "until_cycle" => cycles - 1, "mortality_pct" => Float64(pest["mortality_pct"]),
      "selection" => Dict{String,Any}("species" => String(pest["species"]), "dbh_lo" => Float64(pest["dbh_lo"])),
      "stands" => Dict{String,Any}("rank" => "random", "area_pct" => Float64(pest["area_pct_of_susceptible"]), "area_pct_of" => "eligible", "min_host_ba" => Float64(pest["min_host_ba"]))))
    rate = Float64(t["land_use_change_pct_per_year"]); rate > 0 && push!(actions, Dict{String,Any}("kind" => "land_use_change", "rate_pct_per_year" => rate))
  end
  Dict{String,Any}("cycles" => cycles, "period" => period, "actions" => actions), climate
end

"One run's rows by year: means over the stands (equal areas), a stand that left forest counting as zero."
function summary(ps, res, cns, softwood)
  ok = [cn for cn in cns if res[cn].status == "ok"]; n = length(ok); n > 0 || error("no stand was simulated")
  years = [m.year for m in res[ok[1]].metrics]; rows = Dict{String,Vector{Float64}}()
  for (name, f) in (("basal_area_ft2ac", m -> m.ba), ("trees_ac", m -> m.tpa), ("volume_ft3ac", m -> m.tcuft), ("carbon_live_ag_tC_per_ha", m -> m.carbon_live_ag), ("cut_ft3ac", m -> m.rem_tcuft))
    rows[name] = [mean(f(res[cn].metrics[i]) for cn in ok) for i in eachindex(years)]
  end
  soft = zeros(length(years)); all_ = zeros(length(years)); forest = zeros(length(years))
  for cn in ok
    r = res[cn]; left = match(r"left forest after (\d+)", r.message); ly = left === nothing ? typemax(Int) : parse(Int, left.captures[1])
    for (i, y) in enumerate(years)
      forest[i] += y <= ly ? 1.0 : 0.0
      for (k, v) in r.dist[y]; all_[i] += v[2]; softwood(k[1]) && (soft[i] += v[2]); end
    end
  end
  rows["softwood_share"] = [all_[i] > 0 ? soft[i] / all_[i] : NaN for i in eachindex(years)]; rows["share_still_forest"] = forest ./ n
  rows["basal_area_95pct_of_stands"] = [quantile([res[cn].metrics[i].ba for cn in ok], 0.95) for i in eachindex(years)]
  years, rows, n
end

function main()
  for f in (SAMPLE, joinpath(UNITS, "source.json"), PARAMS, P.rx_rules_path()); isfile(f) || error("not found: $f"); end
  scen = P.ScenarioConfig(); ps = P.load_paramset(read(PARAMS, String), scen)
  ps.plugin === P.HBAD4PEngine || error("$PARAMS is not an HBAD4P roster")
  (ps.params.h4.G.βS != 0 && isfinite(ps.params.h4.ceiling)) || get(ENV, "PERSEUS_PLAIN_ROSTER", "0") == "1" ||
    error("$PARAMS has site slope $(ps.params.h4.G.βS) and density ceiling $(ps.params.h4.ceiling): the scenarios are defined with both (set PERSEUS_PARAMS; PERSEUS_PLAIN_ROSTER=1 runs it anyway)")
  info = JSON3.read(read(joinpath(UNITS, "source.json"), String)); u = Units.load(UNITS, info)
  t = CSV.read(SAMPLE, DataFrame); NSTANDS > 0 && (t = first(t, NSTANDS))
  all(0 .<= t.unit .<= u.n) || error("the sample names micro-stands the source does not hold: it was drawn on another map")
  cohorts = Vector{Any}(undef, nrow(t))
  Threads.@threads for i in 1:nrow(t)                                        # (id 0: forest land of the map without trees: the engine starts it bare)
    cohorts[i] = t.unit[i] == 0 ? Dict{String,Any}[] : Units.cohorts(u, Units.table(u, Units.weights(u, t.unit[i]))...)
  end
  num(t, c, i) = (hasproperty(t, c) && !ismissing(t[i, c]) && isfinite(Float64(t[i, c]))) ? Float64(t[i, c]) : nothing
  hasproperty(t, :planted_chance) || @warn "the sample has no planted_chance / stand_age: the rules for planted stands will not reach its stands (draw it again with standmap scripts/g46_scenario_sample.py)"
  all(c -> c ÷ 1000 == 13, t.county) || error("the sample holds stands outside Georgia: this runner names the State Georgia to the harvest rules")
  plots = [(cn="gen:$i", acres=Float64(t.acres[i]), l4=String(t.l4[i]), lon=Float64(t.lon[i]), lat=Float64(t.lat[i]), cohorts=cohorts[i],
            site_class=(t.site_class[i] > 0 ? Int(t.site_class[i]) : nothing), owner=String(t.owner[i]), state="Georgia",
            planted_chance=num(t, :planted_chance, i), stand_age=num(t, :stand_age, i)) for i in 1:nrow(t)]      # the stand's record for the harvest rules (standmap G65 am. 1); nothing where the sample has none
  cns = [p.cn for p in plots]; rules = JSON3.read(read(P.rx_rules_path(), String), Dict{String,Any})
  softsym = Dict{Int16,Bool}(Int16(code) => P._h4_soft(ps, ps.params.h4.keys[P._h4_key(ps, sym)]) for (sym, code) in ps.spcd); softwood(code) = get(softsym, Int16(code), false)
  reps = Int(DEFS["replicates"]); out = Dict{String,Any}()
  for (name, d) in DEFS["scenarios"]
    (isempty(ONLY) || name == ONLY) || continue
    plan, climate = plan_of(d["threat"], d["response"], rules; unmanaged=get(d, "unmanaged", false) === true); runs = Any[]; warn = String[]; years = Int[]; n = 0
    for r in 1:reps
      res, w = P.run_scenario(ps, plots, plan; climate=climate, seed=r); years, rows, n = summary(ps, res, cns, softwood); push!(runs, rows); r == 1 && (warn = w)
    end
    series = Dict{String,Any}(k => Dict("mean" => [mean(x[k][i] for x in runs) for i in eachindex(years)], "low" => [minimum(x[k][i] for x in runs) for i in eachindex(years)],
                                         "high" => [maximum(x[k][i] for x in runs) for i in eachindex(years)]) for k in keys(runs[1]))
    out[name] = Dict{String,Any}("threat" => d["threat"], "response" => d["response"], "years" => years, "series" => series, "stands" => n, "replicates" => reps, "warnings" => warn)
    e = length(years); s = series
    println(rpad(name, 20), " | ", years[1], " -> ", years[e], ": basal area ", round(s["basal_area_ft2ac"]["mean"][1]; digits=1), " -> ", round(s["basal_area_ft2ac"]["mean"][e]; digits=1), " ft2/ac | volume ",
            round(Int, s["volume_ft3ac"]["mean"][1]), " -> ", round(Int, s["volume_ft3ac"]["mean"][e]), " ft3/ac | cut a year ", round(sum(s["cut_ft3ac"]["mean"]) / (years[e] - years[1]); digits=1),
            " ft3/ac | 95 % of stands ", round(s["basal_area_95pct_of_stands"]["mean"][e]; digits=1), " | softwood share ", round(s["softwood_share"]["mean"][1]; digits=2), " -> ", round(s["softwood_share"]["mean"][e]; digits=2), " | still forest ", round(s["share_still_forest"]["mean"][e]; digits=3))
  end
  mkpath(dirname(OUT))
  open(OUT, "w") do io
    JSON3.pretty(io, Dict{String,Any}("made_by" => "tools/perseus_scenarios.jl", "made" => string(now()), "definitions" => DEFS, "sample" => basename(SAMPLE), "stands" => nrow(t), "source" => String(info.id),
      "map_sha256" => String(get(info, :map_sha256, "")), "params" => basename(PARAMS), "params_sha256" => bytes2hex(sha256(read(PARAMS))), "site_slope" => ps.params.h4.G.βS, "density_ceiling_sdi" => (isfinite(ps.params.h4.ceiling) ? ps.params.h4.ceiling : nothing), "calibrated" => ps.params.h4.calibrated, "engine_notes" => ps.meta.warnings,
      "reading" => "means per acre of the land that is forest at the start; a stand that left forest counts as zero; carbon in tonnes of carbon per hectare; cut per 5-year period", "scenarios" => out))
  end
  println("PERSEUS_DONE ", OUT)
end
main()
