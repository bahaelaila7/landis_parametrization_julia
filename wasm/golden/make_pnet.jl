# The pieces of PnET-Succession (src/plugins/PnET) as the Julia gives them, for wasm/tests/pnet.rs: soils, the set's parameters, the equations,
# the cohort start from a biomass, the climate array, and whole years of stands with a fixed climate (monthly detail for the first two years,
# then every year; cuts, plantings and removals between years). Written to wasm/golden/pnet/<name>.json.gz.
#   cd <worktree> && source ./wt_env.sh && ./julia_gdal.sh --project=. --threads=1 wasm/golden/make_pnet.jl
using Pan, JSON3
const P = Pan; const PN = Pan.PnETPlugin
const HERE = @__DIR__; const ROOT = normpath(joinpath(HERE, "..", "..")); const OUT = joinpath(HERE, "pnet"); mkpath(OUT)
const YAML_FILE = joinpath(ROOT, "results", "params_yaml", "r4_pnet_v1.yaml")

enc(x::AbstractFloat) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Inf" : "-Inf") : Float64(x)
enc(x::AbstractDict) = Dict{String,Any}(string(k) => enc(v) for (k, v) in x)
enc(x::NamedTuple) = Dict{String,Any}(string(k) => enc(v) for (k, v) in pairs(x))
enc(x::Union{AbstractVector,Tuple}) = Any[enc(v) for v in x]
enc(x::Symbol) = string(x)
enc(x) = x
function save(name, d)
  p = joinpath(OUT, name * ".json"); write(p, JSON3.write(enc(d)))
  run(pipeline(`gzip -n -9 -f $p`)); println(rpad(name, 12), filesize(p * ".gz"), " bytes")
end
err(f) = try; f(); nothing; catch e; sprint(showerror, e); end

# ---- soils
save("soils", Dict(
  "textures" => [Any[t, collect(PN.saxton_rawls(t))] for t in sort(collect(keys(PN.SOIL_TABLE)))],
  "lower" => collect(PN.saxton_rawls("loam")), "unknown" => err(() -> PN.saxton_rawls("peat")),
  "theta" => [Any[th, collect(PN.saxton_rawls_theta(th...))] for th in ((0.45, 0.30, 0.12), (0.40, 0.25, 0.24), (0.30, 0.35, 0.001), (0.5, 0.2, 0.0005),
              (0.38, 0.33, 0.7), (0.41, 0.2, 0.05), (0.2, 0.15, 0.149), (0.6, 0.45, 0.002))]))

# ---- the set's parameters and the eco cells' resolved ones
text = read(YAML_FILE, String)
p, _ = P.params_from_yaml(text); cst = PN.PnETConst(); eps_ = PN.generate_pnet_eco_params(p, cst)
F = (:folN, :maxfracfol, :fracfol, :fracfolshape, :fractwd, :slwmax, :slwdel, :tofol, :towood, :amaxa, :amaxb, :halfsat, :k, :psnagered, :psntmin,
     :psntopt, :psntmax, :leafonmint, :h1, :h2, :h3, :h4, :fracbelowg, :longevity, :maxlai, :initbiomass)
ep_d(ep) = merge(Dict{String,Any}(String(f) => getfield(ep, f) for f in F), Dict{String,Any}("rd_mult" => ep.rd_mult))
yerr(edit) = err(() -> P.params_from_yaml(edit(text)))
save("params", Dict("yaml" => "results/params_yaml/r4_pnet_v1.yaml", "species" => p.SPECIES_LIST, "ecos" => p.ECO_LIST, "esi" => [Int.(v) for v in p.ECO_SPECIES_IDS],
  "pft" => Int.(p.PFT), "longevity" => p.LONGEVITY, "maxfracfol" => p.MaxFracFol, "fractwd" => p.FrActWd, "slwmax" => p.SLWmax, "towood" => p.TOwood,
  "psnagered" => p.PsnAgeRed, "foln" => p.FolN, "rd_mult" => p.RD_MULT, "eco" => [ep_d(e) for e in eps_],
  "max_lai" => [Any[a, b, c, d, PN.max_lai(a, b, c, d)] for (a, b, c, d) in ((0.11, 4.4e-5, 205.0, 0.0), (0.021, 3.5e-5, 70.0, 0.2), (0.05, 4e-5, 110.0, 0.0), (0.3, 1e-4, 40.0, 5.0))],
  # refused rosters (the edit as a replacement of one text by another, so that the test makes the same file)
  "errors" => [Any[a, b, yerr(t -> replace(t, a => b; count=1))] for (a, b) in (("{species: \"ACRU\", FolN: 1.897331}", "{species: \"ACRU\"}"),
     ("{name: \"ACRU\", PFT: 2,", "{name: \"ACRU\", PFT: 2.6,"), ("{name: \"ACRU\", PFT: 2,", "{name: \"ACRU\", PFT: 300,"),
     ("{species: \"ACRU\", FolN: 1.897331}", "{species: \"ACRUX\", FolN: 1.897331}"), ("    RD_MULT: 1.0\n", "    RD_MULT: \"1.5\"\n"),
     ("MaxFracFol: 0.025, FrActWd: 3.5e-5, SLWmax: 70.0, TOwood: 0.01, PsnAgeRed: 5.0}\n  - {name: \"ACSA3\"", "MaxFracFol: 0.025, FrActWd: 3.5e-5, SLWmax: 70.0, TOwood: 0.01}\n  - {name: \"ACSA3\""))]))

# ---- the equations
eco1 = findfirst(==("8.3.5|lu=A"), p.ECO_LIST); ep1 = eps_[eco1]; ns1 = length(ep1.folN)
T = (-12.0, -1.0, 0.0, 1.3, 2.0, 5.5, 12.0, 18.0, 24.9, 25.0, 27.1, 30.0, 33.0, 34.5, 40.0)
xs = (0.0, 1e-3, 0.05, 0.12, 0.3, 0.45, 0.6, 1.0, 2.5, 7.3, 33.0)
save("equations", Dict("eco" => eco1,
  "dtemp" => [Any[t, o, a, b, PN.dtemp_response(t, o, a, b)] for t in T for (o, a, b) in ((25.0, 1.4, 33.0), (27.1, 1.25, 34.1), (26.0, 1.5, 34.0))],
  "sp_month" => [Any[s, tn, ta, td, dl, nl, v, (x = PN.sp_month(ep1, cst, s, tn, ta, td, dl, nl, v); [x.ftemp, x.dvpd, x.jh2o, x.basefrac, x.q10f, x.maintf])] for s in 1:3:ns1
                 for (tn, ta, td, dl, nl, v) in ((-5.0, 1.0, 4.0, 3.4e4, 5.2e4, 0.3), (12.0, 19.0, 22.5, 4.6e4, 4.0e4, 1.4), (22.0, 28.0, 31.0, 5.0e4, 3.6e4, 2.7))],
  "lai_sub" => [Any[f, sw, sd, i, la, PN.lai_sub(f, sw, sd, i, la)] for f in (0.0, 5.0, 150.0, 800.0) for (sw, sd) in ((205.0, 0.0), (70.0, 0.2), (40.0, 5.0))
                for i in 0:4 for la in (0.0, 3.0, 24.995)],
  "press_head" => [Any[w, PN.press_head(w, 0.45, 2.1, 5.3)] for w in (-0.1, 0.0, 1e-4, 0.05, 0.1, 0.2, 0.33, 0.45, 0.5)],
  "fwater" => [Any[ph, PN.fwater_of(0.0, 4.0, 111.0, 152.0, ph)] for ph in (-1.0, 0.0, 0.5, 2.0, 4.0, 50.0, 111.0, 120.0, 151.9, 152.0, 1e9, Inf)],
  "vpd" => [Any[a, b, PN.vpd_kpa(a, b)] for a in (-8.0, -0.5, 0.0, 14.0, 31.0) for b in (-12.0, -0.1, 0.0, 9.0, 22.0)],
  "daylength" => [(hr = zeros(12); ra = zeros(12); PN.daylength_ra!(hr, ra, lat); Any[lat, hr, ra]) for lat in (Float64(Float32(25.4)), 30.0, Float64(Float32(33.0)), 36.7, 66.0, 70.5, -45.0)],
  "par" => [Any[ra, d, l, PN.par_daytime(ra, d, l)] for ra in (5.0, 22.0, 41.0) for d in (-1.0, 0.0, 6.0, 14.5) for l in (0.0, 3.6e4, 5.1e4)],
  "pow" => [Any[x, y, x^y] for x in (0.0123, 0.5, 0.97, 1.0, 1.5, 3.21, 123.4) for y in (-3.0, -2.0, -1.0, 2.0, 2.4, 3.0, 5.0, 6.0, 0.37, -5.3)]))

# ---- the cohort start from an observed biomass
starts = Any[]
for s in 1:ns1, target in (0.0, 0.5, 3.0, 120.0, 2500.0, 18000.0, 60000.0, 4.0e5)
  n0 = PN.UNREACHABLE_INIT[]; tb = PN.solve_total_biomass(target, ep1, s); un = PN.UNREACHABLE_INIT[] > n0
  push!(starts, Any[s, target, tb, un, PN.reported_of_tb(tb, ep1, s)])
end
save("starts", Dict("eco" => eco1, "starts" => starts))

# ---- the climate array
years = collect(2020:2045)
clim_of(c, v, y, m) = (t = 18.0 - (c == 1 ? 9.0 : 16.0) * cos(2pi * (m - 0.5) / 12) + 2.0 * sin(1.7 * y + 0.9 * m + c) - (c == 2 ? 6.0 : 0.0);
  v == 1 ? t - 5.5 - sin(0.3 * y * m) : v == 2 ? t + 5.5 + 1.5 * cos(0.7 * y + m) : max(0.0, 95.0 + 80.0 * sin(2.3 * y + 1.1 * m + c) - (m in (5, 6) ? 60.0 : 0.0)))
raw = [clim_of(c, v, y, m) for c in 1:2, v in 1:3, y in 1:length(years), m in 1:12]
co2 = [400.0 + 2.5 * (y - 2020) for y in years]
CL = PN.build_climate(["8.3.5.65f", "8.4.4.66d"], years, [raw[c, 1, y, m] for m in 1:12, y in 1:length(years), c in 1:2],
                      [raw[c, 2, y, m] for m in 1:12, y in 1:length(years), c in 1:2], [raw[c, 3, y, m] for m in 1:12, y in 1:length(years), c in 1:2], co2)
save("climate", Dict("ids" => CL.ids, "years" => years, "raw" => [[[[raw[c, v, y, m] for m in 1:12] for y in 1:length(years)] for v in 1:3] for c in 1:2],
                     "co2" => co2, "D" => [[[[Float64(CL.D[v, m, y, c]) for v in 1:PN.N_DV] for m in 1:12] for y in 1:length(years)] for c in 1:2]))

# ---- whole years of stands
eco2 = findfirst(==("8.4.4|lu=X"), p.ECO_LIST)
loc(e, name) = findfirst(g -> p.SPECIES_LIST[g] == name, p.ECO_SPECIES_IDS[e])
# (plot_id, eco, clim id, cal_year0, lat, soil (theta + rd) or nothing, cohorts [(species, age, agb)])
STANDS = [
  (1, eco1, 1, 2021, 31.2, (0.44, 0.31, 0.12, 1400.0), [("PITA", 32.0, 9500.0), ("QUAL", 55.0, 4200.0), ("LITU", 20.0, 1500.0), ("PITA", 8.0, 300.0)]),
  (2, eco1, 1, 2020, NaN, nothing, [("QURU", 70.0, 21000.0)]),
  (3, eco2, 2, 2022, 35.9, (0.30, 0.35, 0.001, 600.0), [("PITA", 45.0, 15000.0), ("ACRU", 30.0, 2600.0), ("QUAL", 90.0, 400000.0), ("LITU", 3.0, 2.0),
     ("NYSY", 12.0, 700.0), ("PIEL", 25.0, 5400.0), ("QURU", 60.0, 8000.0), ("QUNI", 18.0, 1100.0)]),
  (4, eco2, 2, 2030, 36.4, (0.5, 0.2, 0.0005, 900.0), [("ACRU", 40.0, 6000.0), ("PIST", 40.0, 6000.0), ("FAGR", 100.0, 13000.0)]),
  (5, eco1, 1, 2021, 30.1, nothing, [("PITA", 15.0, 3000.0)])]
using DataFrames, Dates, Random
rows = NamedTuple[]
for (pid, e, _, y0, _, _, cs) in STANDS, (sym, age, agb) in cs
  j = loc(e, sym)
  push!(rows, (plot_id=UInt32(pid), eco_id=e, eco_species_id=UInt32(j), species_id=UInt32(p.ECO_SPECIES_IDS[e][j]), age_calc=Float32(age), agb_sum=Float32(agb),
               measdate=Date(y0, 6, 1), start_measdate=Date(y0, 6, 1), sim_year=0))
end
attrs = DataFrame([(plot_id=pid, clim_id=Int32(cid), cal_year0=Int16(y0), lat=Float32(isnan(lat) ? 33.0 : lat), soil="LOAM",
                    soil_por=so === nothing ? NaN : so[1], soil_fc=so === nothing ? NaN : so[2], soil_wp=so === nothing ? NaN : so[3], soil_rd=so === nothing ? NaN : so[4])
                   for (pid, _, cid, y0, lat, so, _) in STANDS])
ctx = PN.PnETContext(; climate=CL); PN.UNREACHABLE_INIT[] = 0
soa = P.make_sites(DataFrame(rows), [Int.(ids) for ids in p.ECO_SPECIES_IDS]; plugin=P.PluginConfig(ctx), rng=Random.Xoshiro(1), spinup=false, no_establishment=true, site_attrs=attrs)
const SEED = 17
for i in 1:soa.n; soa.scalar.rng[i] = P.keyed_rng(SEED, Int(soa.scalar.mapcode[i]), "site"); end
site(i) = P.getsite(soa, i)
CF = (:c_species, :c_age, :c_bio, :c_tbio, :c_bmax, :c_fol, :c_nsc, :c_clp, :c_cgs, :c_lastlai, :c_adjff, :c_fradsum, :c_fradn, :c_growm, :c_idx,
      :c_laisum, :c_fradm, :c_gpp_m, :c_folresp_m, :c_netpsn_m, :c_transp_m, :c_acc_net, :c_acc_maint, :c_acc_folsen, :c_acc_turn)
cohorts(s) = [[Float64(getproperty(s, f)[k]) for f in CF] for k in 1:Int(s.live)]
SF = (:B, :soil_water, :snowpack, :canopy_lai_prev, :subcanopy_par, :clim_id, :cal_year0, :lat, :soil_por, :soil_fc, :soil_wp, :soil_A, :soil_B, :rooting_depth)
scal(s) = [Float64(getproperty(s, f)) for f in SF]
start = [Dict("mapcode" => Int(site(i).mapcode), "eco" => Int(site(i).eco_id), "scalars" => scal(site(i)), "cohorts" => cohorts(site(i))) for i in 1:soa.n]
# management between years: t => [(op, site, args)], run before year t
OPS = Dict(1 => [("remove", 5, 1)],
           10 => [("set_bio", 1, 1, 0.5), ("remove", 3, 2), ("add", 2, loc(eco1, "PITA"), 1.0, 50.0), ("add", 5, loc(eco1, "QUAL"), 1.0, 5.0)],
           15 => [("add", 3, loc(eco2, "PITA"), 1.0, 30.0), ("set_bio", 3, -1, 1.0), ("set_bio", 4, 2, 0.0), ("set_bio", 1, 2, 1.0001)],
           25 => [("remove", 1, -1), ("set_bio", 2, 1, 0.25)])
NY = 40
years_out = Any[]; months = Any[]; uopn = Any[]
for t in 1:NY
  for op in get(OPS, t, [])
    s = site(op[2]); k = op[3] == -1 ? Int(s.live) : op[3]
    if op[1] == "remove"
      P._remove_cohort!(s, k)
    elseif op[1] == "set_bio"
      PN.set_cohort_bio!(s, k, Float32(Float64(s.c_bio[k]) * op[4]))
    else
      P._reserve!(soa, Dict(op[2] => 1)); PN.add_cohort!(site(op[2]), op[3], op[4], op[5])
    end
  end
  for i in 1:soa.n
    rec = t <= 2 ? (m, ca, o, n, w) -> push!(months, Any[t, i, m, [[Float64(getfield(ca, Symbol(string(f)[3:end]))[o+k]) for f in CF] for k in 1:n],
                                                       [w.water, w.par_layer, w.snowpack, w.melt_in, w.pe, w.gpe]]) : nothing
    PN.site_year!(soa, i, t, eps_[soa.scalar.eco_id[i]], cst, CL, ctx.scratch[1], soa.scalar.rng[i]; cb=rec)
  end
  push!(years_out, [Dict("scalars" => scal(site(i)), "cohorts" => cohorts(site(i))) for i in 1:soa.n])
end
save("stands", Dict("seed" => SEED, "fields" => String.(CF), "scalar_fields" => String.(SF), "start" => start, "years" => years_out, "months" => months,
  "ops" => [Any[t, op...] for t in sort(collect(keys(OPS))) for op in OPS[t]],
  "input" => [Dict("plot_id" => pid, "eco" => e, "clim" => cid, "year0" => y0, "lat" => lat, "soil" => so === nothing ? nothing : collect(so),
                   "cohorts" => [Any[loc(e, sym), age, agb] for (sym, age, agb) in cs]) for (pid, e, cid, y0, lat, so, cs) in STANDS],
  "unreachable" => PN.UNREACHABLE_INIT[]))
println("PNET_PIECES_DONE")
