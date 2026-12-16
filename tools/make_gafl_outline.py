"""data/gafl_outline.json: the outline of Georgia and Florida (county polygons joined, widened by 0.02 degree, simplified to 0.01), as rings of [lon, lat]: where a stand lies in the two States
the harvest survival model of data/bau_harvest_gafl.json was fitted on (src/scenario_bau.jl, bau_covered).    <python with geopandas> tools/make_gafl_outline.py [counties.geojson]"""
import json, sys
from pathlib import Path
import geopandas as gpd
HERE = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'standmap/data/barriers/counties_gafl.geojson'
g = gpd.read_file(src).to_crs(4326).geometry.union_all().buffer(0.02).simplify(0.01); parts = [g] if g.geom_type == 'Polygon' else list(g.geoms)
rings = [[[round(x, 3), round(y, 3)] for x, y in p.exterior.coords] for p in parts]
json.dump({'states': ['Georgia', 'Florida'], 'rings': rings}, open(HERE / 'data/gafl_outline.json', 'w')); print(len(rings), 'rings', sum(map(len, rings)), 'points', [round(v, 2) for v in g.bounds])
