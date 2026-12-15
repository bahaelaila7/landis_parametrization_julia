"""The Pan worker (tools/pan_worker.jl) driven as Forest Explorer drives it: JSON lines; a prescriptions plan with owner 'map', per-plot owner
classes and rules edited as the page sends them (whole numbers, a kind without a removal, a planting step taken out).
  python3 test/worker_rx.py <Pan checkout> <plot CNs, comma separated> <file for the worker's stderr>     -> WORKER_RX_DONE passed, exit code 0
The worker runs on one thread at low priority; it is shut down at the end."""
import sys, json, subprocess, os, copy
repo, cns = sys.argv[1], sys.argv[2].split(',')
rules = json.load(open(f'{repo}/data/harvest_rx_gafl.json'))
fam = copy.deepcopy(rules['owner_classes']['family'])
fam['rules'][0]['cut_a_year_pct']['thinning'] = 12; fam['rules'][0]['if']['stand_age'] = {'over': 8, 'up_to': 30}; fam['rules'][0]['source'] = 'edited'      # whole numbers, as the page sends them
fam['rules'][0]['removal']['partial'] = None; fam['rules'][0]['cut_a_year_pct']['partial'] = 0; fam['planting']['hardwood before'] = None
w = subprocess.Popen(['bash', '-c', f"cd '{repo}' && source wt_env.sh && exec nice -n 19 ./julia_gdal.sh --project=. --threads=1 tools/pan_worker.jl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(sys.argv[3], 'w'), text=True)
def call(**req):
    w.stdin.write(json.dumps(req) + '\n'); w.stdin.flush()
    while True:
        line = w.stdout.readline()
        if not line: raise SystemExit('the worker ended: see ' + sys.argv[3])
        r = json.loads(line)
        if 'progress' in r or r.get('id') != req['id']: continue          # (the worker's first line says it is ready: id null)
        return r
print('ready', call(id=0, op='ping').get('ok'))
plots = [{'cn': c, 'acres': 10.0, 'owner': ('family', 'corporate', 'federal', 'unknown forest')[i % 4]} for i, c in enumerate(cns)]
act = {'kind': 'rx_harvest', 'label': 'Prescriptions', 'owner': 'map', 'private_class': 'family', 'federal_class': 'other federal', 'reserved': False, 'multiplier': 3, 'replicates': 2, 'rules': {'family': fam}}
r = call(id=1, op='simulate', plugin='hbad2', plots=plots, plan={'name': 't', 'cycles': 3, 'period': 5, 'actions': [act]})
if not r.get('ok'): print('ERROR', str(r)[:1500]); call(id=98, op='shutdown'); w.stdin.close(); raise SystemExit(1)
res = r['result']
if not res.get('bau'): print('NO LOG; keys', list(res), '| warnings', [x[:300] for x in res['warnings']], '| statuses', {v['status'] + ': ' + str(v.get('message'))[:200] for v in res['plots'].values()}); call(id=99, op='shutdown'); w.stdin.close(); w.wait(timeout=60); raise SystemExit(1)
b = res['bau']
st = {}
for v in res['plots'].values(): st[v['status']] = st.get(v['status'], 0) + 1
print('plots', st); print('warnings', [x[:230] for x in res['warnings']])
print('generator', b['generator'], '| kinds', b['kinds'], '| replicates', b['replicates'], '| settings', b['settings'])
print('acres by owner', b.get('acres_by_owner')); print('edited', b['model'].get('edited'), '| classes given', b['model'].get('classes_given_by_the_run'))
for c in b['cycles']: print('cycle', c['cycle'], {k: round(v, 1) for k, v in c['acres'].items()})
print('cut by rule', {k: round(v['acres'], 1) for k, v in b['cut_by_rule'].items()}); print('at start', {k: round(v, 1) for k, v in b['acres_by_rule_at_start'].items()})
ok = b['generator'] == 'prescriptions' and b['settings']['owner'] == 'map' and b['model']['edited'] == {'family': [fam['rules'][0]['name']]} and set(b['acres_by_owner']) == {'family', 'corporate', 'other federal', 'unknown forest'} and len(b['cycles']) == 3
call(id=99, op='shutdown'); w.stdin.close(); w.wait(timeout=60); print('WORKER_RX_DONE', 'passed' if ok else 'FAILED'); sys.exit(0 if ok else 1)
