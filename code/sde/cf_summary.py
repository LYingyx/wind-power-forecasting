"""Summary of the cross-farm transfer study (cf_adapt.py outputs): 15 held-out Jilin farms, 2024 even months, 50 members.
Per seed: CRPS of the cf4m model with c_f = 0 / ridge on farm statistics / nearest source farm / fitted on k days (mean over the
3 windows) / oracle (all 2023 data), and of the code-free model (nonem). Paired relative differences vs the zero-shot ridge code,
bootstrap over seeds and farms. Also in-domain cost of the codes on the 18 evaluated source farms (oh vs cf4m vs nonem).
usage: python cf_summary.py [seeds]  -> output_summary/cf_summary.json"""
import json, os, sys, numpy as np
C = '/shared_data_ssd3/liying/cf_proto'; A = C + '/jlho/output/proto/adapt/'
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
SEEDS = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else list(range(10))
KS = [1, 3, 7, 14, 30]; rng = np.random.default_rng(4)


def farm_crps(r): return {int(f): v['CRPS_15min'] for f, v in r.items()}


rows = {}
for s in SEEDS:
    p, q = A + f'adapt_cf4m_s{s}.json', A + f'adapt_nonem_s{s}.json'
    if not (os.path.exists(p) and os.path.exists(q)): continue
    d, e = json.load(open(p)), json.load(open(q))
    if not all(f'fit_{k}_{w}' in d for k in KS for w in range(3)) or not isinstance(d.get('oracle'), dict): continue
    r = {'zero': farm_crps(d['zero']), 'ridge': farm_crps(d['ridge']), 'nn': farm_crps(d['nn']), 'oracle': farm_crps(d['oracle']),
         'no code': farm_crps(e['zero'])}
    for k in KS:
        fw = [farm_crps(d[f'fit_{k}_{w}']) for w in range(3)]; r[f'fit {k} d'] = {f: float(np.mean([x[f] for x in fw])) for f in fw[0]}
    rows[s] = r
S = sorted(rows); F = sorted(rows[S[0]]['ridge']); M = list(rows[S[0]])
X = {m: np.array([[rows[s][m][f] for f in F] for s in S]) for m in M}
print(f'seeds {S}  farms {len(F)}')
out = {'seeds': S, 'methods': {}}
ref = X['ridge']
for m in M:
    a = X[m]; ns, nf = a.shape
    st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / ref[np.ix_(si, fi)].mean() - 1)
    bs = [st(rng.integers(0, ns, ns), rng.integers(0, nf, nf)) for _ in range(2000)]
    out['methods'][m] = dict(crps=float(a.mean()), per_seed=a.mean(1).tolist(), rel_vs_ridge=float(st(np.arange(ns), np.arange(nf))),
                             ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    o = out['methods'][m]; print(f'  {m:8s} CRPS {o["crps"]:.5f}  vs ridge {o["rel_vs_ridge"]:+6.2f} [{o["ci"][0]:+.2f},{o["ci"][1]:+.2f}]  seed sd {np.std(o["per_seed"], ddof=1):.5f}')
# in-domain (source farms, even months): oh vs cf4m vs nonem
E18 = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
ind = {}
for tag in ('swode', 'swode_cf4m', 'swode_nonem'):
    v = []
    for s in S:
        fs = [C + f'/jl53/output/proto/{tag}/result_f{f}_s{s}_roll_esw_nt_J_SW_cdea_car.json' for f in E18]
        if all(os.path.exists(x) for x in fs): v.append(np.mean([next(iter(json.load(open(x)).values()))['CRPS_15min'] for x in fs]))
    ind[tag] = dict(n=len(v), crps=float(np.mean(v)) if v else None, per_seed=[float(x) for x in v])
print('in-domain (18 source farms):', {k: (v['n'], round(v['crps'], 5) if v['crps'] else None) for k, v in ind.items()})
out['in_domain'] = ind
json.dump(out, open(B + 'output_summary/cf_summary.json', 'w'), indent=1)
