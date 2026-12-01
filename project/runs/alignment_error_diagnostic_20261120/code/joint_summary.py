import json, glob, re, numpy as np, collections, sys
D = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
E18 = [0,2,3,4,6,8,10,11,12,14,15,17,19,22,26,27,37,46]
FARMS = [f for f in range(56) if f not in (40,47,51)]
MET = ['CRPS_15min','CRPS_hourly','ES','VS_p0.5','MAE_median','RMSE_mean','cover80','width80','cover90']
R = collections.defaultdict(dict)   # (key, seed) -> farm -> metrics
for fn in glob.glob(D + 'result_f*_s*_roll_esw*_J_*.json'):
    m = re.match(r'.*result_f(\d+)_s(\d+)_roll_esw(_nt)?_(J_\w+)\.json', fn)
    f, s, nt, v = int(m[1]), int(m[2]), m[3] or '', m[4]
    d = json.load(open(fn)); k = v + '_roll_esw' + nt
    if k not in d: continue
    R[(v + nt, s)][f] = {a: d[k][a] for a in MET}
SMALL = {0,1,2,3,4}
def seeds(v, which='all'):
    ss = sorted(s for (k, s) in R if k == v and len(R[(k, s)]) == 53)
    return [s for s in ss if (which == 'all') or (which == 'old' and s in SMALL) or (which == 'new' and s not in SMALL)]
def fm(v, s, met, farms=E18): return np.array([R[(v, s)][f][met] for f in farms])
def summary(v, farms=E18):
    ss = seeds(v); return {m: float(np.mean([fm(v, s, m, farms).mean() for s in ss])) for m in MET}, ss
def paired(a, b, met='CRPS_15min', farms=E18, which='all'):
    """relative difference a vs b: per-seed (mean over farms), and per-farm (seed-averaged) with bootstrap CI over farms"""
    ss = [s for s in seeds(a, which) if s in seeds(b, which)]
    if not ss: return None
    per_seed = [100 * (fm(a, s, met, farms).mean() / fm(b, s, met, farms).mean() - 1) for s in ss]
    A = np.mean([fm(a, s, met, farms) for s in ss], 0); B = np.mean([fm(b, s, met, farms) for s in ss], 0)
    rel = 100 * (A.mean() / B.mean() - 1); rng = np.random.default_rng(0); bs = []
    for _ in range(4000):
        i = rng.integers(0, len(farms), len(farms)); bs.append(100 * (A[i].mean() / B[i].mean() - 1))
    win = int((A < B).sum())
    return dict(n_seeds=len(ss), rel=rel, ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                seeds_better=int(sum(p < 0 for p in per_seed)), per_seed=[round(p, 2) for p in per_seed], farms_better=f'{win}/{len(farms)}')
out = {}
keys = sorted({k for k, _ in R})
print('== summary (18 eval farms; mean over seeds)')
print(f"{'model':22s} {'n':>2s} " + ' '.join(f'{m[:9]:>9s}' for m in MET))
for v in keys:
    sm, ss = summary(v); out[v] = dict(seeds=ss, **sm)
    print(f'{v:22s} {len(ss):2d} ' + ' '.join(f'{sm[m]:9.4f}' for m in MET))
FULL = 'J_SW_cdeaU_nt'
comps = [('J_SW_cdea_nt','− slow noise'),('J_SW_cdeU_nt','− autonomous'),('J_SW_aU_nt','− weather drive'),('J_SW_cdeaU_nb_nt','− fast noise'),
         ('J_SW_cdeaU_i0_nt','slow: initial only'),('J_SW_cdeaU_cs_nt','const diffusion shape'),('J_SW_cde_nt','weather drive + fast only'),
         ('J_SW_cdeaK_nt','explicit kappa, no slow'),('J_SW_cdeaKU_nt','explicit kappa + slow'),('J_SW_cdeaU','with time channels'),
         ('J_HET','Gauss+copula'),('J_QR','QR+copula'),('J_DAR','DeepAR'),('J_CDIF','residual diffusion'),('J_WODE_cop','WODE+copula'),('J_SW_e2e','SW_e2e'),('J_SW_free','free drift')]
print('\n== paired vs full model', FULL, ': other / full - 1 (%), positive = full better')
for met in ('CRPS_15min', 'ES', 'VS_p0.5'):
    print('--', met)
    for v, lab in comps:
        r = paired(v, FULL, met)
        if r: out.setdefault('paired_' + met, {})[v] = r; print(f'{lab:28s} {v:20s} seeds {r["n_seeds"]:2d} {r["rel"]:+6.2f}% CI [{r["ci"][0]:+.2f},{r["ci"][1]:+.2f}] full-better seeds {r["n_seeds"]-r["seeds_better"]}/{r["n_seeds"]} farms {18-int(r["farms_better"].split("/")[0])}/18')
print('\n== protocol consistency (old seeds 0-4 vs new random seeds), CRPS18 mean / cover80')
for v in ('J_SW_cdeaU_nt','J_SW_cdea_nt','J_SW_cdeU_nt','J_HET'):
    for w in ('old','new'):
        ss = seeds(v, w); print(v, w, ss[:5], round(float(np.mean([fm(v,s,'CRPS_15min').mean() for s in ss])),5), round(float(np.mean([fm(v,s,'cover80').mean() for s in ss])),3))
    for b in ('J_SW_cdea_nt','J_SW_cdeU_nt','J_HET'):
        if b == v: continue
        for w in ('old','new'):
            r = paired(b, v, which=w)
            if r and v == 'J_SW_cdeaU_nt': print(f'   {b} vs full [{w}] {r["rel"]:+.2f}% CI {np.round(r["ci"],2)} per-seed {r["per_seed"]}')
json.dump(out, open(D + 'joint_summary_20261126.json', 'w'), indent=1, default=float)
