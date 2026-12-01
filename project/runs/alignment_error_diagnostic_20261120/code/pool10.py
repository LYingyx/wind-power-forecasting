"""Pooled 10-seed comparison (main seeds 0-4 + rand seed set) vs the CAR model, per region, on the even-month dev test and the
odd-month independent test. Relative CRPS difference of farm-mean CRPS (seed-averaged); CI from a two-level bootstrap that
resamples seeds and farms (includes training-seed variance, unlike the farm/date CIs of prov_summary). Output: output_summary/pool10.json"""
import json, os, glob, numpy as np
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
DIRS = {('JL', 'even'): B + 'output/proto/swode/', ('JL', 'odd'): B + 'output_odd/proto/swode/',
        ('FJ', 'even'): '/shared_data_ssd3/liying/fujian_proto/output/proto/swode/', ('FJ', 'odd'): '/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode/'}
FARMS = {'JL': [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46], 'FJ': list(range(37))}
SEEDS = [0, 1, 2, 3, 4, 271164688, 621370680, 1581198921, 1772121561, 1842263487]
M = {'CAR': 'nt_J_SW_cdea_car', 'OU': 'nt_J_SW_cdeaU', 'noU': 'nt_J_SW_cdea', 'cs': 'nt_J_SW_cdea_car_cs', 'HET': 'J_HET', 'QR': 'J_QR',
     'WODE_cop': 'J_WODE_cop', 'CDEdet': 'nt_J_CDEdet_cop', 'TCN': 'nt_J_TS_TCN_cop', 'Transformer': 'nt_J_TS_Transformer_cop', 'CDIF': 'J_CDIF'}
rng = np.random.default_rng(0); out = {}
def load(d, f, s, t):
    p = d + f'result_f{f}_s{s}_roll_esw_{t}.json'
    if not os.path.exists(p): return np.nan
    j = json.load(open(p)); return next(iter(j.values()))['CRPS_15min']
for (reg, per), d in DIRS.items():
    F = FARMS[reg]; X = {m: np.array([[load(d, f, s, t) for f in F] for s in SEEDS]) for m, t in M.items()}   # [seed, farm]
    ref = X['CAR']; res = {}
    print(f'=== {reg} {per}  CAR CRPS {np.nanmean(ref):.5f}  (main {np.nanmean(ref[:5]):.5f} rand {np.nanmean(ref[5:]):.5f})')
    for m, A in X.items():
        ok = ~np.isnan(A).any(1) & ~np.isnan(ref).any(1); a, r = A[ok], ref[ok]; ns = int(ok.sum())
        if ns < 2: continue
        st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / r[np.ix_(si, fi)].mean() - 1)
        d0 = st(np.arange(ns), np.arange(len(F)))
        bs = [st(rng.integers(0, ns, ns), rng.integers(0, len(F), len(F))) for _ in range(2000)]
        ps = 100 * (a.mean(1) / r.mean(1) - 1)
        res[m] = dict(n_seeds=ns, CRPS=float(a.mean()), rel=float(d0), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      per_seed=ps.round(2).tolist(), seeds_better_than_CAR=int((ps < 0).sum()))
        if m != 'CAR': print(f'  {m:12s} n{ns:2d} CRPS {a.mean():.5f}  {d0:+.2f} [{res[m]["ci"][0]:+.2f},{res[m]["ci"][1]:+.2f}]  seeds better than CAR {res[m]["seeds_better_than_CAR"]}/{ns}  per-seed sd {ps.std(ddof=1):.2f}')
    out[f'{reg}_{per}'] = res
json.dump(out, open(B + 'output_summary/pool10.json', 'w'), indent=1)
