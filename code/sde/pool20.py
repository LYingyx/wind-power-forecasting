"""Pooled comparison over 20 seeds (seeds 0-4, second set (RSEED), third set = 10 extra seeds of mk_seed_jobs.sh) vs the CAR model,
per region, on the even-month dev test and the odd-month independent test, for the contrasts within seed noise in pool10.py:
OU, no slow offset (noU), no short diffusion (nb; seeds 0-4 + third set), Gaussian + copula (HET).
Third-set even-month results live in the odd tree (check_even/, TRAINTEST=1). Relative CRPS difference of seed-averaged farm-mean
CRPS; CI from a two-level bootstrap over seeds and farms (includes training-seed variance). Output: output_summary/pool20.json"""
import json, os, numpy as np
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
FJ = '/shared_data_ssd3/liying/fujian_proto/'
DIRS = {('JL', 'even'): [B + 'output/proto/swode/', B + 'output_odd/proto/swode/check_even/'], ('JL', 'odd'): [B + 'output_odd/proto/swode/'],
        ('FJ', 'even'): [FJ + 'output/proto/swode/', FJ + 'output_odd/proto/swode/check_even/'], ('FJ', 'odd'): [FJ + 'output_odd/proto/swode/']}
FARMS = {'JL': [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46], 'FJ': list(range(37))}
SETS = {'set1': [0, 1, 2, 3, 4], 'set2': [271164688, 621370680, 1581198921, 1772121561, 1842263487],
        'set3': [1413330150, 1500712865, 1619356827, 764270274, 1557696571, 1516448081, 1050366149, 209650720, 867708627, 404949457]}
SEEDS = sum(SETS.values(), [])
M = {'CAR': 'nt_J_SW_cdea_car', 'OU': 'nt_J_SW_cdeaU', 'noU': 'nt_J_SW_cdea', 'nb': 'nt_J_SW_cdea_car_nb', 'HET': 'J_HET'}
rng = np.random.default_rng(0); out = {}


def load(ds, f, s, t):
    for d in ds:   # first directory that has the file (stored run before the odd-tree replicate)
        p = d + f'result_f{f}_s{s}_roll_esw_{t}.json'
        if os.path.exists(p): return next(iter(json.load(open(p)).values()))['CRPS_15min']
    return np.nan


def comp(a, r, nf):
    ns = len(a); st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / r[np.ix_(si, fi)].mean() - 1)
    bs = [st(rng.integers(0, ns, ns), rng.integers(0, nf, nf)) for _ in range(2000)]
    ps = 100 * (a.mean(1) / r.mean(1) - 1)
    return dict(n_seeds=ns, rel=float(st(np.arange(ns), np.arange(nf))), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                per_seed=ps.round(2).tolist(), seeds_better_than_CAR=int((ps < 0).sum()), per_seed_sd=float(ps.std(ddof=1)) if ns > 1 else None)


for (reg, per), ds in DIRS.items():
    F = FARMS[reg]; X = {m: np.array([[load(ds, f, s, t) for f in F] for s in SEEDS]) for m, t in M.items()}; ref = X['CAR']; res = {}
    okc = ~np.isnan(ref).any(1)
    print(f'=== {reg} {per}  CAR seeds {int(okc.sum())}  CRPS {np.nanmean(ref[okc]):.5f}')
    for m, A in X.items():
        if m == 'CAR': continue
        ok = ~np.isnan(A).any(1) & okc; res[m] = {}
        for sn, ss in list(SETS.items()) + [('all', SEEDS)]:
            sel = np.array([s in ss for s in SEEDS]) & ok
            if sel.sum() < 2: continue
            res[m][sn] = comp(A[sel], ref[sel], len(F))
        txt = '  '.join(f'{sn} n{v["n_seeds"]} {v["rel"]:+.2f} [{v["ci"][0]:+.2f},{v["ci"][1]:+.2f}] {v["seeds_better_than_CAR"]}/{v["n_seeds"]}'
                        for sn, v in res[m].items())
        print(f'  {m:4s} {txt}')
    out[f'{reg}_{per}'] = res
json.dump(out, open(B + 'output_summary/pool20.json', 'w'), indent=1)
