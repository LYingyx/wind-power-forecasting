"""Does the slow offset (CAR vs noU) and the CAR form (CAR vs OU) improve any score by > 0.1 %? 20 seeds, JL + FJ, even + odd months.
Per (seed, farm): CRPS, MAE (median), RMSE (mean), energy score, variogram score (result files) and, from the saved ensembles,
interval scores IS50 / IS80 / IS90 (central intervals, empirical quantiles), mean |coverage - nominal| over 10..90 %, and the
daily-mean CRPS. Relative difference of the variant vs CAR (+ = CAR better) per region x period and averaged over the 4 cases;
CI: bootstrap of seeds (shared by all cases: the same 20 seeds) and of farms within each region. Also P(effect > 0.1 %).
Output: output_summary/pool20c.json"""
import json, os, numpy as np
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
FJ = '/shared_data_ssd3/liying/fujian_proto/'
DIRS = {('JL', 'even'): [B + 'output/proto/swode/', B + 'output_odd/proto/swode/check_even/'], ('JL', 'odd'): [B + 'output_odd/proto/swode/'],
        ('FJ', 'even'): [FJ + 'output/proto/swode/', FJ + 'output_odd/proto/swode/check_even/'], ('FJ', 'odd'): [FJ + 'output_odd/proto/swode/']}
FARMS = {'JL': [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46], 'FJ': list(range(37))}
SEEDS = [0, 1, 2, 3, 4, 271164688, 621370680, 1581198921, 1772121561, 1842263487,
         1413330150, 1500712865, 1619356827, 764270274, 1557696571, 1516448081, 1050366149, 209650720, 867708627, 404949457]
M = {'CAR': 'J_SW_cdea_car', 'noU': 'J_SW_cdea', 'OU': 'J_SW_cdeaU'}
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
KEYS = ['CRPS', 'MAE', 'RMSE', 'ES', 'VS', 'IS50', 'IS80', 'IS90', 'ACE', 'day_CRPS']
rng = np.random.default_rng(2)


def fcrps(E, o):
    Mm = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, Mm + 1)
    return a - ((2 * i - Mm - 1) * Es).sum(1) / (Mm * (Mm - 1))


def one(ds, f, s, v):
    for d in ds:
        p = d + f'result_f{f}_s{s}_roll_esw_nt_{v}.json'; pe = d + f'ens_f{f}_{v}_roll_esw_nt_s{s}.npy'; po = d + f'testobs_f{f}.npy'
        if not (os.path.exists(p) and os.path.exists(pe) and os.path.exists(po)): continue
        r = next(iter(json.load(open(p)).values()))
        out = dict(CRPS=r['CRPS_15min'], MAE=r['MAE_median'], RMSE=r['RMSE_mean'], ES=r['ES'], VS=r['VS_p0.5'])
        E = np.load(pe).astype(np.float32); o = np.load(po).astype(np.float32); ok = np.isfinite(o)
        qs = sorted({q for a in LV for q in ((1 - a) / 2, (1 + a) / 2)}); Q = dict(zip(qs, np.quantile(E, qs, axis=1))); ce = []
        for a in LV:
            l, u = Q[(1 - a) / 2], Q[(1 + a) / 2]; al = 1 - a
            ce.append(abs(((o >= l - 1e-6) & (o <= u + 1e-6))[ok].mean() - a))
            if a in (0.5, 0.8, 0.9):
                out[f'IS{int(a * 100)}'] = float((u - l + 2 / al * np.clip(l - o, 0, None) + 2 / al * np.clip(o - u, 0, None))[ok].mean())
        out['ACE'] = float(np.mean(ce))
        full = ok.all(1); out['day_CRPS'] = float(fcrps(E[full].mean(-1), o[full].mean(-1)).mean()); return out
    return None


# X[case][model] -> array [seed, farm, key]
X = {}
for (reg, per), ds in DIRS.items():
    X[(reg, per)] = {}
    for m, v in M.items():
        A = np.full((len(SEEDS), len(FARMS[reg]), len(KEYS)), np.nan)
        for i, s in enumerate(SEEDS):
            for j, f in enumerate(FARMS[reg]):
                r = one(ds, f, s, v)
                if r: A[i, j] = [r[k] for k in KEYS]
        X[(reg, per)][m] = A
    print('loaded', reg, per, {m: int((~np.isnan(a[..., 0])).all(1).sum()) for m, a in X[(reg, per)].items()}, flush=True)


def rel(A, R, si, fi):   # relative difference (%) of the means over the selected seeds and farms, per key
    return 100 * (A[np.ix_(si, fi)].mean((0, 1)) / R[np.ix_(si, fi)].mean((0, 1)) - 1)


res = {}
CASES = list(DIRS)
for m in ('noU', 'OU'):
    ok = np.ones(len(SEEDS), bool)
    for c in CASES: ok &= ~np.isnan(X[c][m][..., 0]).any(1) & ~np.isnan(X[c]['CAR'][..., 0]).any(1)
    S = np.flatnonzero(ok); ns = len(S); point = {c: rel(X[c][m], X[c]['CAR'], S, np.arange(len(FARMS[c[0]]))) for c in CASES}
    boot = {c: [] for c in CASES}; bavg = []; bper = {'even': [], 'odd': []}
    for _ in range(2000):
        si = S[rng.integers(0, ns, ns)]; fi = {r: rng.integers(0, len(FARMS[r]), len(FARMS[r])) for r in FARMS}
        d = {c: rel(X[c][m], X[c]['CAR'], si, fi[c[0]]) for c in CASES}
        for c in CASES: boot[c].append(d[c])
        bavg.append(np.mean([d[c] for c in CASES], 0))
        for p in ('even', 'odd'): bper[p].append(np.mean([d[c] for c in CASES if c[1] == p], 0))
    summ = lambda pt, bs: {k: dict(rel=float(pt[i]), ci=[float(np.percentile(np.array(bs)[:, i], 2.5)), float(np.percentile(np.array(bs)[:, i], 97.5))],
                                   p_gt_0p1=float((np.array(bs)[:, i] > 0.1).mean())) for i, k in enumerate(KEYS)}
    res[m] = {'n_seeds': ns, **{f'{c[0]}_{c[1]}': summ(point[c], boot[c]) for c in CASES},
              'avg4': summ(np.mean([point[c] for c in CASES], 0), bavg),
              **{f'avg_{p}': summ(np.mean([point[c] for c in CASES if c[1] == p], 0), bper[p]) for p in ('even', 'odd')}}
    print(f'\n=== {m} vs CAR (+ = CAR better), {ns} seeds')
    print('case        ' + ''.join(f'{k:>10s}' for k in KEYS))
    for c in [f'{a}_{b}' for a, b in CASES] + ['avg_even', 'avg_odd', 'avg4']:
        print(f'{c:12s}' + ''.join(f'{res[m][c][k]["rel"]:+10.2f}' for k in KEYS))
    for c in ('avg_even', 'avg_odd', 'avg4'):
        print(f'{c:12s}' + ''.join(f'  [{res[m][c][k]["ci"][0]:+.1f},{res[m][c][k]["ci"][1]:+.1f}]'[-10:].rjust(10) for k in KEYS) + '   (95% CI)')
        print(f'{c:12s}' + ''.join(f'{res[m][c][k]["p_gt_0p1"]:10.2f}' for k in KEYS) + '   P(> +0.1%)')
json.dump(res, open(B + 'output_summary/pool20c.json', 'w'), indent=1)
