"""Slow offset and CAR form beyond CRPS: pooled 20-seed comparison of CAR vs no slow offset (noU) and vs OU on point and trajectory
metrics, even-month dev test and odd-month independent test. Per (seed, farm): MAE of the ensemble median, RMSE of the ensemble mean,
energy score ES and variogram score VS (p = 0.5; trajectory / temporal-dependence scores, from result files), |cover80 - 0.8|, and
from the saved ensembles the CRPS and MAE of the daily-mean power. Relative difference vs CAR (+ = CAR better), CI from a two-level
bootstrap over seeds and farms. Same seeds / directories as pool20.py. Output: output_summary/pool20m.json"""
import json, os, numpy as np
from pool20 import DIRS, FARMS, SEEDS, B
M = {'CAR': 'J_SW_cdea_car', 'noU': 'J_SW_cdea', 'OU': 'J_SW_cdeaU'}
KEYS = ['CRPS_15min', 'MAE_median', 'RMSE_mean', 'ES', 'VS_p0.5', 'cov80err', 'day_CRPS', 'day_MAE']
rng = np.random.default_rng(1)


def fcrps(E, o):   # E [N, M], o [N]
    Mm = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, Mm + 1)
    return a - ((2 * i - Mm - 1) * Es).sum(1) / (Mm * (Mm - 1))


def one(ds, f, s, v):
    for d in ds:
        p = d + f'result_f{f}_s{s}_roll_esw_nt_{v}.json'; pe = d + f'ens_f{f}_{v}_roll_esw_nt_s{s}.npy'
        if os.path.exists(p) and os.path.exists(pe) and os.path.exists(d + f'testobs_f{f}.npy'):
            r = next(iter(json.load(open(p)).values())); out = {k: r[k] for k in KEYS[:5]}; out['cov80err'] = abs(r['cover80'] - 0.8)
            E = np.load(pe).astype(np.float32); o = np.load(d + f'testobs_f{f}.npy').astype(np.float32); full = np.isfinite(o).all(1)
            Ed, od = E[full].mean(-1), o[full].mean(-1)
            out['day_CRPS'] = float(fcrps(Ed, od).mean()); out['day_MAE'] = float(np.abs(np.median(Ed, 1) - od).mean()); return out
    return None


res = {}
for (reg, per), ds in DIRS.items():
    F = FARMS[reg]; X = {}
    for m, v in M.items():
        X[m] = {}
        for s in SEEDS:
            rows = [one(ds, f, s, v) for f in F]
            if all(r is not None for r in rows): X[m][s] = rows
    res[f'{reg}_{per}'] = {}
    print(f'=== {reg} {per}  seeds CAR {len(X["CAR"])} noU {len(X["noU"])} OU {len(X["OU"])}')
    print('   ' + ''.join(f'{k:>24s}' for k in KEYS))
    for m in ('noU', 'OU'):
        ss = [s for s in X[m] if s in X['CAR']]; line = f'{m:4s}'; res[f'{reg}_{per}'][m] = {'n_seeds': len(ss)}
        for k in KEYS:
            a = np.array([[r[k] for r in X[m][s]] for s in ss]); r_ = np.array([[r[k] for r in X['CAR'][s]] for s in ss]); ns, nf = a.shape
            st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / r_[np.ix_(si, fi)].mean() - 1)
            bs = [st(rng.integers(0, ns, ns), rng.integers(0, nf, nf)) for _ in range(1000)]
            d0 = st(np.arange(ns), np.arange(nf)); ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[f'{reg}_{per}'][m][k] = dict(rel=float(d0), ci=ci, car=float(r_.mean()), var=float(a.mean()))
            line += f'  {d0:+6.2f} [{ci[0]:+5.1f},{ci[1]:+5.1f}]'
        print(line, flush=True)
json.dump(res, open(B + 'output_summary/pool20m.json', 'w'), indent=1)
