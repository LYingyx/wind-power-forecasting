"""Collect prototype results and run a paired day-block bootstrap of 15-min CRPS differences vs QR_cop."""
import json, glob
import numpy as np
from pathlib import Path

P = Path(__file__).resolve().parent.parent / 'output' / 'proto'
R = {}
for f in sorted(glob.glob(str(P / 'result_*.json'))):
    d = json.load(open(f))
    for k, v in d.items():
        if k != 'train_log':
            R[k] = v
base = 'QR_cop'; rng = np.random.default_rng(0)
days = sorted(R[base]['_per_day_crps'].keys(), key=int)
b = np.array([R[base]['_per_day_crps'][d] for d in days])
out = {}
print('model        CRPS15  CRPS1h  RMSE    cov80  SSR   ES     VS     ac15/60/180/360min (scen|obs)        inc_std   dCRPS15 vs QR_cop [95% CI]')
for k, v in R.items():
    x = np.array([v['_per_day_crps'][d] for d in days]); ok = np.isfinite(x) & np.isfinite(b); diff = (x - b)[ok]; bb = b[ok]
    bs = [np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    a = v['autocorr_dev']
    ac = '/'.join(f"{a[L]['scen']:.2f}" for L in ['lag15min', 'lag60min', 'lag180min', 'lag360min'])
    aco = '/'.join(f"{a[L]['obs']:.2f}" for L in ['lag15min', 'lag60min', 'lag180min', 'lag360min'])
    out[k] = dict(diff_vs_QRcop=float(diff.mean()), ci95=[float(lo), float(hi)], rel_pct=float(100 * diff.mean() / bb.mean()), n_days=int(ok.sum()),
                  **{m: v[m] for m in ['CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'MAE_median', 'cover80', 'width80', 'spread_skill', 'ES', 'VS_p0.5']},
                  autocorr=a, inc_std=v['std_15min_increment'])
    print(f"{k:12s} {v['CRPS_15min']:.4f} {v['CRPS_hourly']:.4f} {v['RMSE_mean']:.4f} {v['cover80']:.3f} {v['spread_skill']:.2f} "
          f"{v['ES']:.3f} {v['VS_p0.5']:.1f}  {ac} | {aco}  {v['std_15min_increment']['scen']:.3f}/{v['std_15min_increment']['obs']:.3f}  "
          f"{100 * diff.mean() / bb.mean():+.2f}% [{100 * lo / bb.mean():+.2f},{100 * hi / bb.mean():+.2f}]")
json.dump(out, open(P / 'summary_bootstrap.json', 'w'), indent=1)
