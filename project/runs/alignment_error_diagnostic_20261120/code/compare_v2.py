"""Summary for the v2 protocol (TAG _v2): overall metrics, paired day-block bootstrap of CRPS vs QR_cop, per-farm wins."""
import json
import numpy as np
from pathlib import Path

P = Path(__file__).resolve().parent.parent / 'output' / 'proto'
MODELS = [('DAR_c1_p0.1', 'DAR_c1_p0.1'), ('DAR_c1_p0.3', 'DAR_c1_p0.3'), ('DAR_c1_p0.5', 'DAR_c1_p0.5'),
          ('GH', 'GH_ind'), ('GH', 'GH_cop'), ('QR', 'QR_ind'), ('QR', 'QR_cop')]
R = {}
for p in sorted(P.glob('result_*_v2.json')):          # every evaluated variant in every v2 result file
    r = json.load(open(p))
    for k, v in r.items():
        if isinstance(v, dict) and 'CRPS_15min' in v:
            R[k] = (v, r.get(f'{k}_perfarm', {}), r.get('_clean', {}))
            if k.endswith('_infl'): R[k][0]['_lambda'] = r.get('inflation_lambda_from_val')
base = 'QR_cop'; rng = np.random.default_rng(0)
days = sorted(R[base][0]['_per_day_crps'], key=int); b = np.array([R[base][0]['_per_day_crps'][d] for d in days])
out = {'protocol': 'train 2022-2023 / val 2024 odd months / test 2024 even months; 24 h history; NaN+operational samples removed; farms 40,47,51 excluded',
       'clean_info': R[base][2], 'models': {}}
print(out['protocol']); print('test samples', R[base][2].get('n_test'), 'train', R[base][2].get('n_train'))
hdr = 'model                  CRPS15  CRPS1h  RMSE    MAEmed  cov80  SSR   ES     VS      ac15/60/180min (scen|obs)       incstd  dCRPS vs QR_cop [95%CI]  farms better/total'
print(hdr)
for k, (v, pf, _) in R.items():
    x = np.array([v['_per_day_crps'][d] for d in days]); ok = np.isfinite(x) & np.isfinite(b); diff = (x - b)[ok]; bb = b[ok]
    bs = [np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    pfb = R[base][1]; common = sorted(set(pf) & set(pfb), key=int)
    wins = sum(pf[f]['CRPS_15min'] < pfb[f]['CRPS_15min'] for f in common)
    a = v['autocorr_dev']
    ac = '/'.join(f"{a[L]['scen']:.2f}" for L in ['lag15min', 'lag60min', 'lag180min'])
    aco = '/'.join(f"{a[L]['obs']:.2f}" for L in ['lag15min', 'lag60min', 'lag180min'])
    out['models'][k] = dict({m: v[m] for m in ['CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'MAE_median', 'cover80', 'width80', 'spread_skill', 'ES', 'VS_p0.5']},
                            autocorr=a, inc_std=v['std_15min_increment'], dCRPS_vs_QRcop_pct=float(100 * diff.mean() / bb.mean()),
                            ci95_pct=[float(100 * lo / bb.mean()), float(100 * hi / bb.mean())], farms_better=int(wins), farms=len(common),
                            per_farm_crps15={int(f): pf[f]['CRPS_15min'] for f in pf})
    print(f"{k:22s} {v['CRPS_15min']:.4f} {v['CRPS_hourly']:.4f} {v['RMSE_mean']:.4f} {v['MAE_median']:.4f} {v['cover80']:.3f} {v['spread_skill']:.2f} "
          f"{v['ES']:.3f} {v['VS_p0.5']:6.1f}  {ac} | {aco}  {v['std_15min_increment']['scen']:.3f}/{v['std_15min_increment']['obs']:.3f}  "
          f"{100 * diff.mean() / bb.mean():+.2f}% [{100 * lo / bb.mean():+.2f},{100 * hi / bb.mean():+.2f}]  {wins}/{len(common)}")
json.dump(out, open(P / 'summary_v2.json', 'w'), indent=1)
