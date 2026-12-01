"""Per-farm comparison on the 20 selected farms: pooled model (one model, all farms, evaluated per farm) vs per-farm model
(trained on that farm only), for DAR (p=0.1, 0.3), Gaussian head + copula, quantile GBDT + copula.
usage: python perfarm_compare.py <TAG>   (TAG '' = raw data, '_clean' = NaN and outage/curtail/frozen samples removed)"""
import json, sys
import numpy as np
from pathlib import Path

P = Path(__file__).resolve().parent.parent / 'output' / 'proto'
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
SEL = json.load(open(P / 'farm_stats_2022.json'))['selected_20']
MODELS = {'DAR p0.1': ('DAR_c1_p0.1', 'DAR_c1_p0.1'), 'DAR p0.3': ('DAR_c1_p0.3', 'DAR_c1_p0.3'),
          'GH+cop': ('GH', 'GH_cop'), 'QR+cop': ('QR', 'QR_cop')}
MET = ['CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'cover80', 'spread_skill', 'ES', 'VS_p0.5']


def load(f):
    p = P / f
    return json.load(open(p)) if p.exists() else None


tab = {}   # (model, 'pooled'|'perfarm') -> {farm: metrics}
for lab, (base, key) in MODELS.items():
    r = load(f'result_{base}{TAG}.json')
    if r and f'{key}_perfarm' in r:
        tab[(lab, 'pooled')] = {int(k): v for k, v in r[f'{key}_perfarm'].items() if int(k) in SEL}
    d = {}
    for f in SEL:
        stem = base.replace('GH', f'GH_f{f}').replace('QR', f'QR_f{f}') if base in ('GH', 'QR') else f'{base}_f{f}'
        r = load(f'result_{stem}{TAG}.json')
        k = {'GH': f'GH_f{f}_cop', 'QR': f'QR_f{f}_cop'}.get(base, stem)
        if r and k in r: d[f] = r[k]
    if d: tab[(lab, 'perfarm')] = d

out = {'TAG': TAG, 'farms': SEL, 'summary': {}, 'per_farm_crps15': {}}
print(f'TAG={TAG!r}  20 farms {SEL}')
print(f"{'model':10s} {'train':8s} {'n':>3s} " + ' '.join(f'{m:>11s}' for m in MET))
for (lab, how), d in tab.items():
    fs = sorted(d)
    row = {m: float(np.mean([d[f][m] for f in fs])) for m in MET}
    out['summary'][f'{lab}|{how}'] = dict(n_farms=len(fs), **row)
    print(f'{lab:10s} {how:8s} {len(fs):3d} ' + ' '.join(f'{row[m]:11.4f}' for m in MET))
# paired per-farm comparisons on CRPS_15min
print('\npaired CRPS_15min comparisons (farms where both exist): mean rel. diff, #farms A better')
pairs = [(('DAR p0.3', 'perfarm'), ('DAR p0.3', 'pooled')), (('DAR p0.1', 'perfarm'), ('DAR p0.1', 'pooled')),
         (('GH+cop', 'perfarm'), ('GH+cop', 'pooled')), (('QR+cop', 'perfarm'), ('QR+cop', 'pooled')),
         (('DAR p0.3', 'pooled'), ('QR+cop', 'pooled')), (('DAR p0.3', 'perfarm'), ('QR+cop', 'perfarm')),
         (('DAR p0.3', 'perfarm'), ('QR+cop', 'pooled'))]
out['paired'] = {}
for A, B in pairs:
    if A not in tab or B not in tab: continue
    fs = sorted(set(tab[A]) & set(tab[B]))
    a = np.array([tab[A][f]['CRPS_15min'] for f in fs]); b = np.array([tab[B][f]['CRPS_15min'] for f in fs])
    rel = 100 * (a / b - 1)
    out['paired'][f'{A[0]}|{A[1]} vs {B[0]}|{B[1]}'] = dict(n=len(fs), mean_rel_pct=float(rel.mean()), median_rel_pct=float(np.median(rel)), A_better=int((a < b).sum()))
    print(f'{A[0]}|{A[1]:8s} vs {B[0]}|{B[1]:8s}  n={len(fs):2d}  mean {rel.mean():+6.2f}%  median {np.median(rel):+6.2f}%  A better on {(a < b).sum():2d}')
print('\nper-farm CRPS_15min')
cols = list(tab)
print('farm ' + ' '.join(f'{c[0][:8]}|{c[1][:4]:>4s}' for c in cols))
for f in SEL:
    vals = [tab[c].get(f, {}).get('CRPS_15min', np.nan) for c in cols]
    out['per_farm_crps15'][f] = {f'{c[0]}|{c[1]}': float(v) for c, v in zip(cols, vals)}
    best = np.nanargmin(vals)
    print(f'{f:4d} ' + ' '.join(('*' if i == best else ' ') + f'{v:12.4f}' for i, v in enumerate(vals)))
json.dump(out, open(P / f'perfarm_summary{TAG or "_raw"}.json', 'w'), indent=1)
