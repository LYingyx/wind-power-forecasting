"""Calibration at all interval widths, from the saved 50-member test ensembles (ens_f{farm}_{tag}_s{seed}.npy, [days, M, 96]).
REGION=JL|FJ, SEEDSET=main|rand (same farms / seeds as prov_summary.py). Per model: average over seeds of the farm means of
- central prediction intervals at nominal 10..90 % and 95 % (empirical member quantiles, linear interpolation, bounds inclusive):
  coverage, mean width, interval score IS_a = (u - l) + 2/a (l - y)+ + 2/a (y - u)+, a = 1 - level (Gneiting & Raftery 2007)
- average absolute coverage error over the 10 levels (ACE)
- randomized PIT histogram (10 bins; ties at zero power randomized) and its max deviation from 0.1
- 80 % coverage by lead block (0-6, 6-12, 12-18, 18-24 h) and of the daily-mean power (50 / 80 / 90 %)
- ensemble CRPS (fair estimator) of the 15-min values and of the daily-mean power
Paired vs the CAR model: IS80 / IS90 / ACE (farm bootstrap CI). Output: <swode dir>/cover_multi_{REGION}_{SEEDSET}.json"""
import json, os, numpy as np
REG = os.environ.get('REGION', 'JL'); SS = os.environ.get('SEEDSET', 'main')
D = ('/shared_data_ssd3/liying/fujian_proto/output/proto/swode/' if REG == 'FJ' else
     '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/')
FARMS = list(range(37)) if REG == 'FJ' else [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
DROP = [int(x) for x in os.environ.get('FJDROP', '').split(',') if x]   # Fujian farms removed (separate output tree, env SUMDIR)
if REG == 'FJ' and DROP:
    FARMS = [f for f in FARMS if f not in DROP]; D = os.environ['SUMDIR'].rstrip('/') + '/'; assert 'drop' in D
NTAG = f'_{len(FARMS)}farms' if DROP else ''
if os.environ.get('ODDSUM') == '1':   # independent test on the 2024 odd months (odd_eval.py output tree)
    D = os.environ['SUMDIR'].rstrip('/') + '/'; assert 'odd' in D; NTAG += '_odd'
SEEDS = [0, 1, 2, 3, 4] if SS == 'main' else [271164688, 621370680, 1581198921, 1772121561, 1842263487]
REF = 'CAR'
MODELS = {'CAR': 'J_SW_cdea_car_roll_esw_nt', 'OU': 'J_SW_cdeaU_roll_esw_nt', 'noU': 'J_SW_cdea_roll_esw_nt',
          'HET': 'J_HET_roll_esw', 'QR': 'J_QR_roll_esw', 'WODE_cop': 'J_WODE_cop_roll_esw', 'Transformer': 'J_TS_Transformer_cop_roll_esw_nt',
          'TCN': 'J_TS_TCN_cop_roll_esw_nt', 'CDEdet': 'J_CDEdet_cop_roll_esw_nt', 'GRUH': 'J_GRUH_cop_roll_esw_nt',
          'GRUlin': 'J_GRUlin_cop_roll_esw_nt', 'GRUhr': 'J_GRUhr_cop_roll_esw_nt', 'CDIF': 'J_CDIF_roll_esw', 'DARc': 'J_DARc_roll_esw'}
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; BLK = [(0, 24), (24, 48), (48, 72), (72, 96)]
rng = np.random.default_rng(0)


def fcrps(E, o):   # E [N, M, T], o [N, T]
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape(1, M, 1)
    return a - ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))


def farm_metrics(E, o):
    ok = np.isfinite(o); out = {}
    qs = sorted({q for a in LV for q in ((1 - a) / 2, (1 + a) / 2)}); Q = dict(zip(qs, np.quantile(E, qs, axis=1)))
    for a in LV:
        l, u = Q[(1 - a) / 2], Q[(1 + a) / 2]; al = 1 - a; y = o
        cov = ((y >= l - 1e-6) & (y <= u + 1e-6))[ok]; w = (u - l)[ok]
        IS = (u - l + 2 / al * np.clip(l - y, 0, None) + 2 / al * np.clip(y - u, 0, None))[ok]
        out[f'cov{int(a * 100)}'] = float(cov.mean()); out[f'width{int(a * 100)}'] = float(w.mean()); out[f'IS{int(a * 100)}'] = float(IS.mean())
        if a == 0.8:
            for b0, b1 in BLK:
                okb = ok[:, b0:b1]; out[f'cov80_{b0 // 4}-{b1 // 4}h'] = float(((y >= l - 1e-6) & (y <= u + 1e-6))[:, b0:b1][okb].mean())
    out['ACE'] = float(np.mean([abs(out[f'cov{int(a * 100)}'] - a) for a in LV]))
    below = (E < o[:, None]).sum(1); ties = (np.abs(E - o[:, None]) < 1e-6).sum(1); M = E.shape[1]
    pit = (below + rng.random(o.shape) * (ties + 1)) / (M + 1); h = np.histogram(pit[ok], bins=10, range=(0, 1))[0] / ok.sum()
    out['PIT_hist'] = h.tolist(); out['PIT_maxdev'] = float(np.abs(h - 0.1).max())
    out['CRPS'] = float(fcrps(E, np.nan_to_num(o))[ok].mean())
    full = ok.all(1); Ed, od = E[full].mean(-1), o[full].mean(-1)
    for a in (0.5, 0.8, 0.9):
        l, u = np.quantile(Ed, [(1 - a) / 2, (1 + a) / 2], axis=1); out[f'day_cov{int(a * 100)}'] = float(((od >= l - 1e-6) & (od <= u + 1e-6)).mean())
    out['day_CRPS'] = float(fcrps(Ed[..., None], od[:, None])[:, 0].mean())
    return out


R = {}
for name, tag in MODELS.items():
    ss = [s for s in SEEDS if all(os.path.exists(D + f'ens_f{f}_{tag}_s{s}.npy') for f in FARMS)]
    if not ss: print('skip', name, flush=True); continue
    per = {(s, f): farm_metrics(np.load(D + f'ens_f{f}_{tag}_s{s}.npy').astype(np.float32), np.load(D + f'testobs_f{f}.npy').astype(np.float32))
           for s in ss for f in FARMS}
    R[name] = dict(seeds=ss, per=per); print(name, len(ss), flush=True)

res = {}
for name, r in R.items():
    keys = [k for k in next(iter(r['per'].values())) if k != 'PIT_hist']
    m = {k: float(np.mean([np.mean([r['per'][(s, f)][k] for f in FARMS]) for s in r['seeds']])) for k in keys}
    m['PIT_hist'] = np.mean([[r['per'][(s, f)]['PIT_hist'] for f in FARMS] for s in r['seeds']], (0, 1)).tolist(); m['seeds'] = len(r['seeds'])
    if name != REF and REF in R:
        com = [s for s in r['seeds'] if s in R[REF]['seeds']]
        for k in ('IS80', 'IS90', 'IS50', 'ACE'):
            A = {f: np.mean([R[name]['per'][(s, f)][k] for s in com]) for f in FARMS}; B = {f: np.mean([R[REF]['per'][(s, f)][k] for s in com]) for f in FARMS}
            st = lambda fs: 100 * (sum(A[f] for f in fs) / sum(B[f] for f in fs) - 1)
            bs = [st(list(rng.choice(FARMS, len(FARMS)))) for _ in range(1000)]
            m[k + '_vs_CAR'] = dict(rel=st(FARMS), farm_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    res[name] = m
json.dump(dict(region=REG, seedset=SS, farms=len(FARMS), levels=LV, models=res), open(D + f'cover_multi_{REG}_{SS}{NTAG}.json', 'w'), indent=1)
print(f'=== {REG} {SS} farms {len(FARMS)}' + (f' (dropped {DROP})' if DROP else ''))
print('model        n  ' + ' '.join(f'c{int(a * 100):>3d}' for a in LV) + '   ACE   CRPS     IS80    IS90  w80    PITdev  d50   d80   d90')
for name, m in sorted(res.items(), key=lambda kv: kv[1]['CRPS']):
    print(f'{name:12s} {m["seeds"]}  ' + ' '.join(f'{m[f"cov{int(a * 100)}"]:.3f}'[1:] for a in LV)
          + f'  {m["ACE"]:.3f} {m["CRPS"]:.5f} {m["IS80"]:.4f} {m["IS90"]:.4f} {m["width80"]:.3f}  {m["PIT_maxdev"]:.3f}  '
          + ' '.join(f'{m[f"day_cov{a}"]:.3f}' for a in (50, 80, 90)))
print('80% coverage by lead block:')
for name, m in sorted(res.items(), key=lambda kv: kv[1]['CRPS']):
    print(f'{name:12s} ' + ' '.join(f'{m[f"cov80_{b0 // 4}-{b1 // 4}h"]:.3f}' for b0, b1 in BLK)
          + ('  IS80 vs CAR {rel:+.2f} [{farm_ci[0]:+.2f},{farm_ci[1]:+.2f}]'.format(**m['IS80_vs_CAR']) if 'IS80_vs_CAR' in m else ''))
