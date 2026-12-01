"""MAE (ensemble median) / RMSE (ensemble mean) / CRPS of every finished joint model, 18 eval farms, seed mean; paired vs full model
(farm bootstrap 95 % CI); plus deterministic paths of the MSE-trained controls (detresult_*.json)"""
import json, glob, re, numpy as np, collections
D = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
E18 = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
R = collections.defaultdict(dict)
for fn in glob.glob(D + 'result_f*_s*_roll_esw*_J_*.json'):
    m = re.match(r'.*result_f(\d+)_s(\d+)_roll_esw(_nt)?_(J_\w+)\.json', fn); f, s, nt, v = int(m[1]), int(m[2]), m[3] or '', m[4]
    d = json.load(open(fn)); k = v + '_roll_esw' + nt
    if k in d: R[(v + nt, s)][f] = d[k]
def seeds(v): return sorted(s for (k, s) in R if k == v and all(f in R[(k, s)] for f in E18))
def arr(v, met): return np.array([[R[(v, s)][f][met] for f in E18] for s in seeds(v)])   # [seeds, farms]
FULL = 'J_SW_cdeaU_nt'
rows = []
for v in sorted({k for k, _ in R}):
    ss = seeds(v)
    if not ss: continue
    A = {m: arr(v, m) for m in ('MAE_median', 'RMSE_mean', 'CRPS_15min')}
    line = [v, len(ss)] + [A[m].mean() for m in A]
    com = [s for s in ss if s in seeds(FULL)]
    rel = []
    for m in ('MAE_median', 'RMSE_mean'):
        if v == FULL or not com: rel.append(None); continue
        a = np.array([[R[(v, s)][f][m] for f in E18] for s in com]).mean(0); b = np.array([[R[(FULL, s)][f][m] for f in E18] for s in com]).mean(0)
        rng = np.random.default_rng(0); bs = [100 * (a[i].mean() / b[i].mean() - 1) for i in (rng.integers(0, 18, 18) for _ in range(2000))]
        rel.append((100 * (a.mean() / b.mean() - 1), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    rows.append(line + rel)
rows.sort(key=lambda r: r[2])
print(f"{'model':24s} {'n':>2s} {'MAE':>8s} {'RMSE':>8s} {'CRPS':>8s}   MAE vs full [95%CI]        RMSE vs full [95%CI]")
for r in rows:
    fmt = lambda x: '        —               ' if x is None else f'{x[0]:+6.2f}% [{x[1]:+.2f},{x[2]:+.2f}]'
    print(f'{r[0]:24s} {r[1]:2d} {r[2]:8.5f} {r[3]:8.5f} {r[4]:8.5f}   {fmt(r[5]):26s} {fmt(r[6])}')
print('\ndeterministic paths of the MSE-trained controls (18 farms, seed mean):')
for v in ('J_GRUlin', 'J_GRUH', 'J_CDEdet', 'J_WODEd', 'J_WODEa', 'J_TS_Transformer', 'J_TS_TFT', 'J_TS_TiDE', 'J_TS_TimeXer', 'J_TS_DLinear', 'J_TS_NBEATSx', 'J_TS_TCN'):
    fs = sorted(glob.glob(D + f'detresult_{v}_roll_esw_nt_s*.json'))
    fs = [p for p in fs if all(str(f) in json.load(open(p)) for f in E18)]
    if not fs: continue
    mae = np.mean([np.mean([json.load(open(p))[str(f)]['MAE'] for f in E18]) for p in fs]); rmse = np.mean([np.mean([json.load(open(p))[str(f)]['RMSE'] for f in E18]) for p in fs])
    print(f'  {v:10s} seeds {len(fs)}  MAE {mae:.5f}  RMSE {rmse:.5f}')
json.dump([[x if not isinstance(x, tuple) else list(x) for x in r] for r in rows], open(D + 'point_summary_20261126.json', 'w'), indent=1, default=float)
