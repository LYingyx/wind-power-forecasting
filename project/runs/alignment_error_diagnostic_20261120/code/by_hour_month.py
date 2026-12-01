"""per lead hour (1..24) and per test month (2024 even months): MAE / RMSE / CRPS, 18 eval farms, seeds 0-4.
probabilistic models: MAE of ensemble median, RMSE of ensemble mean, fair CRPS; deterministic MSE models: their own path (MAE, RMSE)
persistence: observed initial power kept constant"""
import numpy as np, json, os, sys
sys.argv = ['swode_joint.py', 'J53', 'NONE']
import swode_joint as J, torch
R = str(J.R) + '/'; F = J.EVAL18
ENS = {'SDE': 'J_SW_cdeaU_roll_esw_nt', 'SDE_no_auto': 'J_SW_cdeU_roll_esw_nt', 'HET': 'J_HET_roll_esw', 'QR': 'J_QR_roll_esw',
       'WODE_paper+cop': 'J_WODE_cop_roll_esw', 'CDIF': 'J_CDIF_roll_esw'}
DET = {'WODE_anchor(det)': 'J_WODEa', 'Transformer(det)': 'J_TS_Transformer', 'TCN(det)': 'J_TS_TCN', 'CDE(det)': 'J_CDEdet', 'GRU_H(det)': 'J_GRUH'}
def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1)[None, :, None]
    return a - 0.5 * 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))
obs, mon, u0 = {}, {}, {}
for f in F:
    rt = np.flatnonzero(J.DATA[2]['farm'] == f); obs[f] = np.load(R + f'testobs_f{f}.npy').astype(np.float64)
    d = np.load(R + f'testdays_f{f}.npy'); mon[f] = (np.datetime64('2022-01-01') + d.astype('timedelta64[D]') + 1).astype('datetime64[M]').astype(int) % 12 + 1
    u0[f] = J.DATA[2]['hist'][torch.from_numpy(rt)][:, -1].cpu().numpy().astype(np.float64)
def acc_init(): return {k: np.zeros(24) for k in ('ae', 'se', 'cr', 'n')} | {'m': {}}
def add(A, md, mn, cr, o, mo):
    ok = np.isfinite(o); ae = np.where(ok, np.abs(md - o), 0); se = np.where(ok, (mn - o) ** 2, 0); c = np.where(ok, cr, 0) if cr is not None else None
    A['ae'] += ae.reshape(-1, 24, 4).sum((0, 2)); A['se'] += se.reshape(-1, 24, 4).sum((0, 2)); A['n'] += ok.reshape(-1, 24, 4).sum((0, 2))
    if c is not None: A['cr'] += c.reshape(-1, 24, 4).sum((0, 2))
    for m in np.unique(mo):
        s = mo == m; t = A['m'].setdefault(int(m), np.zeros(4)); t += [ae[s].sum(), se[s].sum(), 0 if c is None else c[s].sum(), ok[s].sum()]
res = {}
for name, tag in ENS.items():
    A = acc_init()
    for s in range(5):
        for f in F:
            p = R + f'ens_f{f}_{tag}_s{s}.npy'
            if not os.path.exists(p): continue
            E = np.load(p).astype(np.float64); o = obs[f]; add(A, np.median(E, 1), E.mean(1), fcrps(E, np.nan_to_num(o)), o, mon[f])
    res[name] = A
for name, v in DET.items():
    A = acc_init()
    for s in range(5):
        for f in F:
            p = R + f'det_f{f}_{v}_roll_esw_nt_s{s}.npy'
            if not os.path.exists(p): continue
            P = np.load(p).astype(np.float64); add(A, P, P, None, obs[f], mon[f])
    res[name] = A
A = acc_init()
for f in F: P = np.repeat(u0[f][:, None], 96, 1); add(A, P, P, None, obs[f], mon[f])
res['persistence'] = A
out = {}
print('MAE by lead hour (1..24):')
for n, A in res.items():
    mae = A['ae'] / A['n']; out[n] = dict(MAE_hour=mae.tolist(), RMSE_hour=np.sqrt(A['se'] / A['n']).tolist(), CRPS_hour=(A['cr'] / A['n']).tolist())
    print(f'{n:18s} ' + ' '.join(f'{x:.3f}' for x in mae))
print('\nCRPS by lead hour:')
for n in ENS: print(f'{n:18s} ' + ' '.join(f'{x:.3f}' for x in out[n]['CRPS_hour']))
print('\nby month: MAE / RMSE / CRPS')
for n, A in res.items():
    out[n]['month'] = {m: dict(MAE=v[0] / v[3], RMSE=np.sqrt(v[1] / v[3]), CRPS=(v[2] / v[3] if n in ENS else None)) for m, v in sorted(A['m'].items())}
    print(f'{n:18s} ' + '  '.join(f"{m:2d}: {d['MAE']:.4f}/{d['RMSE']:.4f}" + (f"/{d['CRPS']:.4f}" if d['CRPS'] is not None else '') for m, d in out[n]['month'].items()))
json.dump(out, open(R + 'by_hour_month_20261127.json', 'w'), indent=1)
