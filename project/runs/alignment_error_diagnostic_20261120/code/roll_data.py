"""Rolling-origin TRAINING samples for single-farm S-WODE (data augmentation against over-fitting).
For every Pangu issue I (00 UTC, daily) in the training period, origins o = I + {7, 9, ..., 21} h UTC (8 per issue,
BJT 15:00 .. 05:00; o = I + 15 h is the operational 23:00 BJT day-ahead origin), horizon (o, o + 24 h] at 15 min,
25 hourly Pangu knots at leads (o - I) .. (o - I) + 24 <= 45 h, 24 h power history ending at o.
Features per frame: identical to dataset2 (10 Pangu station features + decoupled u100 (GBDT fit 2022-2023, random_state 0)
+ its power-curve value), so the rolling samples share the feature definition of the daily protocol.
Keep a rolling sample only if every daily-protocol sample whose target window intersects (o - 24 h, o + 24 h] is a training
sample (split 0) that passed the cleaning (no NaN / outage / curtailment / frozen in target or history).
Val / test are NOT changed (daily 23:00 BJT protocol, 2024).
Output: output/proto/rolldata.npz  (farm-indexed arrays)"""
import numpy as np, h5py
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
from power_tests import station_weather

FEATS = ['spd10', 'spd1000', 'spd925', 'u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl']
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
import os
if os.environ.get('ROLL_FARMS') == 'J53':   # joint cluster training: all 56 stations except 40, 47, 51 (capacity level shift in 2024)
    FARMS = [s for s in range(56) if s not in (40, 47, 51)]
if os.environ.get('ROLL_FARMS') == 'ALL':   # every farm in the power file (Fujian: the 37 selected farms)
    import h5py as _h
    with _h.File(POWER_H5, 'r') as _f: FARMS = list(range(_f['power/station_mw'].shape[1]))
ROLL_OUT = os.environ.get('ROLL_OUT', 'rolldata.npz')
OFFS = [7, 9, 11, 13, 15, 17, 19, 21]

if __name__ == '__main__':
    with h5py.File(POWER_H5, 'r') as f:
        t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
    m = (t >= T0) & (t < T2); t = t[m]
    cf = mw[m] / cap[None]; cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
    n2 = (T2 - T0) // 3600; S = cf.shape[1]
    Q = np.full((n2 * 4, S), np.nan, np.float32); Q[(t - T0) // 900] = cf
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600; hod = (hours // 3600) % 24
    cf_h = Q[0:n * 4:4]
    W = station_weather(); PST, frame_of = W['PST'], W['frame_of']
    raw, issue, lead = load_pangu()
    fvalid = issue + lead * 3600; fhod = (fvalid // 3600) % 24
    PF = np.stack([PST[f] for f in FEATS], -1)
    Z = np.load(OUT / 'proto/dataset2.npz'); MK = np.load(OUT / 'proto/sample_masks2.npz')
    split, org = Z['split'], Z['origin_unix']
    keepd = MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist']
    out = {k: [] for k in ['kn', 'hist', 'y', 'oh', 'doy', 'farm', 'origin']}
    issues = np.arange(T0 - 86400, T1, 86400)
    UC = np.load(os.environ['U100_CACHE']) if os.environ.get('U100_CACHE') else None   # GBDT u100 from proto_data2.py
    for s in FARMS:
        u = W['E_spd100'][:, s]
        a = np.isfinite(u) & np.isfinite(cf_h[:, s])
        g = power_curve(u[a], cf_h[a, s])
        Xh = np.stack([W['P_' + f][:, s] for f in FEATS] + [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1)
        a1 = np.isfinite(Xh).all(1) & np.isfinite(u)
        Xf = np.concatenate([PF[:, s], np.sin(2 * np.pi * fhod / 24)[:, None], np.cos(2 * np.pi * fhod / 24)[:, None]], 1)
        okf = np.isfinite(Xf).all(1)
        FR = np.full((len(issue), 12), np.nan, np.float32); FR[okf, :10] = PF[okf, s]
        if UC is not None: FR[okf, 10] = UC[okf, s]
        else:
            m1 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(Xh[a1], u[a1])
            FR[okf, 10] = m1.predict(Xf[okf])
        FR[okf, 11] = g.predict(FR[okf, 10])
        cnt = 0
        for I in issues:
            for o in OFFS:
                ou = I + o * 3600
                if ou - 86400 < T0 or ou + 86400 >= T1: continue
                fr = frame_of(np.full(25, I), o + np.arange(25))
                if (fr < 0).any(): continue
                kn = FR[fr]
                if not np.isfinite(kn).all(): continue
                k0 = (ou - T0) // 900
                hi = Q[k0 - 95:k0 + 1, s]; yy = Q[k0 + 1:k0 + 97, s]
                if not (np.isfinite(hi).all() and np.isfinite(yy).all()): continue
                dd = np.flatnonzero((org + 86400 > ou - 86400) & (org < ou + 86400))   # daily samples intersecting the window
                if len(dd) == 0 or not (keepd[dd, s].all() and (split[dd] == 0).all()): continue
                out['kn'].append(kn); out['hist'].append(hi); out['y'].append(yy)
                out['oh'].append(((ou // 3600) + 8) % 24); out['doy'].append(((ou + 8 * 3600) % (365.25 * 86400)) / (365.25 * 86400))
                out['farm'].append(s); out['origin'].append(ou); cnt += 1
        print('farm', s, 'rolling train samples', cnt, flush=True)
    np.savez_compressed(OUT / 'proto' / ROLL_OUT, **{k: np.array(v, np.float32 if k in ('kn', 'hist', 'y', 'doy') else np.int64) for k, v in out.items()})
    print('saved', len(out['farm']), flush=True)
