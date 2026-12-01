"""Prototype dataset v2: day-ahead 24 h (96 x 15 min), 2022-2024, 24 h history.
Origin t0 = 15 UTC (23:00 BJT) on D-1; Pangu issue 00 UTC D-1; targets t0 + 15 min * k, k = 1..96.
Condition per 15-min step: 10 Pangu station features + decoupled u100 (per-farm GBDT Pangu -> ERA5 100 m, fit 2022-2023)
+ its power-curve value g(u100) (isotonic on ERA5 100 m, fit 2022-2023) + hour-of-day sin/cos + step index.
History: 96 x 15-min power ending at t0 (24 h).
Split by target day D (BJT): train = 2022-2023; val = 2024 odd months; test = 2024 even months;
the first and last day of every 2024 month are left out (1-day gap between interleaved val/test months).
Output: output/proto/dataset2.npz"""
import datetime as dt, os, time; _t0 = time.time()
import numpy as np, h5py
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
from power_tests import station_weather

FEATS = ['spd10', 'spd1000', 'spd925', 'u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl']
HL = 96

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
    Fn = len(issue); fvalid = issue + lead * 3600; fhod = (fvalid // 3600) % 24
    PF = np.stack([PST[f] for f in FEATS], -1)
    U100 = np.full((Fn, S), np.nan, np.float32); GP = np.full((Fn, S), np.nan, np.float32)
    trw = np.ones(n, bool)                                     # 2022-2023: all training years
    for s in range(S):
        u = W['E_spd100'][:, s]
        a = trw & np.isfinite(u) & np.isfinite(cf_h[:, s])
        g = power_curve(u[a], cf_h[a, s])
        Xh = np.stack([W['P_' + f][:, s] for f in FEATS] + [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1)
        a1 = trw & np.isfinite(Xh).all(1) & np.isfinite(u)
        m1 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(Xh[a1], u[a1])
        Xf = np.concatenate([PF[:, s], np.sin(2 * np.pi * fhod / 24)[:, None], np.cos(2 * np.pi * fhod / 24)[:, None]], 1)
        ok = np.isfinite(Xf).all(1)
        U100[ok, s] = m1.predict(Xf[ok]); GP[ok, s] = g.predict(U100[ok, s])
        print('stage1', s, round(time.time() - _t0), flush=True)
    if os.environ.get('U100_CACHE'): np.save(os.environ['U100_CACHE'], U100)   # reused by roll_data.py (same GBDT fit)
    FR = np.concatenate([PF, U100[..., None], GP[..., None]], -1)
    hours2 = T0 + np.arange(n2) * 3600; hod2 = (hours2 // 3600) % 24
    org = np.flatnonzero((hod2 == 15) & (np.arange(n2) * 4 >= HL) & (np.arange(n2) + 25 < n2))
    D = len(org); K = 96
    iss = ((hours2[org] - 15 * 3600) // 86400) * 86400
    k = np.arange(1, K + 1)
    tq = org[:, None] * 4 + k[None]
    hfl = tq // 4; frac = (tq % 4) / 4.0
    ld0 = (hours2[hfl] - iss[:, None]) // 3600
    f0 = frame_of(np.repeat(iss, K), ld0.ravel()).reshape(D, K); f1 = frame_of(np.repeat(iss, K), (ld0 + 1).ravel()).reshape(D, K)
    ok = (f0 >= 0) & (f1 >= 0)
    C = (1 - frac)[..., None, None] * FR[np.maximum(f0, 0)] + frac[..., None, None] * FR[np.maximum(f1, 0)]
    C[~ok] = np.nan
    th = ((tq * 900 + T0) // 3600 % 24 + (tq % 4) / 4.0)
    cyc = np.stack([np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24), np.broadcast_to(k / K, (D, K))], -1)
    cond = np.concatenate([C.transpose(0, 2, 1, 3), np.broadcast_to(cyc[:, None], (D, S, K, 3))], -1).astype(np.float32)
    y = Q[tq].transpose(0, 2, 1).astype(np.float32)
    hist = Q[org[:, None] * 4 - np.arange(HL - 1, -1, -1)[None]].transpose(0, 2, 1).astype(np.float32)
    od = np.array([dt.datetime.utcfromtimestamp(int(x) + 8 * 3600 + 3600).date() for x in hours2[org]])   # target day D (BJT)
    split = np.full(D, -1)
    split[np.array([d.year in TRAIN_YEARS for d in od])] = 0
    def edge(d):
        nxt = d + dt.timedelta(days=1); prv = d - dt.timedelta(days=1)
        return nxt.month != d.month or prv.month != d.month
    for i, d in enumerate(od):
        if d.year == TEST_YEAR and not edge(d):
            split[i] = 1 if d.month % 2 == 1 else 2
    (OUT / 'proto').mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'proto/dataset2.npz', cond=cond, y=y, hist=hist, split=split, origin_unix=hours2[org],
                        feat_names=np.array(FEATS + ['u100_dec', 'gpow_dec', 'hod_sin', 'hod_cos', 'step']))
    print('D', D, 'cond', cond.shape, 'hist', hist.shape, 'split counts', [(i, int((split == i).sum())) for i in [-1, 0, 1, 2]],
          'cond nan', float(np.isnan(cond).mean()), 'y nan', float(np.isnan(y).mean()), flush=True)
