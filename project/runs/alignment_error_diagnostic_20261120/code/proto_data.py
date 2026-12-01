"""Prototype dataset: day-ahead 24 h, 96 x 15-min targets, manuscript protocol.
Origin t0 = 15 UTC (23:00 BJT) on D-1; Pangu issue 00 UTC D-1; target times t0 + 15 min * k, k = 1..96 (leads 15.25..39 h).
Condition per 15-min step (linear in time between hourly frames): 10 Pangu station features, decoupled u100 prediction
(per-farm GBDT Pangu -> ERA5 100 m, fit on 2022 hourly weather), its power-curve value g(u100) (isotonic on 2022 ERA5 100 m),
target hour-of-day sin/cos, step index.  History: 24 x 15-min power before t0 (incl. t0).
Splits by origin date: train 2022-01-01..2022-10-31, val 2022-11-01..2022-12-31, test 2023 (excl. Nov).  2024 untouched.
Output: output/proto/dataset.npz"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
from power_tests import load_power, station_weather

FEATS = ['spd10', 'spd1000', 'spd925', 'u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl']

if __name__ == '__main__':
    t15, cf15 = load_power()
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600
    S = cf15.shape[1]
    Q = np.full((n * 4, S), np.nan, np.float32); Q[(t15 - T0) // 900] = cf15
    cf_h = Q[0::4]
    W = station_weather(); PST, frame_of = W['PST'], W['frame_of']
    raw, issue, lead = load_pangu()
    hod = (hours // 3600) % 24
    tr22 = hours < 1672531200
    # per-frame station features + decoupled u100 & power
    Fn = len(issue); fvalid = issue + lead * 3600; fhod = (fvalid // 3600) % 24
    PF = np.stack([PST[f] for f in FEATS], -1)                                   # [Fn,S,10]
    U100 = np.full((Fn, S), np.nan, np.float32); GP = np.full((Fn, S), np.nan, np.float32)
    for s in range(S):
        u = W['E_spd100'][:, s]
        a = tr22 & np.isfinite(u) & np.isfinite(cf_h[:, s])
        g = IsotonicRegression(out_of_bounds='clip').fit(u[a], cf_h[a, s])
        Xh = np.stack([W['P_' + f][:, s] for f in FEATS] + [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1)
        a1 = tr22 & np.isfinite(Xh).all(1) & np.isfinite(u)
        m1 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(Xh[a1], u[a1])
        Xf = np.concatenate([PF[:, s], np.sin(2 * np.pi * fhod / 24)[:, None], np.cos(2 * np.pi * fhod / 24)[:, None]], 1)
        ok = np.isfinite(Xf).all(1)
        U100[ok, s] = m1.predict(Xf[ok]); GP[ok, s] = g.predict(U100[ok, s])
        if s % 10 == 0: print('stage1', s, flush=True)
    FR = np.concatenate([PF, U100[..., None], GP[..., None]], -1)                 # [Fn,S,12]
    # origins
    org = np.flatnonzero((hod == 15) & (np.arange(n) >= 6) & (np.arange(n) + 25 < n))
    D = len(org); K = 96
    iss = ((hours[org] - 15 * 3600) // 86400) * 86400
    k = np.arange(1, K + 1)
    tq = org[:, None] * 4 + k[None]                                              # 15-min index of targets
    hfl = tq // 4; frac = (tq % 4) / 4.0
    ld0 = (hours[hfl] - iss[:, None]) // 3600
    f0 = frame_of(np.repeat(iss, K), ld0.ravel()).reshape(D, K); f1 = frame_of(np.repeat(iss, K), (ld0 + 1).ravel()).reshape(D, K)
    ok = (f0 >= 0) & (f1 >= 0)
    C = (1 - frac)[..., None, None] * FR[np.maximum(f0, 0)] + frac[..., None, None] * FR[np.maximum(f1, 0)]   # [D,K,S,12]
    C[~ok] = np.nan
    th = ((tq * 900 + T0) // 3600 % 24 + (tq % 4) / 4.0)
    cyc = np.stack([np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24), np.broadcast_to(k / K, (D, K))], -1)
    cond = np.concatenate([C.transpose(0, 2, 1, 3), np.broadcast_to(cyc[:, None], (D, S, K, 3))], -1).astype(np.float32)  # [D,S,K,15]
    y = Q[tq].transpose(0, 2, 1).astype(np.float32)                              # [D,S,K]
    hist = Q[org[:, None] * 4 - np.arange(23, -1, -1)[None]].transpose(0, 2, 1).astype(np.float32)   # [D,S,24]
    import datetime as dt
    od = np.array([dt.datetime.utcfromtimestamp(int(x) + 8 * 3600 + 3600).date() for x in hours[org]])  # target day D (BJT)
    split = np.full(D, -1)
    split[(od >= dt.date(2022, 1, 1)) & (od <= dt.date(2022, 10, 31))] = 0
    split[(od >= dt.date(2022, 11, 1)) & (od <= dt.date(2022, 12, 31))] = 1
    split[(od >= dt.date(2023, 1, 1)) & (od <= dt.date(2023, 12, 31)) & np.array([d.month != 11 for d in od])] = 2
    (OUT / 'proto').mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'proto/dataset.npz', cond=cond, y=y, hist=hist, split=split, origin_unix=hours[org],
                        feat_names=np.array(FEATS + ['u100_dec', 'gpow_dec', 'hod_sin', 'hod_cos', 'step']))
    print('D', D, 'cond', cond.shape, 'split counts', [(i, int((split == i).sum())) for i in [-1, 0, 1, 2]],
          'cond nan frac', float(np.isnan(cond).mean()), 'y nan frac', float(np.isnan(y).mean()), flush=True)
