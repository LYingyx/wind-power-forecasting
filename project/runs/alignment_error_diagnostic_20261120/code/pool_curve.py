"""Pooled power curve for gpow_dec: one isotonic fit of hourly capacity factor on ERA5 100 m speed over all source farms
(Jilin 53 = pad8 minus 40, 47, 51), 2022-2023 only. Points flagged as outage (cf <= 0.01 at speed >= 6 m/s) are dropped.
usage: REGION=JL python pool_curve.py OUTFILE.npz
       REGION=JL|FJ python pool_curve.py POINTS.npz --points   (save the (u, cf) points only; Fujian = all 37 farms)
       python pool_curve.py OUTFILE.npz --combine P1.npz P2.npz ...   (one isotonic fit over the points of several regions)"""
import sys, numpy as np, h5py
from sklearn.isotonic import IsotonicRegression
if '--combine' in sys.argv:
    P = [np.load(x) for x in sys.argv[3:]]; u = np.concatenate([p['u'] for p in P]); c = np.concatenate([p['c'] for p in P])
    g = IsotonicRegression(out_of_bounds='clip').fit(u, c); grid = np.round(np.arange(0, 35.01, 0.1), 2)
    np.savez(sys.argv[1], u=grid, g=g.predict(grid))
    print('points', len(u), 'per region', [len(p['u']) for p in P], 'g at 4/6/8/10/12/15 m/s', [round(float(x), 3) for x in g.predict([4, 6, 8, 10, 12, 15])])
    sys.exit()
from common import *
with h5py.File(POWER_H5, 'r') as f:
    t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
FARMS = list(range(37)) if REGION == 'FJ' else [s for s in range(56) if s not in (40, 47, 51)]
n = (T1 - T0) // 3600; m = (t >= T0) & (t < T1) & ((t - T0) % 3600 == 0)
cf = np.full((n, mw.shape[1]), np.nan); cf[(t[m] - T0) // 3600] = mw[m] / cap[None]
cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
slat, slon, _ = stations(); sr, sc = frac_index(slat, slon); w = np.load(OUT / 'era5_100m.npy')
E = bilinear(speed(w[:, 0], w[:, 1]), np.broadcast_to(sr, (n, len(sr))), np.broadcast_to(sc, (n, len(sr))))[0]
u, c = E[:, FARMS].ravel(), cf[:, FARMS].ravel(); a = np.isfinite(u) & np.isfinite(c) & ~((c <= 0.01) & (u >= 6))
if '--points' in sys.argv: np.savez(sys.argv[1], u=u[a], c=c[a]); print(REGION, 'points', int(a.sum())); sys.exit()
g = IsotonicRegression(out_of_bounds='clip').fit(u[a], c[a]); grid = np.round(np.arange(0, 35.01, 0.1), 2)
np.savez(sys.argv[1], u=grid, g=g.predict(grid))
print('points', int(a.sum()), 'g at 4/6/8/10/12/15 m/s', [round(float(x), 3) for x in g.predict([4, 6, 8, 10, 12, 15])])
