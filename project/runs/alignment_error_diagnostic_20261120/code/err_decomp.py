"""Decomposition of the day-ahead power forecast error into a grid-scale weather-forecast part and a below-grid part.
V  = ERA5 100 m wind speed at the station (grid-scale 'truth'), Vh = Pangu-operational forecast of it (GBDT on the 10 Pangu
station features + hour, the u100_dec feature of the forecasting data; same issue rule as the daily protocol, leads 15-38 h).
g  = isotonic power curve P ~ V. Fit GBDT and g on 2022, evaluate on 2023 (hourly).
  e_wx   = g(V) - g(Vh)      grid-scale weather forecast error mapped to power
  e_sub  = P - g(V)          below the reanalysis: sub-grid meteorology + weather-to-power conversion
  e_tot  = P - g(Vh) = e_wx + e_sub
Time scales: autocorrelation; share of variance in the 6 h moving average (slow) and in the daily (operational day) mean."""
import sys, json, numpy as np, h5py
sys.path.insert(0, '.')
from common import *
from power_tests import station_weather
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
FEATS = ['spd10', 'spd1000', 'spd925', 'u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl']
with h5py.File(POWER_H5, 'r') as f:
    t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
m = (t >= T0) & (t < T1); t = t[m]; cf = mw[m] / cap[None]; cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
S = cf.shape[1]; n = (T1 - T0) // 3600
Q = np.full((n * 4 + 4, S), np.nan, np.float32); Q[(t - T0) // 900] = cf
P = np.stack([np.nanmean(Q[max(0, 4 * h - 2):4 * h + 2], 0) for h in range(n)])
W = station_weather(); V = np.sqrt(W['E_u100'] ** 2 + W['E_v100'] ** 2)
hod = ((T0 + np.arange(n) * 3600) // 3600) % 24; y22 = (T0 + np.arange(n) * 3600) < 1672531200
Z = np.load(OUT / 'proto/dataset2.npz'); MK = np.load(OUT / 'proto/sample_masks2.npz')
org, keepd = Z['origin_unix'], MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist']
def acf(x, L):
    a, b = x[:-L], x[L:]; k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])
def slow_share(x, L):
    k = np.isfinite(x); xs = np.convolve(np.nan_to_num(x), np.ones(L) / L, 'same'); c = np.convolve(k.astype(float), np.ones(L) / L, 'same')
    ma = np.where(c > 0.75, xs / np.maximum(c, 1e-9), np.nan); ok = k & np.isfinite(ma)
    return float(np.var(ma[ok]) / np.var(x[ok]))
res = {}
for s in range(S):
    X = np.stack([W['P_' + f][:, s] if f in ('u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl') else None for f in FEATS if f in ('u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl')], 1)
    sp = lambda a, b: np.sqrt(W['P_' + a][:, s] ** 2 + W['P_' + b][:, s] ** 2)
    X = np.concatenate([np.stack([sp('u10', 'v10'), sp('u1000', 'v1000'), sp('u925', 'v925')], 1), X, np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1)], 1)
    v, p = V[:, s], P[:, s]; okx = np.isfinite(X).all(1) & np.isfinite(v)
    tr = okx & y22
    if tr.sum() < 3000: continue
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(X[tr], v[tr])
    vh = np.full(n, np.nan); vh[okx] = gb.predict(X[okx])
    a22 = y22 & np.isfinite(v) & np.isfinite(p)
    g = IsotonicRegression(out_of_bounds='clip').fit(v[a22], p[a22])
    gv = np.where(np.isfinite(v), g.predict(np.nan_to_num(v)), np.nan); gh = np.where(np.isfinite(vh), g.predict(np.nan_to_num(vh)), np.nan)
    # evaluation: 2023 hours inside clean operational days only
    ev = np.zeros(n, bool)
    for o, k in zip(org, keepd[:, s]):
        h0 = int((o + 3600 - T0) // 3600)
        if k and o + 3600 >= 1672531200 and h0 + 24 <= n: ev[h0:h0 + 24] = True
    e_wx, e_sub = np.where(ev, gv - gh, np.nan), np.where(ev, p - gv, np.nan); e_tot = e_wx + e_sub
    k = np.isfinite(e_tot)
    if k.sum() < 2000: continue
    vt = np.var(e_tot[k])
    r = dict(n=int(k.sum()), var_tot=float(vt), share_wx=float(np.var(e_wx[k]) / vt), share_sub=float(np.var(e_sub[k]) / vt),
             share_cov=float(2 * np.cov(e_wx[k], e_sub[k])[0, 1] / vt), corr=float(np.corrcoef(e_wx[k], e_sub[k])[0, 1]),
             wind_rmse=float(np.sqrt(np.nanmean(np.where(ev, v - vh, np.nan) ** 2))))
    for nm, e in (('wx', e_wx), ('sub', e_sub), ('tot', e_tot)):
        r[nm] = dict(ac={L: acf(e, L) for L in (1, 3, 6, 12, 24)}, slow6=slow_share(e, 6), daily=slow_share(e, 24))
    res[s] = r
json.dump(res, open(OUT / 'proto/forecast_error_decomposition.json', 'w'), indent=1, default=float)
md = lambda f: float(np.median([f(r) for r in res.values()]))
print(f'stations {len(res)}; wind RMSE (Pangu-GBDT vs ERA5 100 m) {md(lambda r: r["wind_rmse"]):.2f} m/s')
print(f'variance shares of total power error: weather (grid) {md(lambda r: r["share_wx"]):.2f}  below-grid {md(lambda r: r["share_sub"]):.2f}  2cov {md(lambda r: r["share_cov"]):.2f}  corr {md(lambda r: r["corr"]):.2f}')
for nm in ('wx', 'sub', 'tot'):
    print(f'{nm:4s} acf 1/3/6/12/24h ' + ' '.join(f'{md(lambda r: r[nm]["ac"][L]):.2f}' for L in (1, 3, 6, 12, 24))
          + f'   share of variance in 6h mean {md(lambda r: r[nm]["slow6"]):.2f}  in 24h mean {md(lambda r: r[nm]["daily"]):.2f}')
