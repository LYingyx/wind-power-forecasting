"""Is the Pangu-vs-ERA5 hub-height wind error learnable?  e = V_era5_100m - Vh, Vh = GBDT(Pangu station features + hour)
fitted on 2022 (the u100_dec feature).  On 2023 (hourly, day-ahead leads 15-38 h):
 (1) mean: can a second GBDT on the same inputs (+ month) still predict e?  (R2 of e on 2023)
 (2) spread: does the conditional std vary with the weather state?  GBDT for |e| fitted on 2022 -> 2023:
     correlation of predicted vs actual |e|, and the ratio of the std of e between the top and bottom quintile of predicted |e|;
     std of e by forecast wind-speed bin and by season
 (3) time structure: autocorrelation of e at 1/3/6/12 h
 (4) power relevance: the power-curve slope g'(Vh) weights the wind error (error in power = g' e)"""
import sys, json, numpy as np
sys.path.insert(0, '.')
from common import *
from power_tests import station_weather
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
W = station_weather(); n = W['E_u100'].shape[0]; S = W['E_u100'].shape[1]
V = np.sqrt(W['E_u100'] ** 2 + W['E_v100'] ** 2)
tt = T0 + np.arange(n) * 3600; hod = (tt // 3600) % 24; y22 = tt < 1672531200
mon = ((tt + 8 * 3600) // 86400 * 86400); mon = np.array([int(np.datetime64(int(x), 's').astype('datetime64[M]').astype(int) % 12) for x in tt])
sp = lambda s, a, b: np.sqrt(W['P_' + a][:, s] ** 2 + W['P_' + b][:, s] ** 2)
res = {}
for s in range(S):
    X = np.column_stack([sp(s, 'u10', 'v10'), sp(s, 'u1000', 'v1000'), sp(s, 'u925', 'v925')] + [W['P_' + f][:, s] for f in ('u10', 'v10', 'u925', 'v925', 't2m', 't925', 'msl')]
                        + [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)])
    v = V[:, s]; ok = np.isfinite(X).all(1) & np.isfinite(v); tr, te = ok & y22, ok & ~y22
    if tr.sum() < 3000 or te.sum() < 3000: continue
    gb = HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(X[tr], v[tr])
    vh = np.full(n, np.nan); vh[ok] = gb.predict(X[ok]); e = v - vh
    Xm = np.column_stack([X, np.sin(2 * np.pi * mon / 12), np.cos(2 * np.pi * mon / 12), vh])
    # (1) residual mean predictability: fit on half of 2022 residuals? use 2022 in-sample residual is biased -> cross-fit by month parity
    a = tr & (mon % 2 == 0); b = te
    gm = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(Xm[a], e[a])
    r2_mean = 1 - np.mean((e[b] - gm.predict(Xm[b])) ** 2) / np.var(e[b])
    # (2) conditional spread
    gs = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(Xm[a], np.abs(e[a]))
    ps = gs.predict(Xm[b]); eb = e[b]; q = np.quantile(ps, [0.2, 0.8])
    std_lo, std_hi = eb[ps <= q[0]].std(), eb[ps >= q[1]].std()
    bins = [0, 4, 7, 10, 30]; byv = [float(eb[(vh[b] >= bins[i]) & (vh[b] < bins[i + 1])].std()) for i in range(4)]
    seas = {k: float(eb[np.isin(mon[b], m_)].std()) for k, m_ in (('DJF', [11, 0, 1]), ('MAM', [2, 3, 4]), ('JJA', [5, 6, 7]), ('SON', [8, 9, 10]))}
    ee = np.where(te, e, np.nan)
    acf = {L: float(np.corrcoef(ee[:-L][np.isfinite(ee[:-L]) & np.isfinite(ee[L:])], ee[L:][np.isfinite(ee[:-L]) & np.isfinite(ee[L:])])[0, 1]) for L in (1, 3, 6, 12)}
    res[s] = dict(rmse=float(eb.std()), bias=float(eb.mean()), r2_mean=float(r2_mean), corr_spread=float(np.corrcoef(ps, np.abs(eb))[0, 1]),
                  std_ratio_hi_lo=float(std_hi / std_lo), std_by_speed=byv, std_by_season=seas, acf=acf)
json.dump(res, open(OUT / 'proto/pangu_era5_error_learnability.json', 'w'), indent=1, default=float)
md = lambda f: float(np.nanmedian([f(r) for r in res.values()]))
print(f'stations {len(res)};  2023 wind error std {md(lambda r: r["rmse"]):.2f} m/s, bias {md(lambda r: r["bias"]):+.2f}')
print(f'(1) mean still predictable from the same inputs (+month): R2 {md(lambda r: r["r2_mean"]):.3f}')
print(f'(2) spread: corr(predicted |e|, |e|) {md(lambda r: r["corr_spread"]):.2f};  std top/bottom quintile of predicted spread {md(lambda r: r["std_ratio_hi_lo"]):.2f}')
print('    std by forecast speed [0-4,4-7,7-10,>10 m/s] ' + ' '.join(f'{md(lambda r: r["std_by_speed"][i]):.2f}' for i in range(4)))
print('    std by season ' + ' '.join(f'{k} {md(lambda r: r["std_by_season"][k]):.2f}' for k in ('DJF', 'MAM', 'JJA', 'SON')))
print('(3) acf 1/3/6/12 h ' + ' '.join(f'{md(lambda r: r["acf"][L]):.2f}' for L in (1, 3, 6, 12)))
