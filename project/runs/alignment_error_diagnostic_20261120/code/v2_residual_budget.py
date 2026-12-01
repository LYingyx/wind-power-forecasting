"""V2: where is the information missing?  Residual of the PERFECT-weather model r = cf - g(ERA5 100 m) (2023, hourly).
(1) error budget: Pangu-decoupled vs perfect ERA5 vs climatology (MSE)
(2) curtailment/outage-like share: hours with g(E100) >= 0.5 and cf < 0.5*g(E100); and cf ~ 0 while g >= 0.3
(3) persistence: autocorrelation of r at 1, 3, 6, 24, 72 h; share of r variance in daily means
(4) spatial structure: mean corr of r with nearest farm / all farms
(5) is r predictable from its own recent past (origin-known state)? AR on r at origin for 24 h protocol leads."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from common import *
from power_tests import load_power, split_masks

if __name__ == '__main__':
    t15, cf15 = load_power()
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600
    hidx = (t15 - T0) // 3600; ph = ((t15 - T0) % 3600) // 900
    S = cf15.shape[1]
    cf = np.full((n, S), np.nan); cf[hidx[ph == 0]] = cf15[ph == 0]
    tr, te = split_masks(hours)
    slat, slon, _ = stations(); sr, sc = frac_index(slat, slon)
    era, eidx, w100 = load_era5()
    E = bilinear(speed(np.asarray(w100[:, 0]), np.asarray(w100[:, 1])), np.broadcast_to(sr, (n, S)), np.broadcast_to(sc, (n, S)))[0]
    G = np.full((n, S), np.nan)
    for s in range(S):
        a = tr & np.isfinite(E[:, s]) & np.isfinite(cf[:, s])
        g = IsotonicRegression(out_of_bounds='clip').fit(E[a, s], cf[a, s]); ok = np.isfinite(E[:, s]); G[ok, s] = g.predict(E[ok, s])
    r = cf - G
    m = te[:, None] & np.isfinite(r)
    res = {}
    tot = np.nanmean(np.where(m, (cf - np.nanmean(np.where(m, cf, np.nan), 0)) ** 2, np.nan))
    sse = np.nanmean(np.where(m, r ** 2, np.nan))
    res['perfect_weather_R2_pooled'] = float(1 - sse / tot)
    curt = m & (G >= 0.5) & (cf < 0.5 * G)
    zero = m & (G >= 0.3) & (cf < 0.02)
    res['curtail_like'] = dict(frac_hours=float(curt.sum() / m.sum()), share_of_SSE=float(np.nansum(np.where(curt, r ** 2, 0)) / np.nansum(np.where(m, r ** 2, 0))))
    res['zero_output_while_windy'] = dict(frac_hours=float(zero.sum() / m.sum()), share_of_SSE=float(np.nansum(np.where(zero, r ** 2, 0)) / np.nansum(np.where(m, r ** 2, 0))))
    res['bias_sign'] = dict(mean_r=float(np.nanmean(r[m])), share_SSE_from_negative_r=float(np.nansum(np.where(m & (r < 0), r ** 2, 0)) / np.nansum(np.where(m, r ** 2, 0))))
    ac = {}
    for L in [1, 3, 6, 24, 72]:
        ac[L] = float(np.nanmean([np.corrcoef(*(lambda a, b: (a[np.isfinite(a) & np.isfinite(b)], b[np.isfinite(a) & np.isfinite(b)]))(np.where(te[:-L], r[:-L, s], np.nan), r[L:, s]))[0, 1] for s in range(S)]))
    res['autocorr_r'] = ac
    nd = n // 24
    rd = np.nanmean(np.where(m, r, np.nan)[:nd * 24].reshape(nd, 24, S), 1)
    res['share_var_r_in_daily_means'] = float(np.nanmean(np.nanvar(rd, 0)) / np.nanmean(np.nanvar(np.where(m, r, np.nan), 0)))
    d = np.hypot((slat[:, None] - slat[None]) * 111, (slon[:, None] - slon[None]) * 111 * np.cos(np.deg2rad(44.5))); np.fill_diagonal(d, 1e9)
    nn = d.argmin(1)
    def cc(a, b):
        k = np.isfinite(a) & np.isfinite(b); return np.corrcoef(a[k], b[k])[0, 1]
    rr = np.where(m, r, np.nan)
    res['corr_r_nearest_farm'] = float(np.nanmean([cc(rr[:, s], rr[:, nn[s]]) for s in range(S)]))
    res['nearest_farm_km_median'] = float(np.median(d.min(1)))
    res['corr_r_all_pairs_mean'] = float(np.nanmean([cc(rr[:, i], rr[:, j]) for i in range(S) for j in range(i + 1, S)]))
    reg = np.nanmean(rr, 1)
    res['corr_r_with_regional_mean_r'] = float(np.nanmean([cc(rr[:, s], reg) for s in range(S)]))
    # (5) origin-known residual state: corr of r(t0) with r(t0+h) for 24 h protocol (t0 = 15 UTC)
    hod = (hours // 3600) % 24; org = np.flatnonzero((hod == 15) & te)
    org = org[org + 24 < n]
    res['corr_r_t0_with_r_t0+h'] = {h: float(np.nanmean([cc(r[org, s], r[org + h, s]) for s in range(S)])) for h in [1, 3, 6, 12, 24]}
    save_json('V2_residual_budget.json', res)
    import json; print(json.dumps(res, indent=1))
