"""Per-farm data-quality statistics on 2022 ONLY (training year; no test information) and selection of 20 farms.
Criteria: missing fraction of 15-min power, curtailment-like fraction (g(ERA5)>=0.5 and cf<0.5 g),
zero-while-windy fraction (g>=0.3, cf<0.02), perfect-weather R^2 (isotonic ERA5 100 m -> cf, fit Jan-Jun, eval Jul-Dec),
fraction of hours with frozen (repeated) power values.  Composite rank = mean of per-criterion ranks."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from common import *
from power_tests import load_power

if __name__ == '__main__':
    t15, cf15 = load_power()
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600
    S = cf15.shape[1]
    Q = np.full((n * 4, S), np.nan); Q[(t15 - T0) // 900] = cf15
    y22 = hours < 1672531200; h1 = hours < 1656633600
    q22 = Q[:8760 * 4]
    cf = Q[0::4]
    slat, slon, cap = stations(); sr, sc = frac_index(slat, slon)
    era, eidx, w100 = load_era5()
    E = bilinear(speed(np.asarray(w100[:, 0]), np.asarray(w100[:, 1])), np.broadcast_to(sr, (n, S)), np.broadcast_to(sc, (n, S)))[0]
    rows = []
    for s in range(S):
        miss = float(np.isnan(q22[:, s]).mean())
        d = np.diff(q22[:, s]); frozen = float(np.nanmean(np.abs(d) < 1e-6))
        a = y22 & h1 & np.isfinite(E[:, s]) & np.isfinite(cf[:, s]); b = y22 & ~h1 & np.isfinite(E[:, s]) & np.isfinite(cf[:, s])
        g = IsotonicRegression(out_of_bounds='clip').fit(E[a, s], cf[a, s])
        p = g.predict(E[b, s]); r2 = float(1 - np.mean((p - cf[b, s]) ** 2) / np.var(cf[b, s]))
        G = np.full(n, np.nan); ok = np.isfinite(E[:, s]); G[ok] = g.predict(E[ok, s])
        m = y22 & np.isfinite(G) & np.isfinite(cf[:, s])
        curt = float(np.mean((G[m] >= 0.5) & (cf[m, s] < 0.5 * G[m]))); zero = float(np.mean((G[m] >= 0.3) & (cf[m, s] < 0.02)))
        rows.append(dict(farm=s, capacity_mw=float(cap[s]), missing=miss, frozen=frozen, curtail_like=curt, zero_windy=zero,
                         perfect_weather_r2=r2, mean_cf=float(np.nanmean(cf[y22, s]))))
    def rk(key, asc=True):
        v = np.array([r[key] for r in rows]); o = np.argsort(v if asc else -v); r_ = np.empty(S); r_[o] = np.arange(S); return r_
    score = (rk('missing') + rk('frozen') + rk('curtail_like') + rk('zero_windy') + rk('perfect_weather_r2', asc=False)) / 5
    for r, sc_ in zip(rows, score): r['rank_score'] = float(sc_)
    sel = [int(i) for i in np.argsort(score)[:20]]
    save_json('proto/farm_stats_2022.json', dict(selected_20=sorted(sel), farms=rows))
    print('selected', sorted(sel))
    print('farm  cap   miss  frozen curt  zero  R2    score')
    for i in np.argsort(score):
        r = rows[i]
        print(f"{r['farm']:3d} {r['capacity_mw']:6.1f} {r['missing']:.3f} {r['frozen']:.3f} {r['curtail_like']:.3f} {r['zero_windy']:.3f} "
              f"{r['perfect_weather_r2']:.3f} {r['rank_score']:5.1f}{' *' if i in sel else ''}")
