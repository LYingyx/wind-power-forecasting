"""V1 (pre-design validation): does a space-time neighbourhood of HOURLY Pangu frames give a better predictive
distribution of farm hub-height wind / power than the point value?  Which neighbourhood shape?
Daily protocol (issue 00 UTC D-1, leads 15..38 for D), 2022 fit, 2023 eval excl. Nov.
Member value = per-farm linear map (Pangu 925 & 10 m speed -> ERA5 100 m speed) applied to each member.
Predictive distribution = EMOS Gaussian N(a + b*mean, sigma), log sigma = c + d*log(sd+0.1) + e*mean, fitted by CRPS.
Power: Gaussian quantiles pushed through farm isotonic curve (fit on ERA5 100 m), CRPS from 2*mean pinball.
Sets: P point | T time +-2 h | SP3 3x3 | SP5 5x5 | ST 3x3 x +-1 h | FA0/FC0 along/cross-flow +-2 cells |
      FA along-flow x time (5x5) | FC cross-flow x time (5x5) | FA0+T union (separable along+time)."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from common import *
from power_tests import load_power, split_masks

QL = (np.arange(30) + 0.5) / 30


def crps_gauss(y, mu, sig):
    z = (y - mu) / sig
    return sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def fit_emos(m, sd, y):
    X = np.column_stack([np.ones_like(m), m]); ls = np.log(sd + 0.1)
    def f(p):
        mu = p[0] + p[1] * m; sig = np.exp(p[2] + p[3] * ls + p[4] * m)
        return np.mean(crps_gauss(y, mu, sig))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    p0 = np.array([b[0], b[1], np.log(np.std(y - X @ b)), 0.0, 0.0])
    return minimize(f, p0, method='L-BFGS-B').x


if __name__ == '__main__':
    raw, issue, lead = load_pangu()
    slat, slon, _ = stations(); S = len(slat)
    sr, sc = frac_index(slat, slon)
    F = len(issue)
    print('loading pangu channels', flush=True)
    U10 = np.asarray(raw[:, CI['u10']]); V10 = np.asarray(raw[:, CI['v10']])
    U9 = np.asarray(raw[:, CI['u925']]); V9 = np.asarray(raw[:, CI['v925']])
    s10 = speed(U10, V10); s9 = speed(U9, V9); del U10, V10
    R0 = np.broadcast_to(sr, (F, S)); C0 = np.broadcast_to(sc, (F, S))
    u9p = bilinear(U9, R0, C0)[0]; v9p = bilinear(V9, R0, C0)[0]; del U9, V9
    sp = np.hypot(u9p, v9p) + 1e-6; eu, ev = u9p / sp, v9p / sp           # unit flow vector at farm (925 hPa)
    dxk = dx_km(slat)[None, :]
    def samp_off(dr, dc):   # dr, dc in rows/cols (float arrays [F,S] or scalars)
        R = R0 + dr; C = C0 + dc
        return bilinear(s9, R, C)[0], bilinear(s10, R, C)[0]
    print('sampling members', flush=True)
    mem = {}
    for di in range(-2, 3):
        for dj in range(-2, 3):
            mem[('box', di, dj)] = samp_off(float(di), float(dj))
    step = 25.0  # km per along/cross step
    for k in range(-2, 3):
        # along flow: displacement k*step km along (eu, ev); rows increase southward
        mem[('al', k)] = samp_off(-ev * k * step / DY_KM, eu * k * step / dxk)
        mem[('cr', k)] = samp_off(-eu * k * step / DY_KM, -ev * k * step / dxk)
    # hourly target mapping
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600
    iss = ((hours - 15 * 3600) // 86400) * 86400; ld = (hours - iss) // 3600
    table = np.full((int((issue.max() - T0) // 86400) + 2, 46), -1, np.int64)
    okf = issue >= T0 - 86400
    table[(issue[okf] - (T0 - 86400)) // 86400, lead[okf]] = np.flatnonzero(okf)
    def frame_of(dt):
        d = (iss - (T0 - 86400)) // 86400; l = ld + dt
        g = (d >= 0) & (d < len(table)) & (l >= 0) & (l <= 45)
        f = np.full(n, -1, np.int64); f[g] = table[d[g], l[g]]; return f
    fr = {dt: frame_of(dt) for dt in range(-2, 3)}
    era, eidx, w100 = load_era5()
    E100 = bilinear(speed(np.asarray(w100[:, 0]), np.asarray(w100[:, 1])), np.broadcast_to(sr, (n, S)), np.broadcast_to(sc, (n, S)))[0]
    t15, cf15 = load_power()
    hidx = (t15 - T0) // 3600; ph = ((t15 - T0) % 3600) // 900
    cf_h = np.full((n, S), np.nan, np.float32); cf_h[hidx[ph == 0]] = cf15[ph == 0]
    tr, te = split_masks(hours)
    def get(key, dt):
        f = fr[dt]; a9, a10 = mem[key]
        x9 = np.where(f[:, None] >= 0, a9[np.maximum(f, 0)], np.nan); x10 = np.where(f[:, None] >= 0, a10[np.maximum(f, 0)], np.nan)
        return x9, x10
    sets = {'P': [(('box', 0, 0), 0)],
            'T': [(('box', 0, 0), t) for t in range(-2, 3)],
            'SP3': [(('box', i, j), 0) for i in range(-1, 2) for j in range(-1, 2)],
            'SP5': [(('box', i, j), 0) for i in range(-2, 3) for j in range(-2, 3)],
            'ST': [(('box', i, j), t) for i in range(-1, 2) for j in range(-1, 2) for t in range(-1, 2)],
            'FA0': [(('al', k), 0) for k in range(-2, 3)], 'FC0': [(('cr', k), 0) for k in range(-2, 3)],
            'FA': [(('al', k), t) for k in range(-2, 3) for t in range(-2, 3)],
            'FC': [(('cr', k), t) for k in range(-2, 3) for t in range(-2, 3)]}
    sets['FA0+T'] = sets['FA0'] + [m for m in sets['T'] if m[1] != 0]
    need = sorted({m for v in sets.values() for m in v}, key=str)
    print('members', len(need), flush=True)
    raw9 = {m: get(*m) for m in need}
    res = {k: {'crps_wind': [], 'rmse_mean_wind': [], 'crps_power': [], 'rmse_mean_power': [], 'spread_skill_corr': []} for k in sets}
    rng = np.random.default_rng(0)
    for s in range(S):
        y = E100[:, s]; yp = cf_h[:, s]
        x9p, x10p = raw9[(('box', 0, 0), 0)]
        a = tr & np.isfinite(x9p[:, s]) & np.isfinite(y)
        A = np.column_stack([np.ones(a.sum()), x9p[a, s], x10p[a, s]]); coef = np.linalg.lstsq(A, y[a], rcond=None)[0]
        lin = lambda m: coef[0] + coef[1] * raw9[m][0][:, s] + coef[2] * raw9[m][1][:, s]
        ag = tr & np.isfinite(y) & np.isfinite(yp)
        g = IsotonicRegression(out_of_bounds='clip').fit(y[ag], yp[ag])
        for name, ms in sets.items():
            M = np.stack([lin(m) for m in ms], 1)
            mean = M.mean(1); sd = M.std(1) if M.shape[1] > 1 else np.zeros(n)
            ok = np.isfinite(mean)
            atr = np.flatnonzero(tr & ok & np.isfinite(y)); atr = rng.choice(atr, min(4000, len(atr)), replace=False)
            p = fit_emos(mean[atr], sd[atr], y[atr])
            b = te & ok & np.isfinite(y)
            mu = p[0] + p[1] * mean[b]; sig = np.exp(p[2] + p[3] * np.log(sd[b] + 0.1) + p[4] * mean[b])
            res[name]['crps_wind'].append(float(np.mean(crps_gauss(y[b], mu, sig))))
            res[name]['rmse_mean_wind'].append(float(np.sqrt(np.mean((mu - y[b]) ** 2))))
            res[name]['spread_skill_corr'].append(float(np.corrcoef(sig, np.abs(y[b] - mu))[0, 1]))
            bp = b & np.isfinite(yp)
            mu2 = p[0] + p[1] * mean[bp]; sig2 = np.exp(p[2] + p[3] * np.log(sd[bp] + 0.1) + p[4] * mean[bp])
            qv = g.predict(np.clip(mu2[:, None] + sig2[:, None] * norm.ppf(QL)[None], 0, None).ravel()).reshape(-1, len(QL))
            qv = np.sort(qv, 1); d = yp[bp][:, None] - qv
            res[name]['crps_power'].append(float(2 * np.mean(np.maximum(QL * d, (QL - 1) * d))))
            res[name]['rmse_mean_power'].append(float(np.sqrt(np.mean((qv.mean(1) - yp[bp]) ** 2))))
        if s % 10 == 0: print(s, flush=True)
    out = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in res.items()}
    base = np.array(res['P']['crps_power'])
    for k in res:
        d = np.array(res[k]['crps_power'])
        out[k]['power_crps_gain_vs_P_pct'] = float(100 * (1 - d.mean() / base.mean()))
        out[k]['farms_improved_power'] = int((d < base).sum())
    save_json('V1_neighbourhood.json', {'summary': out, 'per_farm': res})
    for k, v in out.items():
        print(f"{k:7s} wind CRPS {v['crps_wind']:.4f} RMSE {v['rmse_mean_wind']:.4f} | power CRPS {v['crps_power']:.4f} "
              f"RMSE {v['rmse_mean_power']:.4f} gain {v['power_crps_gain_vs_P_pct']:+.2f}% farms+ {v['farms_improved_power']} | ss {v['spread_skill_corr']:.3f}")
