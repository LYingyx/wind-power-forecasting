"""Memory of power-curve deviations (Iversen et al. 2017, Fig. 1) on the Jilin 56-station data, 2022-2023.
Hourly power (mean of the 15-min values within +-30 min, capacity-normalised) vs ERA5 100 m wind speed at the station;
power curve = isotonic regression per station (2022-2023). Residual r = P - g(v).
24 h windows: (a) rolling, 1 h step, >= 18 valid hours; (b) operational days (00-24 BJT) that pass the cleaning masks
(no NaN / outage / curtailment; the same masks as the forecasting data). Per window: crossing (both signs), all above,
all below, >= 90 % on one side. Memory diagnostics: residual autocorrelation, mean sign-run length, share of residual
variance explained by the window mean; i.i.d. reference: residuals shuffled within station."""
import sys, json, numpy as np, h5py
sys.path.insert(0, '.')
from common import *
from power_tests import station_weather
from sklearn.isotonic import IsotonicRegression
with h5py.File(POWER_H5, 'r') as f:
    t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
m = (t >= T0) & (t < T1); t = t[m]; cf = mw[m] / cap[None]; cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
S = cf.shape[1]; n = (T1 - T0) // 3600
Q = np.full((n * 4 + 4, S), np.nan, np.float32); Q[(t - T0) // 900] = cf
P = np.full((n, S), np.nan, np.float32)
for h in range(n):   # hourly mean of the 15-min values in [h-30 min, h+15 min]
    blk = Q[max(0, 4 * h - 2):4 * h + 2]; P[h] = np.nanmean(blk, 0) if np.isfinite(blk).any() else np.nan
W = station_weather(); V = np.sqrt(W['E_u100'] ** 2 + W['E_v100'] ** 2)
Z = np.load(OUT / 'proto/dataset2.npz'); MK = np.load(OUT / 'proto/sample_masks2.npz')
org, keepd = Z['origin_unix'], MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist']
rng = np.random.default_rng(0)
def winstats(R, starts, L=24, minv=18):
    out = []
    for s0 in starts:
        w = R[s0:s0 + L]; w = w[np.isfinite(w)]
        if len(w) < minv: continue
        pos, neg = (w > 0).mean(), (w < 0).mean()
        out.append((pos > 0 and neg > 0, pos == 1, neg == 1, max(pos, neg) >= 0.9, w.mean() ** 2, w.var()))
    return np.array(out, float)
def runlen(R):
    s = np.sign(R[np.isfinite(R)]); s = s[s != 0]
    if len(s) < 2: return np.nan
    return len(s) / (1 + np.count_nonzero(np.diff(s)))
def ac(R, L):
    a, b = R[:-L], R[L:]; k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])
res = {}
for s in range(S):
    v, p = V[:, s], P[:, s]; a = np.isfinite(v) & np.isfinite(p)
    if a.sum() < 2000: continue
    g = IsotonicRegression(out_of_bounds='clip').fit(v[a], p[a]); R = np.where(a, p - g.predict(np.nan_to_num(v)), np.nan)
    r2 = 1 - np.nanvar(R) / np.nanvar(np.where(a, p, np.nan))
    roll = winstats(R, range(0, n - 24))
    # operational days: target window of a clean daily sample (origin 23:00 BJT -> next 24 h), 2022-2023 only
    od = [int((o + 3600 - T0) // 3600) for o, k in zip(org, keepd[:, s]) if k and T0 <= o + 3600 and o + 3600 + 86400 <= T1]
    day = winstats(R, od)
    Rs = R.copy(); f_ = np.isfinite(Rs); Rs[f_] = rng.permutation(Rs[f_]); rsh = winstats(Rs, range(0, n - 24))
    res[s] = dict(r2=float(r2), n_roll=len(roll), n_day=len(day),
                  roll=dict(cross=roll[:, 0].mean(), above=roll[:, 1].mean(), below=roll[:, 2].mean(), oneside90=roll[:, 3].mean(),
                            mean_share=float(roll[:, 4].mean() / (roll[:, 4].mean() + roll[:, 5].mean()))),
                  day=dict(cross=day[:, 0].mean(), above=day[:, 1].mean(), below=day[:, 2].mean(), oneside90=day[:, 3].mean(),
                           mean_share=float(day[:, 4].mean() / (day[:, 4].mean() + day[:, 5].mean()))) if len(day) else None,
                  iid=dict(cross=rsh[:, 0].mean(), oneside90=rsh[:, 3].mean(), mean_share=float(rsh[:, 4].mean() / (rsh[:, 4].mean() + rsh[:, 5].mean()))),
                  run_h=runlen(R), run_h_iid=runlen(Rs), ac={L: ac(R, L) for L in (1, 6, 12, 24)})
json.dump(res, open(OUT / 'proto/power_curve_memory_24h.json', 'w'), indent=1, default=float)
F18 = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
for name, ss in (('all', list(res)), ('18 eval farms', [s for s in F18 if s in res])):
    md = lambda f: float(np.median([f(res[s]) for s in ss]))
    print(f'== {name}: n={len(ss)} stations, median R2 {md(lambda r: r["r2"]):.2f}')
    for k in ('roll', 'day'):
        print(f'  {k:4s} cross {md(lambda r: r[k]["cross"]):.3f}  above {md(lambda r: r[k]["above"]):.3f}  below {md(lambda r: r[k]["below"]):.3f}'
              f'  >=90% one side {md(lambda r: r[k]["oneside90"]):.3f}  window-mean share of residual var {md(lambda r: r[k]["mean_share"]):.3f}')
    print(f'  iid  cross {md(lambda r: r["iid"]["cross"]):.3f}  >=90% one side {md(lambda r: r["iid"]["oneside90"]):.3f}  window-mean share {md(lambda r: r["iid"]["mean_share"]):.3f}')
    print(f'  sign run length (h) {md(lambda r: r["run_h"]):.1f}  (iid {md(lambda r: r["run_h_iid"]):.1f});  residual autocorr lag1 {md(lambda r: r["ac"][1]):.2f} lag6 {md(lambda r: r["ac"][6]):.2f} lag12 {md(lambda r: r["ac"][12]):.2f} lag24 {md(lambda r: r["ac"][24]):.2f}')
