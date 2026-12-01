"""Persistence of power-curve deviations for several window lengths (extends pc_memory.py, which used 24 h windows).
REGION=JL|FJ (common.py). Hourly power (mean of the 15-min values in [h-30, h+15] min, capacity-normalised) vs ERA5 100 m wind
speed at the station (bilinear, 4 grid points); power curve = isotonic regression per station on 2022-2023; residual r = P - g(v).
Rolling windows of L = 3, 6, 9, 12, 18, 24, 48 h (1 h step, >= 75 % valid hours). Per window: all points above the curve, all
below, >= 90 % on one side, crossing. Also the mean sign-run length.
References per station:
  iid  : residuals shuffled in time (no memory);
  AR(1): Gaussian AR(1) with the station's lag-1 h autocorrelation, mapped onto the station's own residual values by rank
         (same marginal distribution, short single-time-scale memory = OU sampled hourly).
Output: <OUT>/proto/power_curve_memory_windows.json"""
import sys, json, numpy as np, h5py
sys.path.insert(0, '.')
from common import *
from sklearn.isotonic import IsotonicRegression
LS = (3, 6, 9, 12, 18, 24, 48)
with h5py.File(POWER_H5, 'r') as f:
    t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
m = (t >= T0) & (t < T1); t = t[m]; cf = mw[m] / cap[None]; cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
S = cf.shape[1]; n = (T1 - T0) // 3600
Q = np.full((n * 4 + 4, S), np.nan, np.float32); Q[(t - T0) // 900] = cf
P = np.full((n, S), np.nan, np.float32)
for h in range(n):
    blk = Q[max(0, 4 * h - 2):4 * h + 2]; P[h] = np.nanmean(blk, 0) if np.isfinite(blk).any() else np.nan
era, eidx, w100 = load_era5(); slat, slon, _ = stations(); sr, sc = frac_index(slat, slon)
def samp(F):
    R = np.broadcast_to(sr, (F.shape[0], len(sr))); C = np.broadcast_to(sc, R.shape); return bilinear(F, R, C)[0]
V = np.sqrt(samp(np.asarray(w100[:n, 0])) ** 2 + samp(np.asarray(w100[:n, 1])) ** 2)
rng = np.random.default_rng(0)


def winstats(R, L):
    ok = np.isfinite(R).astype(float); pos = (R > 0).astype(float); neg = (R < 0).astype(float)
    c = lambda x: np.convolve(x, np.ones(L), 'valid')
    nv, npos, nneg = c(ok), c(pos), c(neg); k = nv >= 0.75 * L
    nv, npos, nneg = nv[k], npos[k], nneg[k]
    return dict(above=float(np.mean(npos == nv)), below=float(np.mean(nneg == nv)), oneside90=float(np.mean(np.maximum(npos, nneg) >= 0.9 * nv)),
                cross=float(np.mean((npos > 0) & (nneg > 0))), n=int(k.sum()))


def runlen(R):
    s = np.sign(R[np.isfinite(R)]); s = s[s != 0]; return len(s) / (1 + np.count_nonzero(np.diff(s))) if len(s) > 1 else np.nan


def ac1(R):
    a, b = R[:-1], R[1:]; k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


def ar1_surrogate(R, phi):
    z = np.empty(len(R)); z[0] = rng.standard_normal()
    e = rng.standard_normal(len(R)) * np.sqrt(1 - phi ** 2)
    for i in range(1, len(R)): z[i] = phi * z[i - 1] + e[i]
    out = np.full(len(R), np.nan); k = np.isfinite(R); vals = np.sort(R[k]); zk = z[k]
    out[np.flatnonzero(k)[np.argsort(zk)]] = vals; return out


res = {}
for s in range(S):
    v, p = V[:, s], P[:, s]; a = np.isfinite(v) & np.isfinite(p)
    if a.sum() < 2000: continue
    g = IsotonicRegression(out_of_bounds='clip').fit(v[a], p[a]); R = np.where(a, p - g.predict(np.nan_to_num(v)), np.nan)
    Ri = R.copy(); f_ = np.isfinite(Ri); Ri[f_] = rng.permutation(Ri[f_]); phi = ac1(R); Ra = ar1_surrogate(R, phi)
    res[s] = dict(r2=float(1 - np.nanvar(R) / np.nanvar(np.where(a, p, np.nan))), phi=phi, valid_h=int(a.sum()),
                  run=runlen(R), run_iid=runlen(Ri), run_ar1=runlen(Ra),
                  obs={L: winstats(R, L) for L in LS}, iid={L: winstats(Ri, L) for L in LS}, ar1={L: winstats(Ra, L) for L in LS})
json.dump(res, open(OUT / 'proto/power_curve_memory_windows.json', 'w'), indent=1, default=float)
md = lambda f: float(np.median([f(r) for r in res.values()]))
print(f'{REGION}: {len(res)} stations, median R2 {md(lambda r: r["r2"]):.2f}, lag-1 h corr {md(lambda r: r["phi"]):.2f}, '
      f'sign run {md(lambda r: r["run"]):.1f} h (AR1 {md(lambda r: r["run_ar1"]):.1f}, iid {md(lambda r: r["run_iid"]):.1f})')
print('  L    all-above  all-below  >=90%-one-side   [AR(1): above below 90%]   [iid 90%]')
for L in LS:
    o = lambda k: md(lambda r: r['obs'][L][k]); q = lambda k: md(lambda r: r['ar1'][L][k])
    print(f'  {L:2d}h  {o("above"):.3f}      {o("below"):.3f}      {o("oneside90"):.3f}           [{q("above"):.3f} {q("below"):.3f} {q("oneside90"):.3f}]'
          f'      [{md(lambda r: r["iid"][L]["oneside90"]):.3f}]')
