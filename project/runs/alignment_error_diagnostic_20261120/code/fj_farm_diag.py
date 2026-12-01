"""Data-quality / stationarity check of the 37 Fujian farms that uses ONLY observed power and ERA5 100 m wind (no model output):
does the wind -> power relation of a farm in 2024 differ from the training period (2022-08-15 .. 2023-12-31)?
Per farm and period (train, 2024 odd months, 2024 even months = test months):
  avail      share of valid 15-min power values
  p99        99th percentile of power / rated capacity (capacity change, derating)
  upper      mean of the binned median power curve at 8-14 m/s (plateau level)
  curt       curtailment-like share: g(ERA5) >= 0.5 and power < 0.5 g, g = isotonic curve fitted on the TRAINING period
  zerowind   zero-while-windy share: g >= 0.3 and power < 0.02
  flat       share of hours inside constant non-zero runs >= 4 h (stuck data)
  curve_rmse RMSE of hourly power around the training-period curve g (scatter of the wind -> power relation)
Output: <out>/fj_farm_diag.json and a per-farm table on stdout; monthly curve_rmse / curt for every farm."""
import json, sys, numpy as np, h5py
from sklearn.isotonic import IsotonicRegression
OUT = sys.argv[1]
H = h5py.File('/shared_data_ssd3/liying/fujian_proto/fujian_37farm.h5', 'r')
ts = H['power/timestamp_unix'][:]; mw = H['power/station_mw'][:]; cap = H['stations/capacity_mw'][:]; lat = H['stations/latitude'][:]; lon = H['stations/longitude'][:]
sid = H['stations/id'][:]
W = np.concatenate([np.load('/shared_data_ssd3/liying/fujian_proto/output/era5_100m.npy', mmap_mode='r'),
                    np.load('/shared_data_ssd3/liying/fujian_proto/output/era5_100m_2024.npy', mmap_mode='r')])   # [h, 2, 24, 25] from 2022-01-01 00 UTC
LAT = 28.25 - 0.25 * np.arange(24); LON = 115.0 + 0.25 * np.arange(25); T0 = 1640995200


def bilinear(la, lo):
    i = (LAT[0] - la) / 0.25; j = (lo - LON[0]) / 0.25; i0, j0 = int(np.floor(i)), int(np.floor(j)); a, b = i - i0, j - j0
    c = lambda k: (1 - a) * (1 - b) * W[:, k, i0, j0] + (1 - a) * b * W[:, k, i0, j0 + 1] + a * (1 - b) * W[:, k, i0 + 1, j0] + a * b * W[:, k, i0 + 1, j0 + 1]
    return np.hypot(c(0), c(1))


NH = W.shape[0]; hu = T0 + 3600 * np.arange(NH)
bj = (hu + 8 * 3600).astype('datetime64[s]'); yr = bj.astype('datetime64[Y]').astype(int) + 1970; mo = bj.astype('datetime64[M]').astype(int) % 12 + 1
mon_index = (yr - 2022) * 12 + mo - 1
PER = {'train': (hu >= 1660492800 - 8 * 3600) & (yr <= 2023), 'odd24': (yr == 2024) & (mo % 2 == 1), 'even24': (yr == 2024) & (mo % 2 == 0)}
BINS = np.arange(0, 21, 1.0); res = {}
for k in range(len(sid)):
    cf = mw[:, k] / cap[k]
    # hourly power at ERA5 hours: mean of the 15-min values at -15, 0, +15 min
    i0 = (hu - ts[0]) // 900; st = np.stack([np.where((i0 + d >= 0) & (i0 + d < len(cf)), cf[np.clip(i0 + d, 0, len(cf) - 1)], np.nan) for d in (-1, 0, 1)])
    ph = np.where(np.isfinite(st).sum(0) >= 2, np.nanmean(np.where(np.isfinite(st), st, np.nan), 0), np.nan)
    ws = bilinear(lat[k], lon[k]); ok = np.isfinite(ph) & np.isfinite(ws)
    tr = PER['train'] & ok; iso = IsotonicRegression(out_of_bounds='clip').fit(ws[tr], ph[tr]); g = np.full(NH, np.nan); g[np.isfinite(ws)] = iso.predict(ws[np.isfinite(ws)])
    same = np.r_[False, (ph[1:] == ph[:-1]) & np.isfinite(ph[1:]) & (ph[1:] > 0.005)]; run = np.zeros(NH, int)
    for t in range(1, NH): run[t] = run[t - 1] + 1 if same[t] else 0
    flat = run >= 4
    r = dict(id=int(sid[k]), cap=float(cap[k]))
    for pn, pm in PER.items():
        m = pm & ok; q = cf[np.clip((hu[pm] - ts[0]) // 900, 0, len(cf) - 1)]
        cur = [np.nanmedian(ph[m & (ws >= BINS[b]) & (ws < BINS[b + 1])]) if (m & (ws >= BINS[b]) & (ws < BINS[b + 1])).sum() >= 15 else np.nan for b in range(len(BINS) - 1)]
        r[pn] = dict(avail=float(np.isfinite(q).mean()), p99=float(np.nanpercentile(q, 99)) if np.isfinite(q).any() else np.nan,
                     upper=float(np.nanmean(cur[8:14])), curt=float(np.mean((g[m] >= 0.5) & (ph[m] < 0.5 * g[m]))),
                     zerowind=float(np.mean((g[m] >= 0.3) & (ph[m] < 0.02))), flat=float(flat[m].mean()),
                     curve_rmse=float(np.sqrt(np.mean((ph[m] - g[m]) ** 2))), mean_cf=float(ph[m].mean()), n=int(m.sum()))
    r['monthly'] = {int(mi): dict(curve_rmse=float(np.sqrt(np.mean((ph[(mon_index == mi) & ok] - g[(mon_index == mi) & ok]) ** 2))),
                                  curt=float(np.mean((g[(mon_index == mi) & ok] >= 0.5) & (ph[(mon_index == mi) & ok] < 0.5 * g[(mon_index == mi) & ok]))),
                                  p99=float(np.nanpercentile(ph[(mon_index == mi) & ok], 99)), n=int(((mon_index == mi) & ok).sum()))
                    for mi in np.unique(mon_index) if ((mon_index == mi) & ok).sum() >= 100}
    res[k] = r
json.dump(res, open(f'{OUT}/fj_farm_diag.json', 'w'), indent=1)
print('farm  id     cap  | avail tr/ev | p99 tr/ev | upper tr/ev | curt tr/ev | zerow tr/ev | flat tr/ev | crmse tr/odd/ev  ratio')
for k, r in res.items():
    a, b, c = r['train'], r['odd24'], r['even24']
    print(f"{k:3d} {r['id']:6d} {r['cap']:6.1f} | {a['avail']:.2f}/{c['avail']:.2f} | {a['p99']:.2f}/{c['p99']:.2f} | {a['upper']:.2f}/{c['upper']:.2f} | "
          f"{a['curt']:.3f}/{c['curt']:.3f} | {a['zerowind']:.3f}/{c['zerowind']:.3f} | {a['flat']:.3f}/{c['flat']:.3f} | "
          f"{a['curve_rmse']:.3f}/{b['curve_rmse']:.3f}/{c['curve_rmse']:.3f}  {c['curve_rmse'] / a['curve_rmse']:.2f}")
