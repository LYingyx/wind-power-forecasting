"""Deterministic diagnosis tools for the transfer agent (every number in a diagnosis card comes from one of these functions).
A tool reads one farm and a set of days (daily 23:00 BJT samples of dataset2: target day = 96 quarter hours) and returns a JSON-able
dict {'tool', 'n_days', values..., 'per_day' (optional)}. No target-farm information beyond the given days is used (the reference
power curve is the pooled source curve, ERA5 is used as historical reference wind, as in data_quality2.py).
Tools
  qc_days         data problems per day: missing, frozen values, outage (cf <= 0.01 at reference power >= 0.25), flat curtailment
                  (cf < 0.6 g, g >= 0.4, 2 h std < 0.03), output ceiling; -> per-day bad mask for fitting
  nwp_repr        forecast wind (u100_dec, Pangu -> 100 m) vs ERA5 100 m at the farm: bias, RMSE, correlation, std ratio
                  (smoothing), lag of the best cross-correlation (h)
  power_curve     observed cf vs the pooled source curve g(ERA5 100 m): level ratio in 6-12 m/s, high-wind plateau, cut-in speed,
                  same vs the forecast wind
  variability     15-min increment std, daily-mean share of the variance of cf - g(ERA5), 6 h / 12 h autocorrelation of that
                  anomaly (slow-error proxies), share of variance below 1 h
  model_residual  (needs ensembles of a frozen model on the same days) CRPS, mean bias, 80 % coverage, spread/skill, 6 h ACF of the
                  error of the ensemble mean vs that of member deviations, daily-mean error std
usage (test): python diag_tools.py OUTROOT FARM DAY0 NDAYS   e.g. OUTROOT=/shared_data_ssd3/liying/cf_proto/jlho/output"""
import sys, json
from pathlib import Path
import numpy as np, h5py

T0 = 1640995200
POOL = '/shared_data_ssd3/liying/cf_proto/gpow_pool_jl53.npz'
LAT0, LON0, DL = 47.25, 120.75, 0.25


class FarmData:
    """daily samples of one farm: y [D, 96] cf, cond [D, 96, 15], origin, ERA5 100 m speed on the 96 target quarter hours"""
    def __init__(self, outroot, farm, h5=None):
        outroot = Path(outroot); Z = np.load(outroot / 'proto/dataset2.npz')
        self.fn = list(Z['feat_names']); self.y = Z['y'][:, farm].astype(np.float64); self.cond = Z['cond'][:, farm].astype(np.float64)
        self.org = Z['origin_unix']; self.split = Z['split']; self.D = len(self.org)
        self.day = (self.org + 8 * 3600 + 3600) // 86400            # target day D (BJT, days since epoch)
        h5 = h5 or _h5_of(outroot)
        with h5py.File(h5, 'r') as f: lat, lon = float(f['stations/latitude'][farm]), float(f['stations/longitude'][farm])
        w = np.concatenate([np.load(outroot / 'era5_100m.npy', mmap_mode='r'), np.load(outroot / 'era5_100m_2024.npy', mmap_mode='r')])
        r, c = (LAT0 - lat) / DL, (lon - LON0) / DL; i, j = int(r), int(c); a, b = r - i, c - j
        sp = lambda k: np.hypot(w[:, 0, i + k // 2, j + k % 2], w[:, 1, i + k // 2, j + k % 2])
        e = (1 - a) * (1 - b) * sp(0) + (1 - a) * b * sp(1) + a * (1 - b) * sp(2) + a * b * sp(3)   # hourly from T0
        tq = (self.org[:, None] - T0) // 900 + np.arange(1, 97)[None]            # quarter-hour index of each target step
        h0 = tq // 4; fr = (tq % 4) / 4; h1 = np.minimum(h0 + 1, len(e) - 1); h0 = np.minimum(h0, len(e) - 1)
        self.era = (1 - fr) * e[h0] + fr * e[h1]
        z = np.load(POOL); self.g = lambda u: np.interp(u, z['u'], z['g'])

    def rows(self, days):
        return np.flatnonzero(np.isin(self.day, np.asarray(days)))


def _h5_of(outroot):
    s = str(outroot)
    if 'jlho' in s: return '/shared_data_ssd3/liying/cf_proto/jilin_ho15.h5'
    if 'fujian' in s: return '/shared_data_ssd3/liying/fujian_proto/fujian_37farm.h5'
    return '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/data/jilin_56farm_pad8.h5'


def _runs(cond, minrun, extra=None):
    out = np.zeros_like(cond); d = np.diff(np.r_[0, cond.astype(np.int8), 0]); st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(st, en):
        if b - a >= minrun and (extra is None or extra(a, b)): out[a:b] = True
    return out


def qc_days(F, days):
    rr = F.rows(days); per = {}; bad = []
    for r in rr:
        x, g = F.y[r], F.g(F.era[r])
        miss = np.isnan(x); xn = np.nan_to_num(x, nan=1)
        out = _runs(xn <= 0.01, 8, lambda a, b: np.nanmean(g[a:b]) >= 0.25)
        cur = _runs((xn < 0.6 * g) & (g >= 0.4), 8, lambda a, b: np.nanstd(x[a:b]) < 0.03)
        same = np.r_[False, np.abs(np.diff(x)) < 1e-9] & (np.nan_to_num(x) > 0.01); frz = _runs(same, 7)
        d = dict(missing=float(miss.mean()), outage=float(out.mean()), curtail=float(cur.mean()), frozen=float(frz.mean()),
                 cf_max=float(np.nanmax(x)) if (~miss).any() else None, era_max=float(np.nanmax(F.era[r])))
        d['bad'] = bool(d['missing'] > 0.1 or d['outage'] > 0 or d['curtail'] > 0 or d['frozen'] > 0)
        per[int(F.day[r])] = d; bad.append(d['bad'])
    cm = [v['cf_max'] for v in per.values() if v['cf_max'] is not None and v['era_max'] > 12]
    return dict(tool='qc_days', n_days=len(rr), bad_share=float(np.mean(bad)) if bad else None,
                outage_share=float(np.mean([v['outage'] for v in per.values()])) if per else None,
                curtail_share=float(np.mean([v['curtail'] for v in per.values()])) if per else None,
                frozen_share=float(np.mean([v['frozen'] for v in per.values()])) if per else None,
                ceiling_at_high_wind=float(np.median(cm)) if cm else None, per_day=per)


def _good(F, days, mask_bad):
    rr = F.rows(days)
    if mask_bad is not None: rr = np.array([r for r in rr if not mask_bad.get(int(F.day[r]), False)], int)
    return rr


def nwp_repr(F, days, mask_bad=None):
    rr = _good(F, days, mask_bad); u = F.cond[rr][..., F.fn.index('u100_dec')]; e = F.era[rr]; m = np.isfinite(u) & np.isfinite(e)
    if m.sum() < 50: return dict(tool='nwp_repr', n_days=len(rr), insufficient=True)
    d = u[m] - e[m]; lags = {}
    for L in range(-12, 13, 4):   # quarter hours (+-3 h)
        a, b = (u[:, L:], e[:, :e.shape[1] - L]) if L >= 0 else (u[:, :L], e[:, -L:])
        k = np.isfinite(a) & np.isfinite(b); lags[L / 4] = float(np.corrcoef(a[k], b[k])[0, 1]) if k.sum() > 50 else np.nan
    return dict(tool='nwp_repr', n_days=len(rr), bias=float(d.mean()), rmse=float(np.sqrt((d ** 2).mean())),
                corr=float(np.corrcoef(u[m], e[m])[0, 1]), std_ratio=float(u[m].std() / (e[m].std() + 1e-9)),
                best_lag_h=float(max(lags, key=lambda k: -np.inf if np.isnan(lags[k]) else lags[k])), era_mean=float(e[m].mean()))


def power_curve(F, days, mask_bad=None):
    rr = _good(F, days, mask_bad); x = F.y[rr]; e = F.era[rr]; u = F.cond[rr][..., F.fn.index('u100_dec')]; m = np.isfinite(x) & np.isfinite(e)
    if m.sum() < 50: return dict(tool='power_curve', n_days=len(rr), insufficient=True)
    xm, em, um = x[m], e[m], u[m]; g = F.g(em)
    mid = (em >= 6) & (em <= 12); hi = em > 12
    bins = np.arange(0, 16, 1.0); med = [float(np.median(xm[(em >= a) & (em < a + 1)])) if ((em >= a) & (em < a + 1)).sum() > 20 else None for a in bins]
    cut = next((float(a) for a, v in zip(bins, med) if v is not None and v > 0.05), None)
    mu = np.isfinite(um)
    return dict(tool='power_curve', n_days=len(rr), level_ratio_6_12=float(np.median(xm[mid]) / (np.median(g[mid]) + 1e-6)) if mid.sum() > 20 else None,
                plateau_gt12=float(np.median(xm[hi])) if hi.sum() > 20 else None, cut_in=cut, cf_mean=float(xm.mean()),
                resid_era=float((xm - g).mean()), resid_fc=float((xm[mu] - F.g(um[mu])).mean()) if mu.sum() > 50 else None,
                binned_median=med)


def variability(F, days, mask_bad=None):
    rr = _good(F, days, mask_bad); x = F.y[rr]; a = x - F.g(F.era[rr])
    if np.isfinite(x).sum() < 200: return dict(tool='variability', n_days=len(rr), insufficient=True)
    inc = np.diff(x, axis=1); dm = np.nanmean(a, 1, keepdims=True)
    def acf(L):
        p, q = a[:, L:], a[:, :-L]; k = np.isfinite(p) & np.isfinite(q); return float(np.corrcoef(p[k], q[k])[0, 1]) if k.sum() > 50 else None
    hr = np.nanmean(x.reshape(len(x), 24, 4), -1); sub = x - np.repeat(hr, 4, 1)
    return dict(tool='variability', n_days=len(rr), inc15_std=float(np.nanstd(inc)), anom_std=float(np.nanstd(a)),
                daily_mean_share=float(np.nanvar(dm) / (np.nanvar(a) + 1e-9)), acf6h=acf(24), acf12h=acf(48),
                sub_hour_share=float(np.nanvar(sub) / (np.nanvar(x) + 1e-9)))


def model_residual(F, days, ens_by_day):
    """ens_by_day: {day: [M, 96] ensemble of a frozen model}; days without an ensemble are skipped"""
    rr = [r for r in F.rows(days) if int(F.day[r]) in ens_by_day]
    if not rr: return dict(tool='model_residual', n_days=0, insufficient=True)
    E = np.stack([ens_by_day[int(F.day[r])] for r in rr]); o = F.y[rr]; m = np.isfinite(o); M = E.shape[1]
    crps = (np.abs(E - o[:, None]).mean(1) - np.abs(E[:, :, None] - E[:, None]).sum((1, 2)) / (2 * M * (M - 1)))[m].mean()
    mu = E.mean(1); err = o - mu; lo, hi = np.quantile(E, 0.1, 1), np.quantile(E, 0.9, 1)
    dev = E - mu[:, None]
    def acf(z, L):
        p, q = z[..., L:], z[..., :-L]; k = np.isfinite(p) & np.isfinite(q); return float(np.corrcoef(p[k], q[k])[0, 1]) if k.sum() > 50 else None
    return dict(tool='model_residual', n_days=len(rr), crps=float(crps), bias=float(np.nanmean(err)),
                cover80=float(((o >= lo) & (o <= hi))[m].mean()), spread_skill=float(np.sqrt(dev.var(1).mean()) / (np.sqrt(np.nanmean(err ** 2)) + 1e-9)),
                err_acf6h=acf(err, 24), member_acf6h=acf(dev.transpose(1, 0, 2).reshape(-1, 96), 24),
                daily_mean_err_std=float(np.nanstd(np.nanmean(err, 1))), member_daily_mean_std=float(dev.mean(-1).std()))


TOOLS = dict(qc_days=qc_days, nwp_repr=nwp_repr, power_curve=power_curve, variability=variability)


def card_vector(results):
    """fixed-order numeric summary of the tool outputs (input of the no-LLM baseline encoder); None -> nan"""
    keys = [('qc_days', 'bad_share'), ('qc_days', 'curtail_share'), ('qc_days', 'ceiling_at_high_wind'),
            ('nwp_repr', 'bias'), ('nwp_repr', 'rmse'), ('nwp_repr', 'corr'), ('nwp_repr', 'std_ratio'), ('nwp_repr', 'best_lag_h'),
            ('power_curve', 'level_ratio_6_12'), ('power_curve', 'plateau_gt12'), ('power_curve', 'cut_in'), ('power_curve', 'resid_era'),
            ('power_curve', 'resid_fc'), ('variability', 'inc15_std'), ('variability', 'daily_mean_share'), ('variability', 'acf6h'),
            ('variability', 'sub_hour_share'), ('model_residual', 'bias'), ('model_residual', 'cover80'), ('model_residual', 'spread_skill'),
            ('model_residual', 'err_acf6h'), ('model_residual', 'daily_mean_err_std')]
    v = [results.get(t, {}).get(k) for t, k in keys]
    return np.array([np.nan if x is None else float(x) for x in v]), [f'{t}.{k}' for t, k in keys]


if __name__ == '__main__':
    root, farm, d0, n = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    F = FarmData(root, farm); import datetime as dt
    day0 = (dt.date.fromisoformat(d0) - dt.date(1970, 1, 1)).days; days = np.arange(day0, day0 + n)
    q = qc_days(F, days); mb = {d: v['bad'] for d, v in q['per_day'].items()}
    out = {'qc_days': {k: v for k, v in q.items() if k != 'per_day'}}
    for nm in ('nwp_repr', 'power_curve', 'variability'): out[nm] = TOOLS[nm](F, days, mb)
    out['qc_days']['bad_days'] = [str(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))) for d, b in mb.items() if b]
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
