"""Data quality flags for 15-min farm power (2022-2023) and their impact; sample masks for the prototype dataset.
Flags per 15-min point (runs of >= MINRUN consecutive points):
  missing  : NaN (whole-row gaps of the data system)
  outage   : cf <= 0.01 while expected power g(ERA5 100 m) >= 0.25 (run mean)
  curtail  : cf < 0.6 g, g >= 0.4, and cf nearly flat (run std < 0.03)   (dispatch-cap plateau)
  frozen   : identical non-zero value repeated
  control  : cf > g + 0.35 with g <= 0.5 (opposite-sign deviation; estimates how often ERA5 error alone creates such runs)
ERA5 is used ONLY to label data for cleaning, never as a forecast input.
Impact: share of residual SSE (cf - g)^2 by flag; RMSE of the Pangu-decoupled day-ahead point forecast (dataset feature
gpow_dec) on test samples with/without flagged points.
Outputs: output/proto/data_quality.json, output/proto/sample_masks.npz ([D,S] masks aligned with dataset.npz)."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from common import *
from power_tests import split_masks

MINRUN = 8


def runs_mask(cond, minrun=MINRUN, extra=None):
    """mark points belonging to runs of True with length >= minrun (and extra(run_slice) True if given). cond [T]"""
    out = np.zeros_like(cond)
    d = np.diff(np.r_[0, cond.astype(np.int8), 0]); st = np.flatnonzero(d == 1); en = np.flatnonzero(d == -1)
    for a, b in zip(st, en):
        if b - a >= minrun and (extra is None or extra(a, b)):
            out[a:b] = True
    return out


if __name__ == '__main__':
    import h5py
    with h5py.File(POWER_H5, 'r') as f:
        t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
    m = (t >= T0) & (t < T1); t = t[m]; cf = (mw[m] / cap[None]).astype(float)
    n = (T1 - T0) // 3600; hours = T0 + np.arange(n) * 3600; S = cf.shape[1]; Tn = len(t)
    assert Tn == n * 4
    tr, te = split_masks(hours)
    slat, slon, _ = stations(); sr, sc = frac_index(slat, slon)
    era, eidx, w100 = load_era5()
    E = bilinear(speed(np.asarray(w100[:, 0]), np.asarray(w100[:, 1])), np.broadcast_to(sr, (n, S)), np.broadcast_to(sc, (n, S)))[0]
    cfh = cf[0::4]
    G = np.full((Tn, S), np.nan)
    for s in range(S):
        a = tr & np.isfinite(E[:, s]) & np.isfinite(cfh[:, s])
        g = IsotonicRegression(out_of_bounds='clip').fit(E[a, s], cfh[a, s])
        gh = np.full(n, np.nan); ok = np.isfinite(E[:, s]); gh[ok] = g.predict(E[ok, s])
        nx = np.r_[gh[1:], gh[-1]]; fr = np.tile(np.arange(4) / 4.0, n)
        G[:, s] = (1 - fr) * np.repeat(gh, 4) + fr * np.repeat(nx, 4)      # hourly expected power -> 15 min (linear)
    F = {k: np.zeros((Tn, S), bool) for k in ['missing', 'outage', 'curtail', 'frozen', 'control']}
    for s in range(S):
        x, g = cf[:, s], G[:, s]
        F['missing'][:, s] = np.isnan(x)
        F['outage'][:, s] = runs_mask(np.nan_to_num(x, nan=1) <= 0.01, extra=lambda a, b: np.nanmean(g[a:b]) >= 0.25)
        F['curtail'][:, s] = runs_mask((np.nan_to_num(x, nan=1) < 0.6 * g) & (g >= 0.4), extra=lambda a, b: np.nanstd(x[a:b]) < 0.03)
        F['control'][:, s] = runs_mask((np.nan_to_num(x, nan=0) > g + 0.35) & (g <= 0.5))
        same = np.r_[False, np.abs(np.diff(x)) < 1e-9] & (np.nan_to_num(x) > 0.01)
        F['frozen'][:, s] = runs_mask(same, minrun=MINRUN - 1)
    any_bad = F['outage'] | F['curtail'] | F['frozen']
    fin = np.isfinite(cf) & np.isfinite(G)
    r2 = np.where(fin, (cf - G) ** 2, 0)
    res = {'definition': __doc__, 'point_fraction': {k: float(v.mean()) for k, v in F.items()},
           'point_fraction_any_operational': float(any_bad.mean()),
           'share_of_residual_SSE_15min': {k: float(r2[v & fin].sum() / r2.sum()) for k, v in F.items() if k != 'missing'}}
    res['share_of_residual_SSE_15min']['any_operational'] = float(r2[any_bad & fin].sum() / r2.sum())
    res['per_farm'] = {int(s): {k: float(F[k][:, s].mean()) for k in F} for s in range(S)}
    # sample masks aligned with the prototype dataset
    Z = np.load(OUT / 'proto/dataset.npz')
    cond, y, hist, split, org = Z['cond'], Z['y'], Z['hist'], Z['split'], Z['origin_unix']
    D = len(org); k0 = (org - T0) // 900
    tidx = k0[:, None] + np.arange(1, 97)[None]; hidx = k0[:, None] - np.arange(23, -1, -1)[None]
    nan_free = np.isfinite(y).all(2) & np.isfinite(hist).all(2) & np.isfinite(cond).all((2, 3))
    opfrac = any_bad[tidx].mean(1)                          # [D,S] fraction of flagged target points
    ophist = any_bad[hidx].any(1)
    res['samples'] = dict(total=int(D * S), nan_free=int(nan_free.sum()),
                          nan_free_and_no_operational=int((nan_free & (opfrac == 0) & ~ophist).sum()),
                          nan_free_with_operational=int((nan_free & ((opfrac > 0) | ophist)).sum()))
    # impact on a day-ahead forecast: Pangu-decoupled power feature (index 11) vs truth, test split
    gp = cond[..., 11]; te_s = (split == 2)[:, None] & nan_free
    def rmse(mask):
        e = (gp - y)[mask]; return float(np.sqrt(np.mean(e ** 2)))
    clean = te_s & (opfrac == 0); dirty = te_s & (opfrac > 0)
    res['impact_dayahead_point_forecast_test'] = dict(rmse_all_nanfree=rmse(te_s), rmse_clean=rmse(clean), rmse_flagged=rmse(dirty),
                                                      n_clean=int(clean.sum()), n_flagged=int(dirty.sum()),
                                                      share_SSE_from_flagged_samples=float(((gp - y)[dirty] ** 2).sum() / ((gp - y)[te_s] ** 2).sum()))
    np.savez_compressed(OUT / 'proto/sample_masks.npz', nan_free=nan_free, opfrac=opfrac.astype(np.float32), ophist=ophist)
    save_json('proto/data_quality.json', res)
    import json; print(json.dumps({k: v for k, v in res.items() if k not in ('per_farm', 'definition')}, indent=1))
