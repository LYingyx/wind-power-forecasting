"""Data-quality flags for 2022-2024 and sample masks for dataset2 (24 h history).  Same flag rules as data_quality.py:
runs of >= 8 points (2 h): outage (cf <= 0.01 while g(ERA5 100 m) >= 0.25), flat curtailment (cf < 0.6 g, g >= 0.4,
std < 0.03), frozen non-zero values, and an opposite-sign control. g is fitted on 2022-2023 only.
ERA5 is used ONLY to label data for cleaning, never as a forecast input.
Also: capacity check = monthly 99.5th percentile of cf per farm (expansion / derating shows as a level shift).
Outputs: output/proto/data_quality2.json, output/proto/sample_masks2.npz"""
import numpy as np, h5py
from sklearn.isotonic import IsotonicRegression
from common import *
from data_quality import runs_mask, MINRUN


if __name__ == '__main__':
    with h5py.File(POWER_H5, 'r') as f:
        t = f['power/timestamp_unix'][:]; mw = f['power/station_mw'][:]; cap = f['stations/capacity_mw'][:]
    m = (t >= T0) & (t < T2); t = t[m]
    cf = mw[m] / cap[None]; cf[(cf < -0.05) | (cf > 1.2)] = np.nan; cf = np.clip(cf, 0, 1.05)
    n2 = (T2 - T0) // 3600; S = cf.shape[1]; Tn = n2 * 4
    Q = np.full((Tn, S), np.nan); Q[(t - T0) // 900] = cf
    slat, slon, _ = stations(); sr, sc = frac_index(slat, slon)
    w = np.concatenate([np.load(OUT / 'era5_100m.npy'), np.load(OUT / 'era5_100m_2024.npy')])
    assert len(w) == n2, (len(w), n2)
    E = bilinear(speed(w[:, 0], w[:, 1]), np.broadcast_to(sr, (n2, S)), np.broadcast_to(sc, (n2, S)))[0]
    cfh = Q[0::4]; tr = np.arange(n2) < (T1 - T0) // 3600
    G = np.full((Tn, S), np.nan)
    for s in range(S):
        a = tr & np.isfinite(E[:, s]) & np.isfinite(cfh[:, s])
        g = IsotonicRegression(out_of_bounds='clip').fit(E[a, s], cfh[a, s])
        gh = np.full(n2, np.nan); ok = np.isfinite(E[:, s]); gh[ok] = g.predict(E[ok, s])
        nx = np.r_[gh[1:], gh[-1]]; fr = np.tile(np.arange(4) / 4.0, n2)
        G[:, s] = (1 - fr) * np.repeat(gh, 4) + fr * np.repeat(nx, 4)
    F = {k: np.zeros((Tn, S), bool) for k in ['missing', 'outage', 'curtail', 'frozen', 'control']}
    for s in range(S):
        x, g = Q[:, s], G[:, s]
        F['missing'][:, s] = np.isnan(x)
        F['outage'][:, s] = runs_mask(np.nan_to_num(x, nan=1) <= 0.01, extra=lambda a, b: np.nanmean(g[a:b]) >= 0.25)
        F['curtail'][:, s] = runs_mask((np.nan_to_num(x, nan=1) < 0.6 * g) & (g >= 0.4), extra=lambda a, b: np.nanstd(x[a:b]) < 0.03)
        F['control'][:, s] = runs_mask((np.nan_to_num(x, nan=0) > g + 0.35) & (g <= 0.5))
        same = np.r_[False, np.abs(np.diff(x)) < 1e-9] & (np.nan_to_num(x) > 0.01)
        F['frozen'][:, s] = runs_mask(same, minrun=MINRUN - 1)
    bad = F['outage'] | F['curtail'] | F['frozen']
    yr = np.array([int(np.datetime64(f'{Y}-01-01', 's').astype(np.int64)) for Y in list(TRAIN_YEARS) + [TEST_YEAR]] + [T2])
    tq = T0 + np.arange(Tn) * 900
    res = {'by_year': {}}
    for i, Y in enumerate(list(TRAIN_YEARS) + [TEST_YEAR]):
        k = (tq >= yr[i]) & (tq < yr[i + 1])
        res['by_year'][Y] = {kk: float(v[k].mean()) for kk, v in F.items()}
        res['by_year'][Y]['any_operational'] = float(bad[k].mean())
    # capacity check: monthly 99.5th percentile of cf
    import datetime as dt
    mon = np.array([dt.datetime.utcfromtimestamp(int(x)).strftime('%Y-%m') for x in tq[::4]])
    um = sorted(set(mon)); p995 = np.full((len(um), S), np.nan)
    Qh = Q[0::4]
    for i, mm in enumerate(um):
        p995[i] = np.nanpercentile(Qh[mon == mm], 99.5, axis=0)
    jumps = []
    for s in range(S):
        v = p995[:, s]; med1 = np.nanmedian(v[:12 * len(TRAIN_YEARS)]); med2 = np.nanmedian(v[12 * len(TRAIN_YEARS):])   # 2022-23 vs 2024
        if np.isfinite(med1) and np.isfinite(med2) and abs(med2 - med1) > 0.15:
            jumps.append(dict(farm=s, p995_2022_23=float(med1), p995_2024=float(med2)))
    res['capacity_level_shift_2024_vs_2022_23(>0.15)'] = jumps
    res['monthly_p995_mean_over_farms'] = {mm: float(np.nanmean(p995[i])) for i, mm in enumerate(um)}
    Z = np.load(OUT / 'proto/dataset2.npz')
    cond, y, hist, split, org = Z['cond'], Z['y'], Z['hist'], Z['split'], Z['origin_unix']
    D = len(org); HL = hist.shape[2]; k0 = (org - T0) // 900
    tidx = k0[:, None] + np.arange(1, 97)[None]; hidx = k0[:, None] - np.arange(HL - 1, -1, -1)[None]
    nan_free = np.isfinite(y).all(2) & np.isfinite(hist).all(2) & np.isfinite(cond).all((2, 3))
    opfrac = bad[tidx].mean(1); ophist = bad[hidx].any(1)
    res['samples'] = {}
    for nm, sp in [('train', 0), ('val', 1), ('test', 2)]:
        msk = (split == sp)[:, None] & np.ones((1, S), bool)
        res['samples'][nm] = dict(total=int(msk.sum()), nan_free=int((msk & nan_free).sum()),
                                  clean=int((msk & nan_free & (opfrac == 0) & ~ophist).sum()))
    np.savez_compressed(OUT / 'proto/sample_masks2.npz', nan_free=nan_free, opfrac=opfrac.astype(np.float32), ophist=ophist)
    save_json('proto/data_quality2.json', res)
    import json; print(json.dumps({k: v for k, v in res.items() if k != 'monthly_p995_mean_over_farms'}, indent=1))
