"""Physical regional diagnosis (data only, no model, no Pangu): why do the Jiangxi power curves sit far left of the pooled Jilin +
Fujian curve, and how does the weather / power behaviour of Jiangxi differ from the source provinces?
Groups: JL (53 used farms, 2022-2024), FJ (37, 2022-08..2024), JX targets (29 moderate farms, 2024-2025), JX references (8).
Per farm, hourly (power = the :00 15-min value, ERA5 100 m bilinear at the farm, Beijing hour t <-> UTC t-8):
  s       equivalent speed-up vs the source curve: u_inv / u_ERA5, u_inv = inverse of the pooled JL+FJ curve at the observed cf
          (hours with 0.08 <= cf <= 0.70 and u_ERA5 >= 2 m/s; median). s > 1: the farm behaves as if its wind were s x ERA5.
  s by ERA5 wind direction (8 sectors, >= 150 h), by Beijing hour (8 x 3 h blocks), by season (DJF/MAM/JJA/SON);
          direction anisotropy = max/min sector s, diurnal amplitude = (max-min)/median of the 3-h block s, night/day ratio
          (20-05 h vs 10-15 h).
  low-at-wind share: hours with own-curve expected cf >= 0.5 (own isotonic fit on ERA5, all years) and observed cf < 0.05, by month
          (outage / icing / curtailment; one-sided anomalies)
  variability: 15-min increment std of cf; residual r = cf - own curve: hourly ACF at 6 h / 12 h, share of the variance in the
          daily mean
  JX only (2024 met towers): elevation from mean station pressure (standard atmosphere), tower 80 m / ERA5 100 m speed ratio
          (median, ERA5 >= 3 m/s, frozen runs >= 4 h removed)
Output: <cf_proto>/phys_diag/{group}.json and phys_diag/summary.json (correlations within Jiangxi)"""
import os, json, numpy as np, pandas as pd, h5py
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
C = Path('/shared_data_ssd3/liying/cf_proto'); OD = C / 'phys_diag'; OD.mkdir(exist_ok=True)
RUN = Path('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120')
P = np.load(C / 'gpow_pool_jlfj.npz'); gu, gg = P['u'], P['g']
mono = np.r_[True, np.diff(gg) > 1e-6]; INV_G, INV_U = gg[mono], gu[mono]          # strictly increasing part for the inverse
JXD = '/shared_data_hdd1/All_Datasets/JX新能源场站气象和功率'
GROUPS = {
    'JL': dict(h5=RUN.parent.parent / 'data/jilin_56farm_pad8.h5', farms=[s for s in range(56) if s not in (40, 47, 51)], t0='2022-01-01',
               era=[RUN / 'output/era5_100m.npy', RUN / 'output/era5_100m_2024.npy'], lat0=47.25, lon0=120.75, years=(2022, 2024)),
    'FJ': dict(h5='/shared_data_ssd3/liying/fujian_proto/fujian_37farm.h5', farms=list(range(37)), t0='2022-01-01',
               era=['/shared_data_ssd3/liying/fujian_proto/output/era5_100m.npy', '/shared_data_ssd3/liying/fujian_proto/output/era5_100m_2024.npy'],
               lat0=28.25, lon0=115.0, years=(2022, 2024)),
    'JX': dict(h5=C / 'jx/jiangxi_moderate29.h5', farms=list(range(29)), t0='2024-01-01', era=['/shared_data_ssd3/liying/jiangxi_qc/era5_100m_2024_2025.npy'],
               lat0=30.75, lon0=113.25, years=(2024, 2025)),
    'JXREF': dict(h5=C / 'jxref/jiangxi_ref8.h5', farms=list(range(8)), t0='2024-01-01', era=['/shared_data_ssd3/liying/jiangxi_qc/era5_100m_2024_2025.npy'],
                  lat0=30.75, lon0=113.25, years=(2024, 2025)),
}
SECT = np.arange(8); BLK = np.arange(8); SEAS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


def era_at(W, lat0, lon0, lat, lon):
    i = (lat0 - lat) / 0.25; j = (lon - lon0) / 0.25; i0, j0 = int(i), int(j); a, b = i - i0, j - j0
    bl = lambda k: ((1 - a) * (1 - b) * W[:, k, i0, j0] + (1 - a) * b * W[:, k, i0, j0 + 1] + a * (1 - b) * W[:, k, i0 + 1, j0] + a * b * W[:, k, i0 + 1, j0 + 1])
    u, v = bl(0).astype(float), bl(1).astype(float)
    return np.hypot(u, v), (np.degrees(np.arctan2(-u, -v)) + 360) % 360          # speed, meteorological direction (from)


def med(x, n=100): return float(np.median(x)) if len(x) >= n else np.nan


def acf(x, L):
    ok = np.isfinite(x[:-L]) & np.isfinite(x[L:]); a, b = x[:-L][ok], x[L:][ok]
    return float(np.corrcoef(a, b)[0, 1]) if ok.sum() > 200 else np.nan


def frozen_mask(x, n=48):   # 5-min samples constant for >= 4 h
    same = np.r_[False, np.diff(x) == 0]; out = np.zeros(len(x), bool); run = 0
    for k in range(len(x)):
        run = run + 1 if same[k] else 0
        if run >= n - 1: out[k - run:k + 1] = True
    return out


def tower(wcode, ehour):
    """2024 tower: mean pressure -> elevation; 80 m speed (hourly mean of 5-min) / ERA5 100 m"""
    p = f'{JXD}/2024年风电场气象观测和功率/24年实测数据/{wcode}.csv'
    if not os.path.exists(p): return {}
    d = pd.read_csv(p, encoding='latin1'); d.columns = ['Time', 'T', 'RH', 'P'] + [f'c{k}' for k in range(len(d.columns) - 4)]
    d['Time'] = pd.to_datetime(d['Time']); d = d.set_index('Time')
    pr = d['P'].astype(float); pr = pr[(pr > 600) & (pr < 1050)]
    w = d[d.columns[-2]].astype(float).values; w[(w < 0) | (w > 60)] = np.nan; w[frozen_mask(np.nan_to_num(w, nan=-1))] = np.nan
    wh = pd.Series(w, index=d.index).resample('h').mean()
    idx = pd.date_range('2024-01-01 00:00', '2024-12-31 23:00', freq='h'); wh = wh.reindex(idx).values; e = ehour[:len(idx)]
    ok = np.isfinite(wh) & (e >= 3)
    elev = 44330.8 * (1 - (pr.median() / 1013.25) ** 0.190263) if len(pr) > 1000 else np.nan
    return dict(elev_m=float(elev), tower_P_hPa=float(pr.median()) if len(pr) else np.nan, tower80_over_era5=med(wh[ok] / e[ok], 300),
                tower_valid_hours=int(ok.sum()), tower80_mean=float(np.nanmean(wh)))


def run(gname):
    G = GROUPS[gname]
    with h5py.File(G['h5'], 'r') as h:
        mw = h['power/station_mw'][:]; cap = h['stations/capacity_mw'][:]; lat = h['stations/latitude'][:]; lon = h['stations/longitude'][:]
        ids = h['stations/id'][:] if 'stations/id' in h else np.arange(len(cap)); ts = h['power/timestamp_unix'][:]
    q = mw / cap[None]; q[(q < -0.05) | (q > 1.2)] = np.nan; q = np.clip(q, 0, 1.05)
    t15 = pd.to_datetime(ts + 8 * 3600, unit='s'); assert t15[0] == pd.Timestamp(G['t0']) and (np.diff(ts) == 900).all(), (t15[0], G['t0'])
    keep = (t15.year >= G['years'][0]) & (t15.year <= G['years'][1])
    q, t15 = q[keep], t15[keep]; qh = q[::4]; th = t15[::4]
    W = np.concatenate([np.load(p, mmap_mode='r') for p in G['era']])                    # hourly from t0 (UTC)
    led = None
    if gname.startswith('JX'):
        led = pd.read_excel(f'{JXD}/2024年风电场气象观测和功率/power/新能源场站编号.xlsx').set_index('功率编号')
    out = []
    for f in G['farms']:
        e_utc, dr_utc = era_at(W, G['lat0'], G['lon0'], float(lat[f]), float(lon[f]))
        e = np.full(len(qh), np.nan); dr = np.full(len(qh), np.nan); n = min(len(qh) - 8, len(e_utc)); e[8:8 + n] = e_utc[:n]; dr[8:8 + n] = dr_utc[:n]
        c = qh[:, f]; hr = th.hour.values; mo = th.month.values
        ok = np.isfinite(c) & np.isfinite(e)
        a = ok & (c >= 0.08) & (c <= 0.70) & (e >= 2)
        s = np.interp(c, INV_G, INV_U) / np.maximum(e, 1e-3)
        r = dict(id=int(ids[f]), lat=float(lat[f]), lon=float(lon[f]), cap=float(cap[f]), cf_mean=float(np.nanmean(c)), era_mean=float(np.nanmean(e[ok])),
                 s=med(s[a]))
        sec = ((dr + 22.5) % 360 // 45).astype(int)
        r['s_dir'] = [med(s[a & (sec == k)], 150) for k in SECT]
        r['hours_dir'] = [int((ok & (sec == k)).sum()) for k in SECT]
        r['s_blk'] = [med(s[a & (hr // 3 == k)], 150) for k in BLK]
        r['s_season'] = {k: med(s[a & np.isin(mo, v)], 150) for k, v in SEAS.items()}
        sd = np.array([x for x in r['s_dir'] if np.isfinite(x)]); sb = np.array([x for x in r['s_blk'] if np.isfinite(x)])
        r['dir_aniso'] = float(sd.max() / sd.min()) if len(sd) >= 4 else np.nan
        r['diurnal_amp'] = float((sb.max() - sb.min()) / np.median(sb)) if len(sb) >= 6 else np.nan
        night, day = med(s[a & ((hr >= 20) | (hr <= 5))]), med(s[a & (hr >= 10) & (hr <= 15)]); r['night_over_day'] = night / day if day else np.nan
        g = IsotonicRegression(out_of_bounds='clip').fit(e[ok], c[ok]); ex = np.full(len(c), np.nan); ex[ok] = g.predict(e[ok])
        hi = ok & (ex >= 0.5); low = hi & (c < 0.05)
        r['low_at_wind'] = float(low.sum() / max(hi.sum(), 1)); r['low_at_wind_month'] = [float(low[mo == m].sum() / max(hi[mo == m].sum(), 1)) for m in range(1, 13)]
        r['inc15_std'] = float(np.nanstd(np.diff(q[:, f])))
        res = np.where(ok, c - ex, np.nan); r['res_acf6'], r['res_acf12'] = acf(res, 6), acf(res, 12)
        dm = pd.Series(res).groupby(np.arange(len(res)) // 24).transform('mean').values; okr = np.isfinite(res) & np.isfinite(dm)
        r['daily_share'] = float(np.var(dm[okr]) / np.var(res[okr]))
        r['own_curve_R2'] = float(1 - np.nanvar(c[ok] - ex[ok]) / np.nanvar(c[ok]))
        if led is not None:
            wcode = int(led.loc[int(ids[f]), '气象监测站编号']) if int(ids[f]) in led.index else None
            if wcode: r.update(tower(wcode, e))
        out.append(r)
    (OD / f'{gname}.json').write_text(json.dumps(out, indent=1)); return out


if __name__ == '__main__':
    import sys
    R = {g: run(g) for g in (sys.argv[1:] or GROUPS)}
    print({g: dict(n=len(v), s_med=round(float(np.nanmedian([x['s'] for x in v])), 3)) for g, v in R.items()})
