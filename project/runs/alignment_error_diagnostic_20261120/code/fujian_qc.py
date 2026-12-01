"""Fujian wind-farm data-quality screening (2022-2024) and wind-power scatter plots.
Power: 15-min CSV (Beijing time, MW) from 2022-2023-FuJian and 2024-FuJianWindPower; capacity / coordinates from 福建信息表.xlsx.
Wind: ERA5 100 m wind speed (hourly, bilinear at the farm) - no on-site wind measurements exist, so the scatter is wider than a
turbine power curve; it is used to check shape (monotone S curve with a plateau), stability across years and missing data.
Per farm and year: availability; p99.5 of power / rated capacity; binned median power curve (1 m/s bins); isotonic-fit R^2;
year-to-year change of the curve (capacity expansion / derating); share of long constant runs (stuck data).
Outputs (repo dir given as argv[1]): fujian_qc_metrics.csv, fujian_selected.json, fujian_scatter_p{k}.png, fujian_capacity_p{k}.png"""
import sys, json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Serif CJK SC', 'Noto Serif CJK JP', 'WenQuanYi Zen Hei', 'SimHei', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
OUTD = sys.argv[1] if len(sys.argv) > 1 else '/tmp/fujian_qc'; os.makedirs(OUTD, exist_ok=True)
B = '/shared_data_hdd1/All_Datasets/重大天气过程（寒潮、台风、覆冰）'
info = pd.read_excel(B + '/2022-2024-FuJian/福建信息表.xlsx')
W = np.load('/shared_data_ssd3/liying/fujian_pangu_daily_20261127/era5_100m_2022_2024.npy', mmap_mode='r')   # [h, 2, 24, 25], h0 = 2022-01-01 00 UTC
LAT = 28.25 - 0.25 * np.arange(24); LON = 115.0 + 0.25 * np.arange(25)
T0 = pd.Timestamp('2022-01-01 00:00', tz='UTC'); NH = W.shape[0]
idx15 = pd.date_range('2022-01-01 00:00', '2024-12-31 23:45', freq='15min')   # Beijing time
VALID0 = pd.Timestamp('2022-08-15')   # all Fujian records start in Aug 2022; availability is counted from here


def load_power(sid):
    parts = []
    for p in (f'{B}/2022-2024-FuJian/2022-2023-FuJian/{sid}.csv', f'{B}/2024年重大天气过程标签/2024-FuJianWindPower/2024年实际功率csv/{sid}.csv'):
        if os.path.exists(p): d = pd.read_csv(p); d['Time'] = pd.to_datetime(d['Time']); parts.append(d)
    d = pd.concat(parts).drop_duplicates('Time', keep='last').set_index('Time')['Power']
    return d.reindex(idx15).astype(float)


def bilinear(lat, lon):
    i = (LAT[0] - lat) / 0.25; j = (lon - LON[0]) / 0.25; i0, j0 = int(np.floor(i)), int(np.floor(j)); a, b = i - i0, j - j0
    u = (1 - a) * (1 - b) * W[:, 0, i0, j0] + (1 - a) * b * W[:, 0, i0, j0 + 1] + a * (1 - b) * W[:, 0, i0 + 1, j0] + a * b * W[:, 0, i0 + 1, j0 + 1]
    v = (1 - a) * (1 - b) * W[:, 1, i0, j0] + (1 - a) * b * W[:, 1, i0, j0 + 1] + a * (1 - b) * W[:, 1, i0 + 1, j0] + a * b * W[:, 1, i0 + 1, j0 + 1]
    return np.sqrt(u ** 2 + v ** 2)


def longest_flat_share(x, n=16):   # share of points inside constant runs >= 4 h (excluding zeros / NaN)
    y = x.values; same = np.r_[False, (y[1:] == y[:-1]) & np.isfinite(y[1:]) & (y[1:] != 0)]
    run = np.zeros(len(y), int)
    for k in range(1, len(y)): run[k] = run[k - 1] + 1 if same[k] else 0
    return float((run >= n).mean())


rows, curves, data = [], {}, {}
YEARS = (2022, 2023, 2024); BINS = np.arange(0, 21, 1.0)
for _, r in info.iterrows():
    sid = int(r['站点编号']); cap = float(r['装机容量(MW)']); lat, lon = r['场站位置纬度'], r['场站位置经度']
    P = load_power(sid); cf = (P / cap).clip(-0.05, 1.3)
    rec = dict(id=sid, name=r['站点名称'], cap=cap, lat=lat, lon=lon)
    if pd.isna(lat):
        rec.update(status='exclude', reason='缺坐标'); rows.append(rec); continue
    ws = bilinear(float(lat), float(lon))
    # hourly power aligned to ERA5 hours: ERA5 hour t (UTC) <-> Beijing t+8 ; mean of the 15-min points at -15, 0, +15 min
    pb = cf.copy(); pb.index = pb.index - pd.Timedelta(hours=8)                    # -> UTC
    ph = pb.rolling(3, center=True, min_periods=2).mean().reindex(pd.date_range(T0.tz_localize(None), periods=NH, freq='h'))
    hrs = ph.index; data[sid] = (hrs.year.values, ws, ph.values)
    flags = []
    for y in YEARS:
        sel = (cf.index.year == y) & (cf.index >= VALID0); avail = float(np.isfinite(cf[sel]).mean()); p995 = float(np.nanpercentile(cf[sel], 99.5)) if avail > 0.05 else np.nan
        m = (hrs.year == y) & np.isfinite(ph.values) & np.isfinite(ws)
        r2 = np.nan; cur = np.full(len(BINS) - 1, np.nan)
        if m.sum() > 500:
            iso = IsotonicRegression(out_of_bounds='clip').fit(ws[m], ph.values[m]); pr = iso.predict(ws[m])
            r2 = float(1 - ((ph.values[m] - pr) ** 2).sum() / ((ph.values[m] - ph.values[m].mean()) ** 2).sum())
            for k in range(len(BINS) - 1):
                s = m & (ws >= BINS[k]) & (ws < BINS[k + 1])
                if s.sum() >= 20: cur[k] = np.nanmedian(ph.values[s])
        curves[(sid, y)] = cur
        rec.update({f'avail_{y}': avail, f'p995_{y}': p995, f'isoR2_{y}': r2, f'flat_{y}': longest_flat_share(cf[sel])})
        if avail < 0.7: flags.append(f'{y}缺测{1 - avail:.0%}')
        if np.isfinite(p995) and p995 > 1.15: flags.append(f'{y}超装机{p995:.2f}')
        if np.isfinite(r2) and r2 < 0.35: flags.append(f'{y}非S型R²={r2:.2f}')
        if rec[f'flat_{y}'] > 0.05: flags.append(f'{y}死值{rec[f"flat_{y}"]:.0%}')
    # capacity expansion / derating: compare upper part of the curve (bins >= 8 m/s) and p99.5 across years
    ref = [np.nanmean(curves[(sid, y)][8:14]) for y in YEARS]; p = [rec[f'p995_{y}'] for y in YEARS]
    okref = [x for x in ref if np.isfinite(x) and x > 0.05]
    if len(okref) >= 2 and max(okref) / min(okref) > 1.35: flags.append(f'曲线高段年际变化{max(okref) / min(okref):.2f}倍')
    okp = [x for x in p if np.isfinite(x) and x > 0.05]
    if len(okp) >= 2 and max(okp) / min(okp) > 1.35: flags.append(f'p99.5年际变化{max(okp) / min(okp):.2f}倍')
    hard = [f for f in flags if ('缺测' in f) or ('死值' in f) or ('超装机' in f)]
    big = [f for f in flags if '年际变化' in f and float(f.split('变化')[1].rstrip('倍')) > 1.6]
    rec['flags'] = '; '.join(flags); rec['status'] = 'exclude' if (hard or big) else ('review' if flags else 'keep'); rows.append(rec)
M = pd.DataFrame(rows); M.to_csv(f'{OUTD}/fujian_qc_metrics.csv', index=False)
keep = M[M.status == 'keep'].id.astype(int).tolist(); M['why'] = M['flags'].fillna('').astype(str) + M.get('reason', pd.Series('', index=M.index)).fillna('').astype(str)
json.dump(dict(valid_period='2022-08-15 .. 2024-12-31 (Fujian records start in Aug 2022)', n_total=len(M), n_keep=len(keep), keep=keep,
               review={int(a): b for a, b in zip(M[M.status == 'review'].id, M[M.status == 'review'].why)},
               exclude={int(a): b for a, b in zip(M[M.status == 'exclude'].id, M[M.status == 'exclude'].why)}),
          open(f'{OUTD}/fujian_selected.json', 'w'), ensure_ascii=False, indent=1)
print('keep', len(keep), 'review', int((M.status == 'review').sum()), 'exclude', int((M.status == 'exclude').sum()), 'of', len(M))
# scatter pages: 16 farms per page, 3 years colored, binned median per year
COL = {2022: '#1f77b4', 2023: '#2ca02c', 2024: '#d62728'}
ids = M.id.astype(int).tolist()
for pg in range(0, len(ids), 16):
    fig, axs = plt.subplots(4, 4, figsize=(18, 16)); axs = axs.ravel()
    for ax, sid in zip(axs, ids[pg:pg + 16]):
        rec = M[M.id == sid].iloc[0]
        if sid not in data: ax.set_title(f'{sid} {rec["name"]} 缺坐标'); ax.axis('off'); continue
        yr, ws, ph = data[sid]
        for y in YEARS:
            m = (yr == y) & np.isfinite(ph) & np.isfinite(ws); s = np.random.default_rng(0).choice(np.flatnonzero(m), min(3000, m.sum()), replace=False) if m.sum() else []
            ax.scatter(ws[s], ph[s], s=2, alpha=0.25, color=COL[y]); c = curves[(sid, y)]
            ax.plot(BINS[:-1] + 0.5, c, color=COL[y], lw=2, label=f'{y}')
        ax.set_xlim(0, 20); ax.set_ylim(-0.05, 1.25); ax.axhline(1, color='k', lw=0.5, ls='--')
        lab = {'keep': '保留', 'review': '待定', 'exclude': '排除'}[rec.status]; colr = {'keep': 'k', 'review': '#d08000', 'exclude': 'r'}[rec.status]
        ax.set_title(f'{sid} {rec["name"]} {rec["cap"]:.0f}MW [{lab}]', fontsize=10, color=colr)
        if rec.status != 'keep': ax.text(0.3, 1.15, str(rec['why'])[:70], fontsize=7, color=colr)
        ax.set_xlabel('ERA5 100 m 风速 (m/s)', fontsize=8); ax.set_ylabel('功率 / 装机', fontsize=8); ax.legend(fontsize=7, loc='lower right')
    for ax in axs[len(ids[pg:pg + 16]):]: ax.axis('off')
    fig.tight_layout(); fig.savefig(f'{OUTD}/fujian_scatter_p{pg // 16 + 1}.png', dpi=80); plt.close(fig)
# capacity check pages: monthly p99 of power / capacity
for pg in range(0, len(ids), 16):
    fig, axs = plt.subplots(4, 4, figsize=(18, 12)); axs = axs.ravel()
    for ax, sid in zip(axs, ids[pg:pg + 16]):
        rec = M[M.id == sid].iloc[0]; cf = (load_power(sid) / rec['cap'])
        mp = cf.resample('MS').quantile(0.99); av = cf.notna().resample('MS').mean()
        ax.plot(mp.index, mp.values, 'k.-', label='月 p99 / 装机'); ax.bar(av.index, av.values, width=20, alpha=0.25, label='可用率')
        ax.axhline(1, color='r', lw=0.5); ax.set_ylim(0, 1.4); ax.set_title(f'{sid} {rec["name"]}', fontsize=10, color={'keep': 'k', 'review': '#d08000', 'exclude': 'r'}[rec.status]); ax.tick_params(labelsize=7)
    for ax in axs[len(ids[pg:pg + 16]):]: ax.axis('off')
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{OUTD}/fujian_capacity_p{pg // 16 + 1}.png', dpi=80); plt.close(fig)
print('plots done')
