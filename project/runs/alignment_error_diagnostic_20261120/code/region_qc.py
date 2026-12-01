"""Wind-farm data-quality screening + wind-power scatter plots for JL / FJ / JX (same rules as fujian_qc.py).
Usage: python region_qc.py REGION OUTDIR      REGION in {JL, FJ, JX}
- JL: all 119 farms of 吉林信息表.xlsx, 2022-2024, x-axis = ERA5 100 m wind (bilinear on the Jilin 24x25 crop; farms outside the crop
      are flagged and not plotted). Already-used farms (53 = jilin_56farm_pad8.h5 minus indices 40, 47, 51) get red titles.
- FJ: all farms of 福建信息表.xlsx, 2022-08-15..2024, ERA5 100 m (Fujian crop). The 37 used farms get red titles.
- JX: all wind farms (类型 == 风电) of 新能源场站编号.xlsx, 2024-2025, 5-min power -> 15 min; x-axis = ERA5 100 m wind (Jiangxi crop,
      extract_era5_100m_jiangxi.py). The on-site towers are not used: many have no 2025 records or stuck values. Their 80 m availability
      is only reported (tower_avail). Capacity from 新能源场站台账.xlsx.
Per farm and year: availability; p99.5 of power/capacity; isotonic R^2 of hourly power vs wind; share of >=4 h constant runs (stuck);
binned median power curve; year-to-year change of the curve top (bins of the farm's upper wind range) and of p99.5;
high-wind median ratio min/max across years (the manual Fujian rule, < 0.82 -> exclude); quarterly p99 step (max/min > 1.30 -> review).
Status: exclude if missing > 30 %, stuck > 5 %, p99.5 > 1.15, inter-annual change > 1.6x, or high-wind ratio < 0.82; review if any other
flag; keep otherwise. Outputs: {r}_qc_metrics.csv, {r}_selected.json, {r}_scatter_p*.png, {r}_capacity_p*.png"""
import sys, json, os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Serif CJK SC', 'Noto Serif CJK JP', 'WenQuanYi Zen Hei', 'SimHei', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
REG = sys.argv[1]; OUTD = sys.argv[2]; os.makedirs(OUTD, exist_ok=True); r = REG.lower()
B = '/shared_data_hdd1/All_Datasets/重大天气过程（寒潮、台风、覆冰）'
JXD = '/shared_data_hdd1/All_Datasets/JX新能源场站气象和功率'
PROJ = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
RUN = PROJ + '/runs/alignment_error_diagnostic_20261120'
BINS = np.arange(0, 21, 1.0)

# ---------------------------------------------------------------- region set-up
if REG == 'JL':
    YEARS = (2022, 2023, 2024); VALID0 = pd.Timestamp('2022-01-01')
    info = pd.read_excel(B + '/2022-2024-JiLin/吉林信息表.xlsx')
    farms = pd.DataFrame(dict(id=info['站点编号'].astype(int), name=info['站点名称'], cap=info['装机容量(MW)'].astype(float),
                              lat=info['场站位置纬度'], lon=info['场站位置经度']))
    import h5py
    with h5py.File(PROJ + '/data/jilin_56farm_pad8.h5', 'r') as f: ids56 = [int(x) for x in f['stations/id'][:]]
    USED = {ids56[i] for i in range(56) if i not in (40, 47, 51)}
    W = np.concatenate([np.load(RUN + '/output/era5_100m.npy', mmap_mode='r'), np.load(RUN + '/output/era5_100m_2024.npy', mmap_mode='r')])
    LAT = np.load(PROJ + '/data/static/weather_latitude.npy') if os.path.exists(PROJ + '/data/static/weather_latitude.npy') else 47.25 - 0.25 * np.arange(24)
    LON = 120.75 + 0.25 * np.arange(25)
    idx15 = pd.date_range('2022-01-01 00:00', '2024-12-31 23:45', freq='15min')
    PATHS = lambda sid: (f'{B}/2022-2024-JiLin/2022-2023-Jilin/{sid}.csv', f'{B}/2024年重大天气过程标签/2024-JiLinWindPower/{sid}.csv')
    XLAB = 'ERA5 100 m 风速 (m/s)'
elif REG == 'FJ':
    YEARS = (2022, 2023, 2024); VALID0 = pd.Timestamp('2022-08-15')
    info = pd.read_excel(B + '/2022-2024-FuJian/福建信息表.xlsx')
    farms = pd.DataFrame(dict(id=info['站点编号'].astype(int), name=info['站点名称'], cap=info['装机容量(MW)'].astype(float),
                              lat=info['场站位置纬度'], lon=info['场站位置经度']))
    USED = set(int(x) for x in json.load(open(RUN + '/output/fujian_qc/fujian_final_stations.json'))['stations'])
    W = np.load('/shared_data_ssd3/liying/fujian_pangu_daily_20261127/era5_100m_2022_2024.npy', mmap_mode='r')
    LAT = 28.25 - 0.25 * np.arange(24); LON = 115.0 + 0.25 * np.arange(25)
    idx15 = pd.date_range('2022-01-01 00:00', '2024-12-31 23:45', freq='15min')
    PATHS = lambda sid: (f'{B}/2022-2024-FuJian/2022-2023-FuJian/{sid}.csv', f'{B}/2024年重大天气过程标签/2024-FuJianWindPower/2024年实际功率csv/{sid}.csv')
    XLAB = 'ERA5 100 m 风速 (m/s)'
elif REG == 'JX':
    YEARS = (2024, 2025); VALID0 = pd.Timestamp('2024-01-01'); USED = set()
    code = pd.read_excel(JXD + '/2024年风电场气象观测和功率/power/新能源场站编号.xlsx')
    led = pd.read_excel(JXD + '/2025年风电场气象观测和功率/新能源场站台账.xlsx').set_index('plant_code')
    code = code[code['类型'] == '风电']
    farms = pd.DataFrame(dict(id=code['功率编号'].astype(int), tower=code['气象监测站编号'].astype(int), name=code['功率编号'].astype(str),
                              cap=[float(led.loc[i, 'capacity(MW)']) if i in led.index else np.nan for i in code['功率编号']],
                              lat=code['纬度'], lon=code['经度']))
    idx15 = pd.date_range('2024-01-01 00:00', '2025-12-31 23:45', freq='15min')
    PATHS = lambda sid: (f'{JXD}/2024年风电场气象观测和功率/power/24年实际功率按照场站划分/{sid}.csv',
                         f'{JXD}/2025年风电场气象观测和功率/25年实际功率按照场站划分/{sid}.csv')
    W = np.load('/shared_data_ssd3/liying/jiangxi_qc/era5_100m_2024_2025.npy', mmap_mode='r'); W0 = '2024-01-01'
    LAT = 30.75 - 0.25 * np.arange(26); LON = 113.25 + 0.25 * np.arange(20)
    TOWER = lambda tid: (f'{JXD}/2024年风电场气象观测和功率/24年实测数据/{tid}.csv', f'{JXD}/2025年风电场气象观测和功率/25气象实测数据按场站划分/{tid}.csv')
    XLAB = 'ERA5 100 m 风速 (m/s)'
REQ = YEARS[-2:]   # years that must be complete: the last training year (history / few-shot diagnosis) and the test year
W0 = W0 if REG == 'JX' else '2022-01-01'
farms = farms.sort_values('id').reset_index(drop=True)
hidx = pd.date_range(idx15[0], idx15[-1].floor('h'), freq='h')   # hourly, local (Beijing) time


def read_csv(p):
    for enc in ('utf-8', 'gbk'):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: continue
    return pd.read_csv(p, encoding='latin1')


def load_power(sid):
    parts = []
    for p in PATHS(sid):
        if os.path.exists(p):
            d = read_csv(p); d = d.rename(columns={d.columns[0]: 'Time'}); d['Time'] = pd.to_datetime(d['Time']); parts.append(d[['Time', 'Power']])
    if not parts: return pd.Series(np.nan, index=idx15)
    d = pd.concat(parts).drop_duplicates('Time', keep='last').set_index('Time')['Power'].astype(float).sort_index()
    if REG == 'JX': d = d.resample('15min').mean()                         # 5-min -> 15-min (label = start of the interval)
    return d.reindex(idx15)


def tower_wind(tid):   # JX: hourly mean of the highest-level wind speed (column order: Time, T, RH, P, then speed/direction pairs)
    parts = []
    for p in TOWER(tid):
        if os.path.exists(p):
            d = read_csv(p); t = pd.to_datetime(d.iloc[:, 0])   # column order differs between 2024 and 2025 files -> pick by name
            col = next((c for h in ('80', '70', '50', '30', '10') for c in d.columns if str(c).startswith(h + '米风速')), None)
            if col is None: continue
            v = pd.to_numeric(d[col], errors='coerce')
            v[(v < 0) | (v > 60)] = np.nan; parts.append(pd.Series(v.values, index=t))
    if not parts: return np.full(len(hidx), np.nan)
    s = pd.concat(parts); s = s[~s.index.duplicated(keep='last')].sort_index()
    return s.resample('h').mean().reindex(hidx).values


def era5_wind(lat, lon):   # hourly ERA5 100 m speed on hidx (Beijing hour t <-> UTC t-8; W hour 0 = 2022-01-01 00 UTC)
    i = (LAT[0] - lat) / 0.25; j = (lon - LON[0]) / 0.25; i0, j0 = int(np.floor(i)), int(np.floor(j))
    if not (0 <= i0 < len(LAT) - 1 and 0 <= j0 < len(LON) - 1): return None
    a, b = i - i0, j - j0
    def bl(k): return ((1 - a) * (1 - b) * W[:, k, i0, j0] + (1 - a) * b * W[:, k, i0, j0 + 1] + a * (1 - b) * W[:, k, i0 + 1, j0] + a * b * W[:, k, i0 + 1, j0 + 1])
    ws = np.sqrt(bl(0) ** 2 + bl(1) ** 2)
    utc = pd.date_range(W0, periods=len(ws), freq='h')
    return pd.Series(ws, index=utc + pd.Timedelta(hours=8)).reindex(hidx).values


def flat_share(x, n=16):   # share of points inside constant runs >= 4 h (excluding zeros / NaN)
    y = x.values; same = np.r_[False, (y[1:] == y[:-1]) & np.isfinite(y[1:]) & (y[1:] != 0)]
    run = np.zeros(len(y), int)
    for k in range(1, len(y)): run[k] = run[k - 1] + 1 if same[k] else 0
    return float((run >= n).mean())


rows, curves, data = [], {}, {}
for _, fr in farms.iterrows():
    sid = int(fr.id); cap = fr.cap; rec = dict(id=sid, name=fr['name'], cap=cap, lat=fr.lat, lon=fr.lon, used=sid in USED)
    if not np.isfinite(cap) or cap <= 0: rec.update(status='exclude', why='缺装机容量'); rows.append(rec); continue
    if pd.isna(fr.lat): rec.update(status='exclude', why='缺坐标'); rows.append(rec); continue
    P = load_power(sid); cf = (P / cap).clip(-0.05, 1.3)
    ws = era5_wind(float(fr.lat), float(fr.lon))
    if REG == 'JX': rec['tower_avail'] = float(np.isfinite(tower_wind(int(fr.tower))).mean())
    if ws is None: ws = np.full(len(hidx), np.nan); outside = True
    else: outside = False
    ph = cf.rolling(3, center=True, min_periods=2).mean().reindex(hidx).values   # ERA5 = instantaneous -> +-15 min mean
    yrs = hidx.year.values; data[sid] = (yrs, ws, ph)
    flags, hwm = [], []
    hw_thr = np.nanpercentile(ws, 90) if np.isfinite(ws).sum() > 500 else np.nan
    for y in YEARS:
        sel = (cf.index.year == y) & (cf.index >= VALID0); avail = float(np.isfinite(cf[sel]).mean())
        p995 = float(np.nanpercentile(cf[sel], 99.5)) if avail > 0.05 else np.nan
        m = (yrs == y) & np.isfinite(ph) & np.isfinite(ws); r2 = np.nan; cur = np.full(len(BINS) - 1, np.nan)
        if m.sum() > 500:
            pr = IsotonicRegression(out_of_bounds='clip').fit(ws[m], ph[m]).predict(ws[m])
            r2 = float(1 - ((ph[m] - pr) ** 2).sum() / ((ph[m] - ph[m].mean()) ** 2).sum())
            for k in range(len(BINS) - 1):
                s = m & (ws >= BINS[k]) & (ws < BINS[k + 1])
                if s.sum() >= 20: cur[k] = np.nanmedian(ph[s])
            s = m & (ws >= hw_thr); hwm.append(float(np.nanmedian(ph[s])) if s.sum() >= 30 else np.nan)
        else: hwm.append(np.nan)
        curves[(sid, y)] = cur
        rec.update({f'avail_{y}': avail, f'p995_{y}': p995, f'isoR2_{y}': r2, f'flat_{y}': flat_share(cf[sel]), f'hwmed_{y}': hwm[-1]})
        if avail < 0.7: flags.append(f'{y}缺测{1 - avail:.0%}' if y in REQ else f'(注){y}缺测{1 - avail:.0%}')
        if np.isfinite(p995) and p995 > 1.15: flags.append(f'{y}超装机{p995:.2f}')
        if np.isfinite(r2) and r2 < 0.35: flags.append(f'{y}非S型R²={r2:.2f}')
        if rec[f'flat_{y}'] > 0.05: flags.append(f'{y}死值{rec[f"flat_{y}"]:.0%}')
    if outside: flags.append('不在气象裁剪区')
    top = slice(int(np.clip(np.floor(hw_thr) - 2, 4, 14)), int(np.clip(np.floor(hw_thr) + 4, 8, 20))) if np.isfinite(hw_thr) else slice(8, 14)
    ref = [np.nanmean(curves[(sid, y)][top]) if np.isfinite(curves[(sid, y)][top]).any() else np.nan for y in YEARS]
    okr = [x for x in ref if np.isfinite(x) and x > 0.05]
    if len(okr) >= 2 and max(okr) / min(okr) > 1.35: flags.append(f'曲线高段年际变化{max(okr) / min(okr):.2f}倍')
    okp = [rec[f'p995_{y}'] for y in YEARS if np.isfinite(rec[f'p995_{y}']) and rec[f'p995_{y}'] > 0.05]
    if len(okp) >= 2 and max(okp) / min(okp) > 1.35: flags.append(f'p99.5年际变化{max(okp) / min(okp):.2f}倍')
    rec['top_ratio'] = max(okr) / min(okr) if len(okr) >= 2 else np.nan; rec['p995_ratio'] = max(okp) / min(okp) if len(okp) >= 2 else np.nan
    r2s = [rec[f'isoR2_{y}'] for y in YEARS if np.isfinite(rec[f'isoR2_{y}']) and rec[f'avail_{y}'] >= 0.5]; rec['r2m'] = float(np.mean(r2s)) if r2s else np.nan
    okh = [x for x in hwm if np.isfinite(x) and x > 0.02]; rec['hw_ratio'] = min(okh) / max(okh) if len(okh) >= 2 else np.nan
    if np.isfinite(rec['hw_ratio']) and rec['hw_ratio'] < 0.82: flags.append('大风中位数年际比' + '/'.join(f'{x:.2f}' for x in hwm))
    q = cf[cf.index >= VALID0]; qa = q.notna().resample('QS').mean(); qp = q.resample('QS').quantile(0.99)[qa > 0.5]
    qp = qp[qp > 0.1]; rec['q99_ratio'] = float(qp.max() / qp.min()) if len(qp) >= 3 else np.nan
    if np.isfinite(rec['q99_ratio']) and rec['q99_ratio'] > 1.30: flags.append(f'季度上限{qp.min():.2f}-{qp.max():.2f}')
    hard = [f for f in flags if not f.startswith('(注)') and any(k in f for k in ('缺测', '死值', '超装机', '不在气象'))]
    rec['hard'] = '; '.join(hard)
    if USED:   # JL / FJ: soft rules are decided after the loop, relative to the already-used farms
        rec['why'] = '; '.join(flags); rec['status'] = 'exclude' if hard else 'tbd'; rows.append(rec)
    else:      # JX: absolute Fujian rules (incl. the manual high-wind ratio rule)
        hard += [f for f in flags if '大风中位数' in f or ('年际变化' in f and float(f.split('变化')[1].rstrip('倍')) > 1.6)]
        soft = [f for f in flags if not f.startswith('(注)') and f not in hard]
        rec['why'] = '; '.join(flags); rec['status'] = 'exclude' if hard else ('review' if soft else 'keep'); rows.append(rec)
    print(sid, rec['status'], rec['why'], flush=True)

M = pd.DataFrame(rows)
REF = {}
if USED:   # soft thresholds = the 10 % worst level among the already-used farms (a new farm should not be worse than most used farms)
    U = M[M.used]
    REF = dict(r2m=float(U.r2m.quantile(0.1)), hw_ratio=float(U.hw_ratio.quantile(0.1)), q99_ratio=float(U.q99_ratio.quantile(0.9)),
               top_ratio=float(U.top_ratio.quantile(0.9)), p995_ratio=float(U.p995_ratio.quantile(0.9)))
    for i in M.index[M.status == 'tbd']:
        x = M.loc[i]; v = []
        if not (x.r2m >= REF['r2m']): v.append(f'S型R²均值{x.r2m:.2f}<{REF["r2m"]:.2f}')
        if np.isfinite(x.hw_ratio) and x.hw_ratio < REF['hw_ratio']: v.append(f'大风中位数年际比{x.hw_ratio:.2f}<{REF["hw_ratio"]:.2f}')
        if np.isfinite(x.q99_ratio) and x.q99_ratio > REF['q99_ratio']: v.append(f'季度上限比{x.q99_ratio:.2f}>{REF["q99_ratio"]:.2f}')
        if np.isfinite(x.top_ratio) and x.top_ratio > REF['top_ratio']: v.append(f'曲线高段年际比{x.top_ratio:.2f}>{REF["top_ratio"]:.2f}')
        if np.isfinite(x.p995_ratio) and x.p995_ratio > REF['p995_ratio']: v.append(f'p99.5年际比{x.p995_ratio:.2f}>{REF["p995_ratio"]:.2f}')
        M.loc[i, 'status'] = 'keep' if not v else ('review' if len(v) == 1 else 'exclude'); M.loc[i, 'why'] = '; '.join(v)
    M.loc[M.status == 'exclude', 'why'] = [w if isinstance(w, str) and w else h for w, h in zip(M.loc[M.status == 'exclude', 'why'], M.loc[M.status == 'exclude', 'hard'])]
M.to_csv(f'{OUTD}/{r}_qc_metrics.csv', index=False)
J = dict(region=REG, years=list(YEARS), required_years=list(REQ), n_total=len(M), n_used=int(M.used.sum()), soft_thresholds_from_used=REF,
         rule='硬性排除：必需年份缺测>30%、死值>5%、p99.5>1.15、不在气象裁剪区；' + ('软性：以已选场站的 10%/90% 分位为门槛（S型R²均值、大风中位数年际比、季度上限比、曲线高段年际比、p99.5年际比），违反 0 项保留、1 项待定、≥2 项排除' if USED else '福建原绝对规则：年际变化>1.6倍或大风中位数年际比<0.82 排除，其他标记待定'))
for st in ('keep', 'review', 'exclude'):
    S = M[M.status == st]; J['n_' + st] = len(S)
    J[st] = {int(a): dict(name=str(n), cap=float(c), used=bool(u), why=str(w) if isinstance(w, str) else '') for a, n, c, u, w in zip(S.id, S['name'], S.cap, S.used, S.why)}
J['unused_keep'] = [int(a) for a in M[(M.status == 'keep') & (~M.used)].id]
J['used_not_keep'] = {int(a): str(w) for a, w in zip(M[(M.status != 'keep') & M.used].id, M[(M.status != 'keep') & M.used].why)}
json.dump(J, open(f'{OUTD}/{r}_selected.json', 'w'), ensure_ascii=False, indent=1)
print('keep', J['n_keep'], 'review', J['n_review'], 'exclude', J['n_exclude'], 'of', len(M), '| used', J['n_used'], 'unused keep', len(J['unused_keep']))

# ---------------------------------------------------------------- plots: title red = already used; [状态] tag colored by status
YC = ['#1f77b4', '#2ca02c', '#d62728']; SC = {'keep': '#000000', 'review': '#d08000', 'exclude': '#7f7f7f'}; LB = {'keep': '保留', 'review': '待定', 'exclude': '排除'}
ids = M.id.astype(int).tolist()


_fc = f'{OUTD}/{r}_final_candidates.json'   # strict new selection (if present): green bold titles
NEW = set(int(x) for x in json.load(open(_fc))['strict']['stations']) if os.path.exists(_fc) else set()


def title(ax, rec, extra=''):
    tag = LB[rec.status] + ('·已选' if rec.used else '') + ('·新选' if rec.id in NEW else '')
    col = 'r' if rec.used else ('#1a9641' if rec.id in NEW else SC[rec.status])
    ax.set_title(f'{rec.id} {rec["name"]} {rec.cap:.0f}MW [{tag}]{extra}', fontsize=10, color=col, fontweight='bold' if (rec.used or rec.id in NEW) else 'normal')


for pg in range(0, len(ids), 16):
    fig, axs = plt.subplots(4, 4, figsize=(18, 16)); axs = axs.ravel()
    for ax, sid in zip(axs, ids[pg:pg + 16]):
        rec = M[M.id == sid].iloc[0]
        if sid not in data: title(ax, rec); ax.text(0.1, 0.5, str(rec.why), transform=ax.transAxes); ax.axis('off'); continue
        yr, ws, ph = data[sid]
        for k, y in enumerate(YEARS):
            m = (yr == y) & np.isfinite(ph) & np.isfinite(ws)
            s = np.random.default_rng(0).choice(np.flatnonzero(m), min(3000, m.sum()), replace=False) if m.sum() else []
            ax.scatter(ws[s], ph[s], s=2, alpha=0.25, color=YC[k]); ax.plot(BINS[:-1] + 0.5, curves[(sid, y)], color=YC[k], lw=2, label=str(y))
        ax.set_xlim(0, 20); ax.set_ylim(-0.05, 1.25); ax.axhline(1, color='k', lw=0.5, ls='--'); title(ax, rec)
        if rec.status != 'keep': ax.text(0.3, 1.15, str(rec.why)[:70], fontsize=7, color=SC[rec.status] if rec.status == 'review' else '#555555')
        ax.set_xlabel(XLAB, fontsize=8); ax.set_ylabel('功率 / 装机', fontsize=8); ax.legend(fontsize=7, loc='lower right')
    for ax in axs[len(ids[pg:pg + 16]):]: ax.axis('off')
    fig.suptitle(f'{REG}：标题红色加粗 = 已选入当前实验的场站；绿色加粗 = 严格筛选后新选的留出场站；[保留/待定/排除] 为自动筛查结果', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f'{OUTD}/{r}_scatter_p{pg // 16 + 1}.png', dpi=80); plt.close(fig)
for pg in range(0, len(ids), 16):
    fig, axs = plt.subplots(4, 4, figsize=(18, 12)); axs = axs.ravel()
    for ax, sid in zip(axs, ids[pg:pg + 16]):
        rec = M[M.id == sid].iloc[0]
        if not np.isfinite(rec.cap) or rec.cap <= 0: title(ax, rec); ax.axis('off'); continue
        cf = load_power(sid) / rec.cap; mp = cf.resample('MS').quantile(0.99); av = cf.notna().resample('MS').mean()
        ax.plot(mp.index, mp.values, 'k.-', label='月 p99 / 装机'); ax.bar(av.index, av.values, width=20, alpha=0.25, label='可用率')
        ax.axhline(1, color='r', lw=0.5); ax.set_ylim(0, 1.4); title(ax, rec); ax.tick_params(labelsize=7)
    for ax in axs[len(ids[pg:pg + 16]):]: ax.axis('off')
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{OUTD}/{r}_capacity_p{pg // 16 + 1}.png', dpi=80); plt.close(fig)
print('plots done')
