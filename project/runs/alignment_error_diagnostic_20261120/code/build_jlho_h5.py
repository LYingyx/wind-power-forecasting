"""Power file for the 15 Jilin held-out farms (strict QC 2026-11-28, region_qc/jl/jl_final_candidates.json['strict']) with the layout of
data/jilin_56farm_pad8.h5 (power/timestamp_unix UTC of 15-min stamps from 2022-01-01 00:00 Beijing, power/station_mw [T, S] NaN where
missing, stations/{capacity_mw, latitude, longitude, id, name}). Source CSVs: Beijing time, MW (2022-2023 file + 2024 file).
Sanity check: the same reader applied to 3 already-used farms reproduces their series in jilin_56farm_pad8.h5.
Also links the Jilin ERA5 100 m files into the JLHO output dir (data_quality2.py / proto_data2.py read them from OUT)."""
import json, os, numpy as np, pandas as pd, h5py
from pathlib import Path
B = '/shared_data_hdd1/All_Datasets/重大天气过程（寒潮、台风、覆冰）'
RUN = Path('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120')
PAD8 = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/data/jilin_56farm_pad8.h5'
ROOT = Path('/shared_data_ssd3/liying/cf_proto'); OUT = ROOT / 'jlho/output'; (OUT / 'proto').mkdir(parents=True, exist_ok=True)
ids = sorted(int(x) for x in json.load(open(RUN / 'output/region_qc/jl/jl_final_candidates.json'))['strict']['stations'])
assert len(ids) == 15, ids
info = pd.read_excel(B + '/2022-2024-JiLin/吉林信息表.xlsx').set_index('站点编号')
idx = pd.date_range('2022-01-01 00:00', '2024-12-31 23:45', freq='15min')
ts = np.asarray(((idx - pd.Timedelta(hours=8)) - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1), np.int64)


def read_csv(p):
    for enc in ('utf-8', 'gbk'):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: continue


def load(sid):
    parts = []
    for p in (f'{B}/2022-2024-JiLin/2022-2023-Jilin/{sid}.csv', f'{B}/2024年重大天气过程标签/2024-JiLinWindPower/{sid}.csv'):
        if os.path.exists(p):
            d = read_csv(p); d = d.rename(columns={d.columns[0]: 'Time'}); d['Time'] = pd.to_datetime(d['Time']); parts.append(d[['Time', 'Power']])
    return pd.concat(parts).drop_duplicates('Time', keep='last').set_index('Time')['Power'].astype(float).sort_index().reindex(idx).values


with h5py.File(PAD8, 'r') as f:
    t8 = f['power/timestamp_unix'][:]; mw8 = f['power/station_mw']; id8 = [int(x) for x in f['stations/id'][:]]
    for j in (0, 10, 30):
        x = load(id8[j]); y = mw8[:, j]; pos = np.searchsorted(ts, t8); okp = (pos < len(ts)) & (ts[np.minimum(pos, len(ts) - 1)] == t8)
        a, b = x[pos[okp]], y[okp]; m = np.isfinite(a) & np.isfinite(b)
        print('check used farm', id8[j], 'n', int(m.sum()), 'max|diff|', float(np.abs(a[m] - b[m]).max()) if m.any() else None, flush=True)
mw = np.stack([load(s) for s in ids], 1).astype(np.float32)
sub = info.loc[ids]
with h5py.File(ROOT / 'jilin_ho15.h5', 'w') as f:
    f['power/timestamp_unix'] = ts; f['power/station_mw'] = mw
    f['stations/capacity_mw'] = sub['装机容量(MW)'].values.astype(np.float64)
    f['stations/latitude'] = sub['场站位置纬度'].values.astype(np.float64); f['stations/longitude'] = sub['场站位置经度'].values.astype(np.float64)
    f['stations/id'] = np.array(ids, np.int64); f['stations/name'] = np.array([str(n).encode('utf-8') for n in sub['站点名称']])
for fn in ('era5_100m.npy', 'era5_100m_2024.npy'):
    if not (OUT / fn).exists(): os.symlink(RUN / 'output' / fn, OUT / fn)
yr = idx.year.values
print('farms', len(ids), 'valid share by year', {y: round(float(np.isfinite(mw[yr == y]).mean()), 3) for y in (2022, 2023, 2024)})
