"""Fujian power file with the same layout as data/jilin_56farm_pad8.h5 (what common.py / proto_data2.py / data_quality2.py /
roll_data.py read): power/timestamp_unix (UTC unix of 15-min stamps, first = 2022-01-01 00:00 Beijing = 2021-12-31 16:00 UTC),
power/station_mw [T, S] (NaN where missing), stations/{capacity_mw, latitude, longitude, id, name}.
Farms: the 37 stations selected in fujian_qc/fujian_final_stations.json (order = ascending station id).
Source CSVs are Beijing time, MW. Fujian records start in Aug 2022 (earlier stamps stay NaN).
Also writes the ERA5 100 m files data_quality2.py expects: OUT/era5_100m.npy (2022-2023) and OUT/era5_100m_2024.npy."""
import json, numpy as np, pandas as pd, h5py
from pathlib import Path
B = '/shared_data_hdd1/All_Datasets/重大天气过程（寒潮、台风、覆冰）'
ROOT = Path('/shared_data_ssd3/liying/fujian_proto'); OUT = ROOT / 'output'; OUT.mkdir(parents=True, exist_ok=True)
SEL = json.load(open('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/fujian_qc/fujian_final_stations.json'))['stations']
ids = sorted(SEL); info = pd.read_excel(B + '/2022-2024-FuJian/福建信息表.xlsx').set_index('站点编号').loc[ids]
idx = pd.date_range('2022-01-01 00:00', '2024-12-31 23:45', freq='15min')            # Beijing
ts = ((idx - pd.Timedelta(hours=8)) - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1)
mw = np.full((len(idx), len(ids)), np.nan, np.float32)
for k, sid in enumerate(ids):
    parts = []
    for p in (f'{B}/2022-2024-FuJian/2022-2023-FuJian/{sid}.csv', f'{B}/2024年重大天气过程标签/2024-FuJianWindPower/2024年实际功率csv/{sid}.csv'):
        d = pd.read_csv(p); d['Time'] = pd.to_datetime(d['Time']); parts.append(d)
    s = pd.concat(parts).drop_duplicates('Time', keep='last').set_index('Time')['Power'].reindex(idx).astype(float)
    mw[:, k] = s.values
with h5py.File(ROOT / 'fujian_37farm.h5', 'w') as f:
    f['power/timestamp_unix'] = np.asarray(ts, np.int64); f['power/station_mw'] = mw
    f['stations/capacity_mw'] = info['装机容量(MW)'].values.astype(np.float64)
    f['stations/latitude'] = info['场站位置纬度'].values.astype(np.float64); f['stations/longitude'] = info['场站位置经度'].values.astype(np.float64)
    f['stations/id'] = np.array(ids, np.int64); f['stations/name'] = np.array([n.encode('utf-8') for n in info['站点名称']])
w = np.load('/shared_data_ssd3/liying/fujian_pangu_daily_20261127/era5_100m_2022_2024.npy', mmap_mode='r')
np.save(OUT / 'era5_100m.npy', np.asarray(w[:17520])); np.save(OUT / 'era5_100m_2024.npy', np.asarray(w[17520:]))
print('farms', len(ids), 'T', len(idx), 'valid share', float(np.isfinite(mw).mean()), 'first stamp UTC', pd.to_datetime(ts[0], unit='s'))
