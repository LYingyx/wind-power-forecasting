"""Power file for the 29 moderate-quality Jiangxi wind farms (region_qc/jx/jx_moderate.json, 2026-11-30) with the layout of
data/jilin_56farm_pad8.h5: power/timestamp_unix (UTC of the 15-min stamps, from 2024-01-01 00:00 Beijing), power/station_mw [T, S]
(NaN where missing), stations/{capacity_mw, latitude, longitude, id, name}.
Source: 5-min CSVs (Beijing time, MW), 2024 and 2025 files; 15-min value = the instantaneous 5-min record AT the 15-min stamp
(:00 / :15 / :30 / :45; no averaging, user instruction 2026-11-30). Capacity from the 2025 ledger.
Also links the Jiangxi ERA5 100 m crop into the output dir.
Output: /shared_data_ssd3/liying/cf_proto/jx/jiangxi_moderate29.h5
JX_SET=reference: the 8 regional reference farms (region_qc/jx/jx_reference.json) -> /shared_data_ssd3/liying/cf_proto/jxref/jiangxi_ref8.h5"""
import json, os, numpy as np, pandas as pd, h5py
from pathlib import Path
JXD = '/shared_data_hdd1/All_Datasets/JX新能源场站气象和功率'
RUN = Path('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120')
REF = os.environ.get('JX_SET') == 'reference'
ROOT = Path('/shared_data_ssd3/liying/cf_proto/' + ('jxref' if REF else 'jx')); (ROOT / 'output/proto').mkdir(parents=True, exist_ok=True)
sel = json.load(open(RUN / ('output/region_qc/jx/jx_reference.json' if REF else 'output/region_qc/jx/jx_moderate.json')))['farms']
H5 = 'jiangxi_ref8.h5' if REF else 'jiangxi_moderate29.h5'
idx = pd.date_range('2024-01-01 00:00', '2025-12-31 23:45', freq='15min')
ts = np.asarray(((idx - pd.Timedelta(hours=8)) - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1), np.int64)


def read_csv(p):
    for enc in ('utf-8', 'gbk'):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: continue
    return pd.read_csv(p, encoding='latin1')


def load(sid):
    parts = []
    for p in (f'{JXD}/2024年风电场气象观测和功率/power/24年实际功率按照场站划分/{sid}.csv', f'{JXD}/2025年风电场气象观测和功率/25年实际功率按照场站划分/{sid}.csv'):
        if os.path.exists(p):
            d = read_csv(p); d = d.rename(columns={d.columns[0]: 'Time'}); d['Time'] = pd.to_datetime(d['Time']); parts.append(d[['Time', 'Power']])
    d = pd.concat(parts).drop_duplicates('Time', keep='last').set_index('Time')['Power'].astype(float).sort_index()
    d = d[~d.index.duplicated(keep='last')]
    return d.reindex(idx).values                                   # instantaneous value at the 15-min stamp


mw = np.stack([load(f['id']) for f in sel], 1).astype(np.float32)
cap = np.array([f['cap'] for f in sel], np.float32)
with h5py.File(ROOT / H5, 'w') as h:
    h['power/timestamp_unix'] = ts; h['power/station_mw'] = mw
    h['stations/capacity_mw'] = cap; h['stations/latitude'] = np.array([f['lat'] for f in sel], np.float32)
    h['stations/longitude'] = np.array([f['lon'] for f in sel], np.float32)
    h['stations/id'] = np.array([int(f['id']) for f in sel], np.int64); h['stations/name'] = np.array([str(f['id']) for f in sel], 'S')
cf = mw / cap
for y in (2024, 2025):
    m = idx.year == y; print(y, 'valid share', round(float(np.isfinite(cf[m]).mean()), 3), 'mean cf', round(float(np.nanmean(cf[m])), 3),
                            'p99.5 cf', round(float(np.nanpercentile(cf[m], 99.5)), 3))
e = ROOT / 'output/era5_100m_2024_2025.npy'
if not e.exists(): os.symlink('/shared_data_ssd3/liying/jiangxi_qc/era5_100m_2024_2025.npy', e)
print('saved', mw.shape)
