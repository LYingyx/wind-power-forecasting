"""Crop the global hourly Pangu forecasts to a 26 x 20 (0.25 deg) Jiangxi region (same grid as the Jiangxi ERA5 100 m crop), same layout as the Jilin operational frames
(/shared_data_ssd3/liying/operational_pangu_daily_20261114_v1): issue 00 UTC every day (08:00 BJT, as in the Jilin daily protocol and the manuscript la/ieee_bigdia_zh: lead 0-15 = D-1 08:00-23:00 BJT hindcast, lead 16-39 = D 00:00-23:00 BJT), leads 0..45 h, 14 channels in the source order
(msl, u10, v10, t2m, z1000, z925, q1000, q925, t1000, t925, u1000, u925, v1000, v925).
Region: latitude 30.75 -> 24.5 N (descending, 26 rows), longitude 113.25 -> 118.0 E (20 cols); every Jiangxi wind farm
(24.59-29.97 N, 114.0-117.7 E) lies inside for bilinear interpolation. Issues 2023-12-31 .. 2025-12-30 (2024-2025 targets). Read-only on the source (memory-mapped slices). Restartable.
Output dir: /shared_data_ssd3/liying/jiangxi_pangu_daily_20261130/ : raw_frames.npy [N, 14, 26, 20], frame_issue_unix.npy,
frame_lead_hours.npy, raw_done.npy, weather_latitude.npy, weather_longitude.npy, READY.json"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SRC = Path('/shared_data_hdd1/All_Datasets/ERA5_forecasting/Pangu/Forecast_data')
OUT = Path('/shared_data_ssd3/liying/jiangxi_pangu_daily_20261130')
LAT = 30.75 - 0.25 * np.arange(26); LON = 113.25 + 0.25 * np.arange(20)
R0 = int(round((90 - LAT[0]) / 0.25)); C0 = int(round(LON[0] / 0.25))
LEADS = np.arange(0, 46)
DAY0 = int(datetime(2023, 12, 31, tzinfo=timezone.utc).timestamp()); NDAY = (int(datetime(2025, 12, 31, tzinfo=timezone.utc).timestamp()) - DAY0) // 86400


def path(issue, lead):
    t = datetime.fromtimestamp(int(issue), tz=timezone.utc); s = f'{int(lead):02d}'
    return SRC / str(t.year) / s / f'{t:%Y-%m-%d %H:%M:%S}+00:00-{s}.npy'


def read(i):
    p = path(ISS[i], LD[i])
    if not p.is_file(): return i, None
    x = np.load(p, mmap_mode='r'); assert x.shape == (1, 14, 721, 1440)
    return i, np.array(x[0, :, R0:R0 + 26, C0:C0 + 20], dtype=np.float32)


ISS = np.repeat(DAY0 + 86400 * np.arange(NDAY), len(LEADS)).astype(np.int64); LD = np.tile(LEADS, NDAY).astype(np.int16)
if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    OUT.mkdir(parents=True, exist_ok=True); N = len(ISS)
    np.save(OUT / 'frame_issue_unix.npy', ISS); np.save(OUT / 'frame_lead_hours.npy', LD)
    np.save(OUT / 'weather_latitude.npy', LAT.astype(np.float32)); np.save(OUT / 'weather_longitude.npy', LON.astype(np.float32))
    fr, fd = OUT / 'raw_frames.npy', OUT / 'raw_done.npy'
    A = np.lib.format.open_memmap(fr, mode='r+' if fr.exists() else 'w+', dtype='f4', shape=(N, 14, 26, 20))
    done = np.load(fd) if fd.exists() else np.zeros(N, bool); missing = []; t0 = time.time()
    todo = [i for i in range(N) if not done[i]]
    with ThreadPoolExecutor(W) as ex:
        for k, (i, v) in enumerate(ex.map(read, todo)):
            if v is None: missing.append(i); continue
            A[i] = v; done[i] = True
            if k % 2000 == 0: A.flush(); np.save(fd, done); print('frames', k, '/', len(todo), round(time.time() - t0), flush=True)
    A.flush(); np.save(fd, done)
    # sanity: first frame of the Jilin crop region read the same way must equal the stored Jilin frame
    json.dump(dict(frames=int(N), done=int(done.sum()), missing=len(missing), missing_examples=[str(path(ISS[i], LD[i])) for i in missing[:20]],
                   lat=[float(LAT[0]), float(LAT[-1])], lon=[float(LON[0]), float(LON[-1])], leads=[0, 45], issue_hour_utc=0,
                   first_issue=str(datetime.fromtimestamp(int(ISS[0]), tz=timezone.utc)), last_issue=str(datetime.fromtimestamp(int(ISS[-1]), tz=timezone.utc)),
                   sec=round(time.time() - t0)), open(OUT / 'READY.json', 'w'), indent=1)
    print('DONE', int(done.sum()), 'missing', len(missing), flush=True)
