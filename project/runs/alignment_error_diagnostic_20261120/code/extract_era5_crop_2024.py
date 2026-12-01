"""Extract ERA5 2024 hourly fields on the 24x25 Jilin crop with the SAME 14 channels / order / guards as the 2022-2023 crop
(era5_privileged_diagnostic_20261101_v1/output/era5_crop.npy): msl, u10, v10, t2m (surface_new daily files) and z, q, t, u, v at
1000 / 925 hPa (hourly pressure-level files). Read-only on the source GRIB (size / mtime checked before and after).
Source: /shared_data_hdd1/All_Datasets/ERA5. Output: output/era5_crop_2024.npy [8784, 14, 24, 25], era5_crop_2024_valid_unix.npy,
era5_crop_2024_done.npy (bool), era5_crop_2024_READY.json. Restartable (skips hours already done)."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import eccodes as ec, numpy as np

SOURCE = Path('/shared_data_hdd1/All_Datasets/ERA5')
PROJECT = Path('/shared_data_ssd2/liying/wind_cluster_project_20261018/project')
OUT = PROJECT / 'runs/alignment_error_diagnostic_20261120/output'
STATIC = PROJECT / 'data/operational_bundle_v1/cache/static'
LAT, LON = np.load(STATIC / 'weather_latitude.npy'), np.load(STATIC / 'weather_longitude.npy')
SURFACE = [('mean_sea_level_pressure', 'msl', 151), ('10m_u_component_of_wind', '10u', 165), ('10m_v_component_of_wind', '10v', 166),
           ('2m_temperature', '2t', 167)]
PRESSURE = [(n, lev, p) for n, p in [('z', 129), ('q', 133), ('t', 130), ('u', 131), ('v', 132)] for lev in [1000, 925]]
T0 = 1704067200; N = 8784   # 2024-01-01 00 UTC, leap year


def utc(t): return datetime.fromtimestamp(int(t), timezone.utc)


def crop(g):
    assert ec.codes_get(g, 'Ni') == 1440 and ec.codes_get(g, 'Nj') == 721 and ec.codes_get(g, 'gridType') == 'regular_ll'
    lat0 = ec.codes_get(g, 'latitudeOfFirstGridPointInDegrees'); lon0 = ec.codes_get(g, 'longitudeOfFirstGridPointInDegrees')
    assert lat0 == 90 and ec.codes_get(g, 'iDirectionIncrementInDegrees') == 0.25
    rows = np.rint((lat0 - LAT) / 0.25).astype(int); cols = np.rint((LON - lon0) % 360 / 0.25).astype(int)
    idx = (rows[:, None] * 1440 + cols).ravel().astype('i4')
    v = np.asarray(ec.codes_get_double_elements(g, 'values', idx.tolist()), dtype='f4').reshape(24, 25); assert np.isfinite(v).all()
    return v


def scan(path, want):
    """GRIB1 header scan: offsets of messages whose (param, level-type, level) is wanted; other messages skipped with seek"""
    res = []
    with path.open('rb') as f:
        size = os.fstat(f.fileno()).st_size; off = 0
        while off < size:
            f.seek(off); head = f.read(128); j = head.find(b'GRIB')
            if j < 0: break
            off += j; head = head[j:]; assert head[7] == 1
            length = int.from_bytes(head[4:7], 'big'); pds = head[8:]
            if want(pds[8], pds[9], int.from_bytes(pds[10:12], 'big')): res.append(off)
            off += length
    return res


def pressure_hour(i):
    t = T0 + i * 3600; dt = utc(t); path = SOURCE / '2024' / f'{dt:%Y-%m-%dT%H}:00:00.grib'; st = path.stat()
    out = np.full((10, 24, 25), np.nan, 'f4'); look = {(n, lev): c for c, (n, lev, p) in enumerate(PRESSURE)}
    offs = scan(path, lambda p, k, lev: p in (129, 130, 131, 132, 133) and k == 100 and lev in (1000, 925)); assert len(offs) == 10, (path, len(offs))
    with path.open('rb') as f:
        for o in offs:
            f.seek(o); g = ec.codes_grib_new_from_file(f)
            try:
                assert ec.codes_get(g, 'validityDate') == int(dt.strftime('%Y%m%d')) and ec.codes_get(g, 'validityTime') == dt.hour * 100
                out[look[(ec.codes_get(g, 'shortName'), ec.codes_get(g, 'level'))]] = crop(g)
            finally: ec.codes_release(g)
    assert (st.st_size, st.st_mtime_ns) == (path.stat().st_size, path.stat().st_mtime_ns) and np.isfinite(out).all()
    return i, out


def surface_day(d):
    t0 = T0 + d * 86400; day = utc(t0); out = np.full((24, 4, 24, 25), np.nan, 'f4')
    for c, (dirn, name, pid) in enumerate(SURFACE):
        path = SOURCE / 'surface_new' / dirn / '2024' / f'{day:%Y-%m-%d}.grib'; st = path.stat(); seen = set()
        with path.open('rb') as f:
            for o in scan(path, lambda p, k, lev: p == pid):
                f.seek(o); g = ec.codes_grib_new_from_file(f)
                try:
                    vd, vt = ec.codes_get(g, 'validityDate'), ec.codes_get(g, 'validityTime')
                    tt = int(datetime.strptime(f'{vd:08d}{vt:04d}', '%Y%m%d%H%M').replace(tzinfo=timezone.utc).timestamp())
                    h = (tt - t0) // 3600
                    if 0 <= h < 24: out[h, c] = crop(g); seen.add(h)
                finally: ec.codes_release(g)
        assert seen == set(range(24)), (path, sorted(seen)); assert (st.st_size, st.st_mtime_ns) == (path.stat().st_size, path.stat().st_mtime_ns)
    return d, out


if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    fA, fD = OUT / 'era5_crop_2024.npy', OUT / 'era5_crop_2024_done.npy'
    A = np.lib.format.open_memmap(fA, mode='r+' if fA.exists() else 'w+', dtype='f4', shape=(N, 14, 24, 25))
    done = np.load(fD) if fD.exists() else np.zeros((2, N), bool)   # [surface, pressure]
    np.save(OUT / 'era5_crop_2024_valid_unix.npy', T0 + np.arange(N) * 3600); t00 = time.time()
    with ProcessPoolExecutor(W) as ex:
        days = [d for d in range(N // 24) if not done[0, d * 24:(d + 1) * 24].all()]
        for k, (d, out) in enumerate(ex.map(surface_day, days)):
            A[d * 24:(d + 1) * 24, :4] = out; done[0, d * 24:(d + 1) * 24] = True
            if k % 30 == 0: A.flush(); np.save(fD, done); print('surface day', d, round(time.time() - t00), flush=True)
        A.flush(); np.save(fD, done)
        hrs = [i for i in range(N) if not done[1, i]]
        for k, (i, out) in enumerate(ex.map(pressure_hour, hrs, chunksize=4)):
            A[i, 4:] = out; done[1, i] = True
            if k % 200 == 0: A.flush(); np.save(fD, done); print('pressure hour', i, round(time.time() - t00), flush=True)
    A.flush(); np.save(fD, done)
    json.dump(dict(done=bool(done.all()), n=N, channels=['msl', 'u10', 'v10', 't2m'] + [f'{n}{l}' for n, l, _ in PRESSURE],
                   source=str(SOURCE), sec=round(time.time() - t00)), open(OUT / 'era5_crop_2024_READY.json', 'w'))
    print('DONE', bool(done.all()), round(time.time() - t00), flush=True)
