"""ERA5 100 m u/v, hourly 2022-2024, on the 24 x 25 Fujian crop (lat 28.25 -> 22.5 N, lon 115.0 -> 121.0 E), same reader as the
Jilin extraction (extract_era5_100m.py). Read-only on the source GRIB. Used only for data-quality screening (wind-power scatter).
Output: /shared_data_ssd3/liying/fujian_pangu_daily_20261127/era5_100m_2022_2024.npy [hours, 2, 24, 25], hour 0 = 2022-01-01 00 UTC"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json, numpy as np, eccodes as ec

SURF = Path('/shared_data_hdd1/All_Datasets/ERA5/surface_new'); OUT = Path('/shared_data_ssd3/liying/fujian_pangu_daily_20261127')
ROWS = slice(int(round((90 - 28.25) / .25)), int(round((90 - 22.5) / .25)) + 1); COLS = slice(int(round(115.0 / .25)), int(round(121.0 / .25)) + 1)
A = datetime(2022, 1, 1, tzinfo=timezone.utc); B = datetime(2025, 1, 1, tzinfo=timezone.utc); N = int((B - A).total_seconds()) // 3600


def read_day(day):
    out = np.full((24, 2, 24, 25), np.nan, np.float32)
    for k, var in enumerate(['100m_u_component_of_wind', '100m_v_component_of_wind']):
        with open(SURF / var / f'{day:%Y}' / f'{day:%Y-%m-%d}.grib', 'rb') as f:
            while True:
                g = ec.codes_grib_new_from_file(f)
                if g is None: break
                try:
                    assert ec.codes_get(g, 'Ni') == 1440 and ec.codes_get(g, 'Nj') == 721 and ec.codes_get(g, 'latitudeOfFirstGridPointInDegrees') == 90.0
                    if int(ec.codes_get(g, 'dataDate')) != int(f'{day:%Y%m%d}'): continue
                    out[int(ec.codes_get(g, 'dataTime')) // 100, k] = ec.codes_get_values(g).reshape(721, 1440)[ROWS, COLS]
                finally: ec.codes_release(g)
    return day, out


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(OUT / 'era5_100m_2022_2024.npy', mode='w+', dtype=np.float32, shape=(N, 2, 24, 25))
    with ProcessPoolExecutor(16) as pool:
        for day, block in pool.map(read_day, [A + timedelta(days=i) for i in range(N // 24)]):
            i = int((day - A).total_seconds()) // 3600; arr[i:i + 24] = block
    arr.flush(); json.dump(dict(hours=N, nan_hours=int(np.isnan(arr[:, 0, 0, 0]).sum())), open(OUT / 'era5_100m_READY.json', 'w'))
    print('done', int(np.isnan(arr[:, 0, 0, 0]).sum()))
