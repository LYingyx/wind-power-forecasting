"""Extract ERA5 2024 hourly 10 m u, 10 m v, 2 m temperature on the 24x25 Jilin crop (for the ASTAFN replication,
which needs the same surface variables for ERA5 history grids as for the Pangu forecast grids). Read-only on source GRIB.
Output: output/era5_sfc_2024.npy [8784, 3, 24, 25] (u10, v10, t2m)."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np, eccodes as ec
from common import ERA5_SURF, OUT, save_json
from extract_era5_100m import ROWS, COLS

VARS = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature']


def read_day(day):
    out = np.full((24, len(VARS), 24, 25), np.nan, np.float32)
    for k, var in enumerate(VARS):
        with open(ERA5_SURF / var / f'{day:%Y}' / f'{day:%Y-%m-%d}.grib', 'rb') as f:
            while True:
                g = ec.codes_grib_new_from_file(f)
                if g is None: break
                try:
                    assert ec.codes_get(g, 'Ni') == 1440 and ec.codes_get(g, 'Nj') == 721
                    assert int(ec.codes_get(g, 'dataDate')) == int(f'{day:%Y%m%d}')
                    h = int(ec.codes_get(g, 'dataTime')) // 100
                    out[h, k] = ec.codes_get_values(g).reshape(721, 1440)[ROWS, COLS]
                finally:
                    ec.codes_release(g)
    return day, out


if __name__ == '__main__':
    a = datetime(2024, 1, 1, tzinfo=timezone.utc); n = 366 * 24
    arr = np.lib.format.open_memmap(OUT / 'era5_sfc_2024.npy', mode='w+', dtype=np.float32, shape=(n, len(VARS), 24, 25))
    with ProcessPoolExecutor(24) as pool:
        for day, block in pool.map(read_day, [a + timedelta(days=i) for i in range(366)]):
            i = (int(day.timestamp()) - int(a.timestamp())) // 3600; arr[i:i + 24] = block
    arr.flush()
    save_json('era5_sfc_2024_READY.json', dict(vars=VARS, nan_hours=int(np.isnan(arr[:, 0, 0, 0]).sum())))
    print('done', int(np.isnan(arr[:, 0, 0, 0]).sum()))
