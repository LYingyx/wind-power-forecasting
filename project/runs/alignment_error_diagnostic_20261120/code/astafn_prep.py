"""Build the ASTAFN input files (official repo format, data_provider/load_dataset.py) from the Jilin wind-farm data.
Same sample days and split as dataset2 (train 2022-2023 / val 2024 odd months / test 2024 even months, 1-day gaps),
farms 40, 47, 51 excluded (capacity expansion) -> N = 53.
Official format (per split npz):
  obs_his [S, L, N, C]   station observations, history     (C = in_dim = 4, target channel 0)
  obs_fut [S, L, N, C]   station observations, future      (only channel 0 is used as the label)
  era_his [S, L, lat, lon, C]  ERA5 grid, history
  pan_fut [S, L, lat, lon, C]  Pangu grid, forecast horizon
  index_<split>.npz['obs_his']  time marks (unused by ASTAFN)
  obs_lat_lon.npy [N, 2], era_lat_lon.npy / pan_lat_lon.npy [lat, lon, 2], sensor_graph/adj_mat.pkl
Mapping to our data (L = 96 x 15 min both for history and horizon, as ASTAFN requires seq_len == pre_len):
  station channels: [power CF, ERA5 u10, ERA5 v10, ERA5 t2m at the farm]  (no station met observations exist; ERA5
                     at the farm stands in for them)
  grid channels    : [10 m wind speed, u10, v10, t2m]  (ERA5 history; Pangu daily-protocol forecast, issue 00 UTC D-1)
  hourly fields are linearly interpolated to 15 min.
Labels: obs_fut[...,0] = power; farm-days that fail our cleaning (NaN / outage / curtailment / frozen) are NaN.
History power NaN -> 0 (the official pipeline expects imputed inputs). Missing ERA5 hours are filled by linear
interpolation in time.
Output: output/astafn/JILIN/"""
import pickle
import numpy as np
from common import *

T2 = 1735689600
EXCL = [40, 47, 51]

if __name__ == '__main__':
    O = OUT / 'astafn' / 'JILIN'; (O / 'sensor_graph').mkdir(parents=True, exist_ok=True)
    Z = np.load(OUT / 'proto/dataset2.npz'); MK = np.load(OUT / 'proto/sample_masks2.npz')
    y, hist, split, org = Z['y'], Z['hist'], Z['split'], Z['origin_unix']
    day_ok = np.isfinite(Z['cond'][:, 0]).all((1, 2))              # Pangu available for the day
    keep = MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist']
    slat, slon, _ = stations(); S_all = len(slat)
    farms = [s for s in range(S_all) if s not in EXCL]; N = len(farms)
    # hourly ERA5 (u10, v10, t2m) 2022-2024 on the 24x25 crop
    n2 = (T2 - T0) // 3600; n1 = (T1 - T0) // 3600
    era, eidx, _ = load_era5()
    EH = np.full((n2, 3, 24, 25), np.nan, np.float32)
    ok = np.flatnonzero(eidx >= 0)
    for i in range(0, len(ok), 2000):
        b = ok[i:i + 2000]; EH[b] = np.asarray(era[eidx[b]])[:, [CI['u10'], CI['v10'], CI['t2m']]]
    EH[n1:] = np.load(OUT / 'era5_sfc_2024.npy')
    bad = np.isnan(EH[:, 0, 0, 0]); print('ERA5 nan hours', int(bad.sum()), '-> linear interpolation in time', flush=True)
    good = np.flatnonzero(~bad); EHf = EH.reshape(n2, -1)
    for j in np.flatnonzero(bad):                      # fill missing hours from nearest valid hours (linear in time)
        r = np.searchsorted(good, j); lo_, hi_ = good[max(r - 1, 0)], good[min(r, len(good) - 1)]
        w = 0.0 if hi_ == lo_ else (j - lo_) / (hi_ - lo_); EHf[j] = (1 - w) * EHf[lo_] + w * EHf[hi_]
    assert not np.isnan(EH).any()
    def grid4(x):   # [..., 3, lat, lon] -> [..., lat, lon, 4] with wind speed first
        ws = np.sqrt(x[..., 0, :, :] ** 2 + x[..., 1, :, :] ** 2)
        return np.stack([ws, x[..., 0, :, :], x[..., 1, :, :], x[..., 2, :, :]], -1)
    raw, issue, lead = load_pangu()
    table = np.full((int((issue.max() - (T0 - 86400)) // 86400) + 2, 46), -1, np.int64)
    okf = issue >= T0 - 86400
    table[(issue[okf] - (T0 - 86400)) // 86400, lead[okf]] = np.flatnonzero(okf)
    sr, sc = frac_index(slat[farms], slon[farms])
    K = 96
    out = {}
    for nm, sp in [('train', 0), ('val', 1), ('test', 2)]:
        d = np.flatnonzero((split == sp) & day_ok)
        Sn = len(d)
        obs_his = np.zeros((Sn, K, N, 4), np.float32); obs_fut = np.zeros((Sn, K, N, 4), np.float32)
        era_his = np.zeros((Sn, K, 24, 25, 4), np.float32); pan_fut = np.zeros((Sn, K, 24, 25, 4), np.float32)
        for i, di in enumerate(d):
            t0 = int(org[di]); k0 = (t0 - T0) // 900
            # history 15-min times t0-95*15min .. t0 ; ERA5 hourly -> 15 min
            q = k0 - np.arange(K - 1, -1, -1); hf = q // 4; fr = (q % 4) / 4.0
            e15 = (1 - fr)[:, None, None, None] * EH[hf] + fr[:, None, None, None] * EH[np.minimum(hf + 1, n2 - 1)]
            era_his[i] = grid4(e15)
            st = bilinear(e15.reshape(K, 3, 24, 25), np.broadcast_to(sr, (K, N)), np.broadcast_to(sc, (K, N)))[0] if False else \
                np.stack([bilinear(e15[:, c], np.broadcast_to(sr, (K, N)), np.broadcast_to(sc, (K, N)))[0] for c in range(3)], -1)
            obs_his[i, :, :, 0] = np.nan_to_num(hist[di][farms].T, nan=0.0); obs_his[i, :, :, 1:] = st
            # horizon: Pangu issue 00 UTC D-1, targets t0 + 15 min * (1..96)
            iss = ((t0 - 15 * 3600) // 86400) * 86400; dd = (iss - (T0 - 86400)) // 86400
            tq = k0 + np.arange(1, K + 1); hfl = tq // 4; frq = (tq % 4) / 4.0
            ld0 = (T0 + hfl * 3600 - iss) // 3600
            f0 = table[dd, ld0]; f1 = table[dd, ld0 + 1]
            assert (f0 >= 0).all() and (f1 >= 0).all(), (nm, di)
            ch = [CI['u10'], CI['v10'], CI['t2m']]
            p0 = np.asarray(raw[f0])[:, ch]; p1 = np.asarray(raw[f1])[:, ch]
            pan_fut[i] = grid4((1 - frq)[:, None, None, None] * p0 + frq[:, None, None, None] * p1)
            lab = y[di][farms].T.copy(); lab[:, ~keep[di][farms]] = np.nan
            obs_fut[i, :, :, 0] = lab
        np.savez(O / f'{nm}.npz', obs_his=obs_his, obs_fut=obs_fut, era_his=era_his, pan_fut=pan_fut)
        np.savez(O / f'index_{nm}.npz', obs_his=np.zeros((Sn, K, 5), np.float32))
        out[nm] = dict(days=d, origin_unix=org[d], keep=keep[d][:, farms])
        print(nm, Sn, 'labelled farm-days', int(out[nm]['keep'].sum()), flush=True)
    np.save(O / 'obs_lat_lon.npy', np.stack([slat[farms], slon[farms]], 1))
    gl = np.stack(np.meshgrid(LAT, LON, indexing='ij'), -1).astype(float)
    np.save(O / 'era_lat_lon.npy', gl); np.save(O / 'pan_lat_lon.npy', gl)
    # DCRNN-style Gaussian-kernel adjacency (as in the official datasets)
    la, lo = slat[farms], slon[farms]
    dist = np.hypot((la[:, None] - la[None]) * 111.2, (lo[:, None] - lo[None]) * 111.2 * np.cos(np.deg2rad(44.5)))
    sig = dist[np.triu_indices(N, 1)].std(); A = np.exp(-(dist / sig) ** 2); A[A < 0.1] = 0
    pickle.dump(([str(f) for f in farms], {str(f): i for i, f in enumerate(farms)}, A.astype(np.float32)), open(O / 'sensor_graph/adj_mat.pkl', 'wb'))
    np.savez(O / 'meta.npz', farms=np.array(farms), **{f'{k}_{nm}': v for nm, dct in out.items() for k, v in dct.items()})
    print('done N', N, 'adj density', float((A > 0).mean()))
