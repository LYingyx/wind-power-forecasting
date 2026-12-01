"""Weather-input diagnosis per region (needs the datasets, i.e. the Pangu crop): how good and how smooth is the day-ahead weather input
in Jiangxi compared with Jilin / Fujian?  Daily 23:00 BJT samples of dataset2 (all days with complete input), hourly steps
(k = 4, 8, .., 96):
  skill   corr / bias / RMSE of the day-ahead u100_dec (Pangu decoded to 100 m, GBDT fit in the training years) against ERA5 100 m at
          the farm (test year and fit year separately; fit-year values are in-sample for the GBDT)
  regime  Pangu 925 hPa speed: std of the hourly change, lag-1 autocorrelation of the change, roughness = std(2nd diff) / std(1st diff)
          (as RESULTS section 19); daily-mean Pangu 925 speed by season
Groups as region_phys_diag.py. Output: <cf_proto>/phys_diag/nwp_{group}.json"""
import json, numpy as np, h5py, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from region_phys_diag import GROUPS, era_at, OD
DS = {'JL': '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/dataset2.npz',
      'FJ': '/shared_data_ssd3/liying/fujian_proto/output/proto/dataset2.npz',
      'JX': '/shared_data_ssd3/liying/cf_proto/jx/output/proto/dataset2.npz', 'JXREF': '/shared_data_ssd3/liying/cf_proto/jxref/output/proto/dataset2.npz'}
TEST = {'JL': 2024, 'FJ': 2024, 'JX': 2025, 'JXREF': 2025}


def run(g):
    G = GROUPS[g]; Z = np.load(DS[g]); fn = list(Z['feat_names']); cond = Z['cond']; org = Z['origin_unix']
    iu, i925 = fn.index('u100_dec'), fn.index('spd925')
    with h5py.File(G['h5'], 'r') as h: lat = h['stations/latitude'][:]; lon = h['stations/longitude'][:]
    W = np.concatenate([np.load(p, mmap_mode='r') for p in G['era']]); t0 = int(np.datetime64(G['t0'] + 'T00:00', 's').astype(np.int64)) - 8 * 3600
    kk = np.arange(4, 97, 4) - 1                                           # hourly steps (index of k = 4, 8, .., 96)
    vt = org[:, None] + (kk + 1)[None] * 900                               # valid time (UTC unix)
    hi = (vt - t0) // 3600; year = (org + 9 * 3600).astype('datetime64[s]').astype('datetime64[Y]').astype(int) + 1970
    mon = (org + 9 * 3600).astype('datetime64[s]').astype('datetime64[M]').astype(int) % 12 + 1
    out = []
    for f in G['farms']:
        e, _ = era_at(W, G['lat0'], G['lon0'], float(lat[f]), float(lon[f])); ok_h = (hi >= 0) & (hi < len(e))
        E = np.where(ok_h, e[np.clip(hi, 0, len(e) - 1)], np.nan); U = cond[:, f][:, kk, iu].astype(float); S9 = cond[:, f][:, kk, i925].astype(float)
        r = dict(id=f)
        for tag, ys in (('test', year == TEST[g]), ('fit', year < TEST[g])):
            m = ys[:, None] & np.isfinite(E) & np.isfinite(U); a, b = U[m], E[m]
            r[f'corr_{tag}'] = float(np.corrcoef(a, b)[0, 1]) if m.sum() > 500 else None
            r[f'bias_{tag}'] = float(np.mean(a - b)) if m.sum() > 500 else None; r[f'rmse_{tag}'] = float(np.sqrt(np.mean((a - b) ** 2))) if m.sum() > 500 else None
        okd = np.isfinite(S9).all(1); d1 = np.diff(S9[okd], axis=1); d2 = np.diff(S9[okd], 2, axis=1)
        r['d925_std'] = float(d1.std()); r['d925_acf1'] = float(np.corrcoef(d1[:, :-1].ravel(), d1[:, 1:].ravel())[0, 1]); r['roughness'] = float(d2.std() / d1.std())
        r['spd925_season'] = {s: float(np.nanmean(S9[np.isin(mon, v)])) for s, v in (('DJF', (12, 1, 2)), ('MAM', (3, 4, 5)), ('JJA', (6, 7, 8)), ('SON', (9, 10, 11)))}
        out.append(r)
    (OD / f'nwp_{g}.json').write_text(json.dumps(out, indent=1))
    med = lambda k: round(float(np.nanmedian([x[k] for x in out if x[k] is not None])), 3)
    print(g, {k: med(k) for k in ('corr_test', 'bias_test', 'rmse_test', 'corr_fit', 'd925_std', 'd925_acf1', 'roughness')}, flush=True)


if __name__ == '__main__':
    for g in (sys.argv[1:] or ['JL', 'FJ', 'JX', 'JXREF']): run(g)
