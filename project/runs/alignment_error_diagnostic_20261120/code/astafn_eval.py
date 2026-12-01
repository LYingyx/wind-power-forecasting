"""Evaluate ASTAFN test predictions on exactly the cleaned test farm-days of the v2 protocol (5549 farm-days, 53 farms).
A deterministic forecast's CRPS equals its MAE, so MAE is comparable with the probabilistic models' CRPS_15min.
Reference: decoupled Pangu power-curve value (dataset2 feature gpow_dec) and our v2 models (summary_v2.json).
usage: python astafn_eval.py <tag> [<tag> ...]"""
import json, sys
import numpy as np
from common import *

if __name__ == '__main__':
    O = OUT / 'astafn' / 'JILIN'
    meta = np.load(O / 'meta.npz'); farms = meta['farms']; days = meta['days_test']
    lab = np.load(O / 'test.npz')['obs_fut'][..., 0]                       # [S, L, N], NaN = not evaluated
    Z = np.load(OUT / 'proto/dataset2.npz')
    gp = Z['cond'][days][:, farms][..., 11].transpose(0, 2, 1)             # [S, L, N]
    m = np.isfinite(lab)
    res = {'n_farm_days': int(np.isfinite(lab).all(1).sum()), 'models': {}}
    def score(P):
        e = (P - lab)[m]
        pf = {int(f): dict(RMSE=float(np.sqrt(np.nanmean(((P - lab)[:, :, j]) ** 2))), MAE=float(np.nanmean(np.abs(P - lab)[:, :, j])))
              for j, f in enumerate(farms)}
        hm = P.reshape(P.shape[0], 24, 4, -1).mean(2); hl = lab.reshape(lab.shape[0], 24, 4, -1).mean(2)
        return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE_equals_CRPS=float(np.mean(np.abs(e))),
                    MAE_hourly=float(np.nanmean(np.abs(hm - hl))), bias=float(np.mean(e)),
                    std_15min_increment=float(np.nanstd(np.diff(P, axis=1)[np.isfinite(np.diff(lab, axis=1))])),
                    obs_std_15min_increment=float(np.nanstd(np.diff(lab, axis=1))), per_farm=pf)
    res['models']['pangu_decoupled_powercurve'] = score(gp)
    for tag in sys.argv[1:]:
        P = np.load(O.parent / 'save' / f'test_pred_{tag}.npy')
        res['models'][f'ASTAFN_{tag}'] = score(P)
    ref = json.load(open(OUT / 'proto/summary_v2.json'))['models']
    res['our_v2_models'] = {k: dict(RMSE_mean=v['RMSE_mean'], MAE_median=v['MAE_median'], CRPS_15min=v['CRPS_15min'], CRPS_hourly=v['CRPS_hourly'])
                            for k, v in ref.items() if k in ('GH_cop', 'QR_cop', 'DAR_c1_p0.3', 'DAR_c1_p0.3_ms_infl')}
    save_json('astafn/eval_summary.json', res)
    print('farm-days', res['n_farm_days'])
    for k, v in res['models'].items():
        print(f"{k:32s} RMSE {v['RMSE']:.4f}  MAE(=CRPS) {v['MAE_equals_CRPS']:.4f}  MAE_hourly {v['MAE_hourly']:.4f}  bias {v['bias']:+.4f}  inc_std {v['std_15min_increment']:.3f}/{v['obs_std_15min_increment']:.3f}")
    for k, v in res['our_v2_models'].items():
        print(f"{k:32s} RMSE {v['RMSE_mean']:.4f}  MAE(median) {v['MAE_median']:.4f}  CRPS15 {v['CRPS_15min']:.4f}  CRPS1h {v['CRPS_hourly']:.4f}")
