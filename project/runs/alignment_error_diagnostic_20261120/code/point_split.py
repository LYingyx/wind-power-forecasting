"""point accuracy split into whole-hour points and intra-hour points; native path vs linear interpolation of the model's own
whole-hour values ('O-style'); ensemble median for MAE, mean for RMSE; seeds 0-4, 18 eval farms, origin = observed power"""
import numpy as np
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
F = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
M = {'SDE_full': 'J_SW_cdeaU_roll_esw_nt', 'SDE_no_slow': 'J_SW_cdea_roll_esw_nt', 'WODE(MSE)+cop': 'J_WODE_cop_roll_esw',
     'HET': 'J_HET_roll_esw', 'QR': 'J_QR_roll_esw'}
k = np.arange(1, 97); hr = (k % 4 == 0); intra = ~hr
def interp_self(P):   # P [N, 96] at k=1..96 ; whole-hour points k=4,8,..,96 plus origin value at k=0 (use P[:,0]-? -> use observed u0 not available) ;
    Q = np.concatenate([P[:, :1] * np.nan, P], 1)   # placeholder for k=0
    return Q
for name, tag in M.items():
    acc = {x: [] for x in ('MAE_all', 'MAE_hour', 'MAE_intra', 'MAE_intra_selfinterp', 'RMSE_all', 'RMSE_hour', 'RMSE_intra')}
    for s in range(5):
        for f in F:
            try: E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float64)
            except FileNotFoundError: continue
            o = np.load(f'{R}testobs_f{f}.npy').astype(np.float64); md = np.median(E, 1); mn = E.mean(1); ok = np.isfinite(o)
            e1 = np.abs(md - o); e2 = (mn - o) ** 2
            acc['MAE_all'].append(np.nanmean(np.where(ok, e1, np.nan))); acc['RMSE_all'].append(np.sqrt(np.nanmean(np.where(ok, e2, np.nan))))
            acc['MAE_hour'].append(np.nanmean(np.where(ok, e1, np.nan)[:, hr])); acc['MAE_intra'].append(np.nanmean(np.where(ok, e1, np.nan)[:, intra]))
            acc['RMSE_hour'].append(np.sqrt(np.nanmean(np.where(ok, e2, np.nan)[:, hr]))); acc['RMSE_intra'].append(np.sqrt(np.nanmean(np.where(ok, e2, np.nan)[:, intra])))
            # self-interpolation within hours 1..23 (needs both end points inside the horizon: k=4j..4j+4, j>=1)
            si = md.copy()
            for j in range(1, 24):
                a, b = md[:, 4 * j - 1], md[:, 4 * j + 3]      # values at k=4j and k=4j+4 (0-based index k-1)
                for i in (1, 2, 3): si[:, 4 * j + i - 1] = (1 - i / 4) * a + i / 4 * b
            m2 = ok.copy(); m2[:, :4] = False; m2[:, hr] = False
            acc['MAE_intra_selfinterp'].append((np.nanmean(np.abs(si - o)[m2]), np.nanmean(np.abs(md - o)[m2])))
    if not acc['MAE_all']: continue
    si = np.array(acc.pop('MAE_intra_selfinterp')).mean(0)
    print(f'{name:14s} ' + ' '.join(f'{x} {np.mean(v):.5f}' for x, v in acc.items()) + f' | intra(h>=1): native {si[1]:.5f} vs self-linear {si[0]:.5f}')
