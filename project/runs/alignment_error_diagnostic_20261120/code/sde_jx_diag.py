"""How does the frozen farm-agnostic Jilin SDE (J_SW_cdea_car, FCODE=none META=1, pooled Jilin curve) behave in Jiangxi, and is its
error explained by the physical diagnosis (region_phys_diag.py)?  Input: allday_{JX,JXREF}_s{S}_srcjlnonem.npz (every 2024-2025 day,
no cleaning) + the sample masks; scored on clean days (test-protocol masks) of 2024 (reference / fit year) and 2025 (test year).
Per farm: CRPS, CRPS / mean cf, bias = mean(y - ens mean), 80 % coverage, spread-skill (RMSE of mean / mean member std); bias and
coverage per 3-h Beijing block and per season; correlations across farms with the equivalent speed-up s, the night/day s ratio,
the tower / ERA5 ratio and the elevation; within-farm correlation of the diurnal bias profile with the diurnal s profile.
GPU (torch) for the ensemble scores. Output: <cf_proto>/phys_diag/sde_jx_s{S}.json"""
import os, sys, json, numpy as np, torch
from pathlib import Path
C = Path('/shared_data_ssd3/liying/cf_proto'); S = os.environ.get('SEED', '0'); DEV = 'cuda'
if os.environ.get('REQUIRE_GPU') == '1' and not torch.cuda.is_available(): sys.exit('no GPU')
SEAS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


def scores(E, Y, OK):
    Ms = E.shape[1]; Xs = E.sort(1).values; w = (2 * torch.arange(1, Ms + 1, device=DEV) - Ms - 1).float()[None, :, None]
    crps = (E - Y[:, None]).abs().mean(1) - (w * Xs).sum(1) / Ms ** 2
    m = E.mean(1); lo, hi = Xs[:, int(0.1 * Ms)], Xs[:, int(np.ceil(0.9 * Ms)) - 1]
    cov = ((Y >= lo - 1e-6) & (Y <= hi + 1e-6)).float()
    f = lambda z: torch.where(OK, z, torch.nan).cpu().numpy()
    return dict(crps=f(crps), err=f(Y - m), cov=f(cov), var=f(E.var(1)))


out = {}
for grp, sub in (('JX', 'jx_jl'), ('JXREF', 'jxref_jl')):
    P = C / sub / 'output/proto'; A = np.load(P / f'allday/allday_{grp}_s{S}_srcjlnonem.npz'); MK = np.load(P / 'sample_masks2.npz')
    farm, row, org = A['farm'], A['row'], A['origin']; y = A['y'].astype(np.float32)
    keep = (MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist'])[row, farm]
    tgt = (org + 9 * 3600).astype('datetime64[s]'); year = tgt.astype('datetime64[Y]').astype(int) + 1970; mon = tgt.astype('datetime64[M]').astype(int) % 12 + 1
    hod = (np.arange(1, 97)[None] * 0.25 + 23) % 24                       # Beijing hour of each step (origin 23:00)
    E = torch.from_numpy(A['ens']).to(DEV).float(); Y = torch.from_numpy(np.nan_to_num(y)).to(DEV); OK = torch.from_numpy(np.isfinite(y)).to(DEV)
    sc = scores(E, Y, OK); del E
    ph = {r['id']: r for r in json.load(open(C / f'phys_diag/{grp}.json'))}
    import h5py
    with h5py.File(C / sub.replace('_jl', '') / ('jiangxi_moderate29.h5' if grp == 'JX' else 'jiangxi_ref8.h5'), 'r') as h: ids = h['stations/id'][:]
    res = {}
    for yr_ in (2024, 2025):
        per = []
        for f in np.unique(farm):
            sel = (farm == f) & keep & (year == yr_)
            if sel.sum() < 30: continue
            e, c, cv, vr = sc['err'][sel], sc['crps'][sel], sc['cov'][sel], sc['var'][sel]; yy = y[sel]
            r = dict(id=int(ids[f]), n_days=int(sel.sum()), crps=float(np.nanmean(c)), mean_cf=float(np.nanmean(yy)), bias=float(np.nanmean(e)),
                     cov80=float(np.nanmean(cv)), spread_skill=float(np.sqrt(np.nanmean(e ** 2)) / np.sqrt(np.nanmean(vr))))
            r['crps_rel'] = r['crps'] / r['mean_cf']
            blk = (hod // 3).astype(int)
            r['bias_blk'] = [float(np.nanmean(e[:, blk[0] == k])) for k in range(8)]
            r['cov_blk'] = [float(np.nanmean(cv[:, blk[0] == k])) for k in range(8)]
            r['bias_season'] = {k: float(np.nanmean(e[np.isin(mon[sel], v)])) if np.isin(mon[sel], v).sum() >= 10 else None for k, v in SEAS.items()}
            p = ph.get(r['id'], {})
            for k in ('s', 'night_over_day', 'tower80_over_era5', 'elev_m', 'dir_aniso', 'low_at_wind', 'own_curve_R2'): r[k] = p.get(k)
            sb = np.array(p.get('s_blk', [np.nan] * 8), float); bb = np.array(r['bias_blk'])
            ok = np.isfinite(sb) & np.isfinite(bb); r['diurnal_corr_bias_s'] = float(np.corrcoef(sb[ok], bb[ok])[0, 1]) if ok.sum() >= 6 else None
            per.append(r)
        agg = {k: float(np.nanmean([r[k] for r in per])) for k in ('crps', 'crps_rel', 'mean_cf', 'bias', 'cov80', 'spread_skill')}
        cor = {}
        for k in ('s', 'night_over_day', 'tower80_over_era5', 'elev_m', 'own_curve_R2'):
            xs = np.array([r[k] if r[k] is not None else np.nan for r in per], float)
            for t in ('bias', 'crps_rel', 'cov80'):
                ts = np.array([r[t] for r in per]); ok = np.isfinite(xs) & np.isfinite(ts)
                if ok.sum() >= 6:
                    from scipy.stats import spearmanr
                    cor[f'{t}~{k}'] = round(float(spearmanr(xs[ok], ts[ok])[0]), 3)
        dc = [r['diurnal_corr_bias_s'] for r in per if r['diurnal_corr_bias_s'] is not None]
        res[yr_] = dict(n_farms=len(per), mean=agg, spearman=cor, diurnal_corr_median=float(np.median(dc)) if dc else None,
                        bias_blk_mean=np.nanmean([r['bias_blk'] for r in per], 0).tolist(), cov_blk_mean=np.nanmean([r['cov_blk'] for r in per], 0).tolist(), farms=per)
        print(grp, yr_, 'farms', len(per), {k: round(v, 4) for k, v in agg.items()}, 'diurnal corr', res[yr_]['diurnal_corr_median'], flush=True)
        print('   spearman', cor, flush=True)
    out[grp] = res
(C / f'phys_diag/sde_jx_s{S}.json').write_text(json.dumps(out, indent=1))
