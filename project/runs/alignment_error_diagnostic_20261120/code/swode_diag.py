"""Scenario diagnostics for single-farm S-WODE variants (rolling training, seed 0, validation-chosen inflation).
Inputs (output/proto/swode): ens_f<farm>_<model>_s0.npy [days, 50, 96] (power), testobs_f<farm>.npy [days, 96], testdays_f<farm>.npy
Per model (farm-days common to all models):
  - CRPS_15min by lead block (0-3 h, 3-12 h, 12-24 h after 23:00 BJT), paired relative difference vs the reference with a
    day-block bootstrap 95% CI and farms won
  - PIT reliability: mean |bin frequency - 0.1| over 10 PIT bins (randomised ranks), 15-min values
  - 1-h ramps of hourly-mean power (|delta| > 0.15 of capacity-normalised power): observed vs scenario ramp frequency,
    Brier score of the ensemble ramp probability, Brier skill vs the observed test climatology
  - coefficient profiles and one-step standardized residuals copied from the result json files (if present)
usage: python3 swode_diag.py   -> output/proto/swode/diag_summary.json"""
import json, glob, re, os
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get('PROTO_OUT', '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output'))
R = OUT / 'proto/swode'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
MODELS = {'SW_roll_infl': 'SW_roll_infl', 'SW_k0_roll_infl': 'SW_k0_roll_infl', 'SW_bu_roll_infl': 'SW_bu_roll_infl',
          'SW_but_roll_infl': 'SW_but_roll_infl', 'SW_buH_roll_infl': 'SW_buH_roll_infl', 'SW_cH_roll_infl': 'SW_cH_roll_infl',
          'SW_M8_roll_infl': 'SW_M8_roll_infl', 'SW_latent_roll_infl': 'SW_latent_roll_infl', 'SW_e2e_roll_infl': 'SW_e2e_roll_infl',
          'SW_free_roll_infl': 'SW_free_roll_infl', 'WODE_cop_roll': 'WODE_cop_roll'}
REF = 'SW_roll_infl'
BLOCKS = {'0-3h': slice(0, 12), '3-12h': slice(12, 48), '12-24h': slice(48, 96)}
RAMP = 0.15


def fair_crps(ens, obs):
    M = ens.shape[1]; a = np.mean(np.abs(ens - obs[:, None]), 1); b = np.zeros_like(a)
    for i in range(M - 1): b += np.sum(np.abs(ens[:, i:i + 1] - ens[:, i + 1:]), 1)
    return a - b / (M * (M - 1))


def boot(A, B, days, farm, nb=2000, rng=np.random.default_rng(0)):
    """A, B per farm-day scores; relative difference of means, bootstrap over days (all farms of a day together)"""
    ud = np.unique(days); by = {d: np.flatnonzero(days == d) for d in ud}
    rel = lambda ix: (A[ix].mean() - B[ix].mean()) / B[ix].mean()
    bs = [rel(np.concatenate([by[d] for d in rng.choice(ud, len(ud))])) for _ in range(nb)]
    won = sum(A[farm == f].mean() < B[farm == f].mean() for f in np.unique(farm))
    return dict(rel_diff=float(rel(np.arange(len(A)))), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], farms_won=int(won))


rows = {m: {k: [] for k in list(BLOCKS) + ['all']} for m in MODELS}
pit = {m: [] for m in MODELS}; ramp = {m: dict(freq=[], brier=[]) for m in MODELS}
obs_ramp, keyd, keyf = [], [], []
rng = np.random.default_rng(1)
for f in FARMS:
    obs = np.load(R / f'testobs_f{f}.npy').astype(np.float64); days = np.load(R / f'testdays_f{f}.npy')
    ens = {}
    for m, fn in MODELS.items():
        p = R / f'ens_f{f}_{fn}_s0.npy'
        if p.exists(): ens[m] = np.load(p).astype(np.float64)
    if len(ens) < len(MODELS): print('farm', f, 'missing', sorted(set(MODELS) - set(ens)))
    full = np.isfinite(obs).all(1)
    oh = obs.reshape(-1, 24, 4).mean(-1); orp = np.abs(np.diff(oh, axis=1)) > RAMP          # [days, 23]
    obs_ramp.append(orp[full]); keyd.append(days[full]); keyf.append(np.full(int(full.sum()), f))
    for m, E in ens.items():
        c = fair_crps(E, np.nan_to_num(obs)); c[~np.isfinite(obs)] = np.nan
        for b, sl in BLOCKS.items(): rows[m][b].append(np.nanmean(c[full][:, sl], 1))
        rows[m]['all'].append(np.nanmean(c[full], 1))
        o = obs[full]; Ef = E[full]
        u = ((Ef < o[:, None]).sum(1) + rng.uniform(0, 1, o.shape) * ((Ef == o[:, None]).sum(1) + 1)) / (Ef.shape[1] + 1)
        pit[m].append(u.ravel())
        eh = Ef.reshape(*Ef.shape[:2], 24, 4).mean(-1); er = np.abs(np.diff(eh, axis=2)) > RAMP   # [days, M, 23]
        pr = er.mean(1); ramp[m]['freq'].append(er.mean((1, 2))); ramp[m]['brier'].append(((pr - orp[full]) ** 2).mean(1))

keyd, keyf = np.concatenate(keyd), np.concatenate(keyf); orp_all = np.concatenate(obs_ramp)
clim = orp_all.mean(); bs_clim = float(((clim - orp_all) ** 2).mean())
res = dict(n_farm_days=int(len(keyd)), ramp_threshold=RAMP, obs_ramp_freq=float(orp_all.mean()), brier_climatology=bs_clim, models={})
for m in MODELS:
    if len(rows[m]['all']) != len(FARMS): continue
    d = {}
    for b in list(BLOCKS) + ['all']:
        A = np.concatenate(rows[m][b]); d[f'CRPS_{b}'] = float(A.mean())
        if m != REF: d[f'vs_{REF}_{b}'] = boot(A, np.concatenate(rows[REF][b]), keyd, keyf)
    h = np.histogram(np.concatenate(pit[m]), bins=10, range=(0, 1))[0]; h = h / h.sum()
    d['PIT_hist'] = h.round(4).tolist(); d['PIT_reliability_dev'] = float(np.abs(h - 0.1).mean())
    d['ramp_freq_scen'] = float(np.concatenate(ramp[m]['freq']).mean())
    br = np.concatenate(ramp[m]['brier']); d['ramp_brier'] = float(br.mean()); d['ramp_BSS_vs_clim'] = float(1 - br.mean() / bs_clim)
    res['models'][m] = d

# coefficient profiles / one-step standardized residuals from the result files (seed 0, rolling)
prof = {}
for fp in glob.glob(str(R / 'result_f*_s0_roll*.json')):
    f = int(re.search(r'result_f(\d+)_s0', fp).group(1))
    for k, v in json.load(open(fp)).items():
        if isinstance(v, dict) and (v.get('coef_profile') or v.get('onestep_z')):
            prof.setdefault(k, {})[f] = dict(coef=v.get('coef_profile'), z=v.get('onestep_z'))
res['coef'] = {}
for k, fm in prof.items():
    out = {}
    cp = [x['coef'] for x in fm.values() if x['coef']]
    if cp:
        for key in ('kappa_by_lead_hour', 'diffusion_by_lead_hour', 'kappa_by_level', 'diffusion_by_level'):
            arr = np.array([[np.nan if a is None else a for a in c[key]] for c in cp], float)
            out[key] = np.nanmean(arr, 0).round(4).tolist()
        out['kappa_mean'] = float(np.mean([c['kappa_mean'] for c in cp]))
    zz = [x['z'] for x in fm.values() if x['z']]
    if zz:
        out['onestep_z'] = {q: float(np.mean([z[q] for z in zz])) for q in ('mean', 'std', 'frac_abs_gt2', 'frac_abs_gt3')}
    out['n_farms'] = len(fm); res['coef'][k] = out
(R / 'diag_summary.json').write_text(json.dumps(res, indent=1) + '\n')

print('farm-days', res['n_farm_days'], 'obs ramp freq', round(res['obs_ramp_freq'], 4), 'Brier clim', round(bs_clim, 4))
print(f"{'model':22s}" + ''.join(f'{c:>9s}' for c in ['all', '0-3h', '3-12h', '12-24h', 'PITdev', 'rampF', 'BSS']))
for m, d in sorted(res['models'].items(), key=lambda x: x[1]['CRPS_all']):
    print(f'{m:22s}' + ''.join(f"{d['CRPS_' + b]:9.4f}" for b in ['all', '0-3h', '3-12h', '12-24h'])
          + f"{d['PIT_reliability_dev']:9.4f}{d['ramp_freq_scen']:9.4f}{d['ramp_BSS_vs_clim']:9.3f}")
for m, d in res['models'].items():
    if m == REF: continue
    print(f'{m:22s} vs {REF}: ' + '  '.join(f"{b} {d[f'vs_{REF}_{b}']['rel_diff'] * 100:+.2f}% [{d[f'vs_{REF}_{b}']['ci95'][0] * 100:+.2f},"
                                             f"{d[f'vs_{REF}_{b}']['ci95'][1] * 100:+.2f}] {d[f'vs_{REF}_{b}']['farms_won']}/18"
                                             for b in list(BLOCKS) + ['all']))
for k, v in sorted(res['coef'].items()):
    print(k, {a: (b if not isinstance(b, list) else [round(x, 3) for x in b[::4]]) for a, b in v.items()})
