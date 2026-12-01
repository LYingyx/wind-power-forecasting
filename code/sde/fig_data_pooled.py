"""Farm-pooled statistics for the paper (all 55 evaluated farms of the two regional datasets treated as one population of
single-farm forecasting tasks). Output: output_summary/fig_data_pooled.json
- main: per model, farm-averaged CRPS / MAE / RMSE (seeds 0-4, odd months), farms on which our CRPS is lower, IS80 / ACE
  (farm-weighted from cover_multi_*_main_odd.json)
- baselines: CRPS difference to our model per seed (seeds 0-4 + second set where available), two-level bootstrap CI (seeds x farms)
- gauss20: 20-seed comparison with the Gaussian-copula model on the evaluation and development periods
- ablations: evaluation period (and development period), all available seeds, two-level bootstrap CI
- lead: hourly CRPS pooled over all farms (seeds 0-4)
- cover: farm-weighted coverage per nominal level"""
import json, os, numpy as np
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
FJD = '/shared_data_ssd3/liying/fujian_proto/'
ODD = {'JL': [B + 'output_odd/proto/swode/'], 'FJ': [FJD + 'output_odd/proto/swode/']}
EVEN = {'JL': [B + 'output/proto/swode/', B + 'output_odd/proto/swode/check_even/'], 'FJ': [FJD + 'output/proto/swode/', FJD + 'output_odd/proto/swode/check_even/']}
FARMS = {'JL': [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46], 'FJ': list(range(37))}
FL = [(r, f) for r in ('JL', 'FJ') for f in FARMS[r]]; NF = len(FL)
S1 = [0, 1, 2, 3, 4]; S2 = [271164688, 621370680, 1581198921, 1772121561, 1842263487]
S3 = [1413330150, 1500712865, 1619356827, 764270274, 1557696571, 1516448081, 1050366149, 209650720, 867708627, 404949457]
MOD = {'Ours': 'nt_J_SW_cdea_car', 'Gaussian+copula': 'J_HET', 'QR+copula': 'J_QR', 'WODE+copula': 'J_WODE_cop',
       'Det. CDE+noise': 'nt_J_CDEdet_cop', 'GRU (15 min)+noise': 'nt_J_GRUlin_cop', 'GRU (hourly)+noise': 'nt_J_GRUhr_cop',
       'Transformer+noise': 'nt_J_TS_Transformer_cop', 'TCN+noise': 'nt_J_TS_TCN_cop', 'TiDE+noise': 'nt_J_TS_TiDE_cop',
       'TFT+noise': 'nt_J_TS_TFT_cop', 'N-BEATSx+noise': 'nt_J_TS_NBEATSx_cop', 'TimeXer+noise': 'nt_J_TS_TimeXer_cop',
       'DLinear+noise': 'nt_J_TS_DLinear_cop', 'Residual diffusion': 'J_CDIF', 'DeepAR': 'J_DARc'}
COVK = {'Ours': 'CAR', 'Gaussian+copula': 'HET', 'QR+copula': 'QR', 'WODE+copula': 'WODE_cop', 'Det. CDE+noise': 'CDEdet',
        'GRU (15 min)+noise': 'GRUlin', 'GRU (hourly)+noise': 'GRUhr', 'Transformer+noise': 'Transformer', 'TCN+noise': 'TCN',
        'Residual diffusion': 'CDIF', 'DeepAR': 'DARc'}
ABL = {'State-independent drift': 'nt_J_SW_cde_car_Fnu', 'Without diffusion term': 'nt_J_SW_cdea_car_nb',
       'Without autonomous term': 'nt_J_SW_cde_car', 'Without weather forcing term': 'nt_J_SW_cdea_car_noF',
       'Single drift network': 'nt_J_SW_sg_car', 'Spline weather path': 'nt_J_SW_cdea_car_spl',
       'Constant diffusion shape': 'nt_J_SW_cdea_car_cs', 'Without CAR(2) perturbation': 'nt_J_SW_cdea'}
LEAD = {'Ours': 'J_SW_cdea_car_roll_esw_nt', 'Gaussian+copula': 'J_HET_roll_esw', 'QR+copula': 'J_QR_roll_esw',
        'Det. CDE+noise': 'J_CDEdet_cop_roll_esw_nt', 'Transformer+noise': 'J_TS_Transformer_cop_roll_esw_nt', 'Residual diffusion': 'J_CDIF_roll_esw'}
KEYS = ['CRPS_15min', 'MAE_median', 'RMSE_mean']
rng = np.random.default_rng(5)


def load(dirs, f, s, t):
    for d in dirs:
        p = d + f'result_f{f}_s{s}_roll_esw_{t}.json'
        if os.path.exists(p):
            r = next(iter(json.load(open(p)).values())); return [r[k] for k in KEYS]
    return [np.nan] * 3


def arr(period, t, seeds):   # [seed, farm, key]
    D = ODD if period == 'odd' else EVEN
    return np.array([[load(D[r], f, s, t) for r, f in FL] for s in seeds])


def boot(a, r):   # a, r [seed, farm] -> rel, ci
    ok = ~np.isnan(a).any(1) & ~np.isnan(r).any(1); a, r = a[ok], r[ok]; ns = len(a)
    st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / r[np.ix_(si, fi)].mean() - 1)
    bs = [st(rng.integers(0, ns, ns), rng.integers(0, NF, NF)) for _ in range(2000)]
    return dict(n_seeds=int(ns), rel=float(st(np.arange(ns), np.arange(NF))), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                per_seed=(100 * (a.mean(1) / r.mean(1) - 1)).tolist())


out = {'n_farms': NF}
cov = {r: json.load(open(B + f'output_summary/cover_multi_{r}_main_odd.json'))['models'] for r in ('JL', 'FJ')}
wt = {r: len(FARMS[r]) / NF for r in FARMS}
ours = arr('odd', MOD['Ours'], S1)
main = {}
for m, t in MOD.items():
    a = arr('odd', t, S1)
    if np.isnan(a).any(): print('missing', m); continue
    row = {k: float(a[..., i].mean()) for i, k in enumerate(KEYS)}
    row['farms_ours_better'] = int((ours[..., 0].mean(0) < a[..., 0].mean(0)).sum())
    row['impr'] = {k: float(100 * (1 - ours[..., i].mean() / a[..., i].mean())) for i, k in enumerate(KEYS)}
    if m in COVK and all(COVK[m] in cov[r] for r in cov):
        for k in ('IS80', 'ACE'): row[k] = float(sum(wt[r] * cov[r][COVK[m]][k] for r in cov))
        row['cover'] = [float(sum(wt[r] * cov[r][COVK[m]][f'cov{int(l * 100)}'] for r in cov)) for l in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]
    main[m] = row; print(m, {k: round(v, 5) for k, v in row.items() if isinstance(v, float)}, row['farms_ours_better'], {k: round(v, 2) for k, v in row['impr'].items()}, flush=True)
out['main'] = main
ours12 = arr('odd', MOD['Ours'], S1 + S2)[..., 0]
out['baselines'] = {m: boot(arr('odd', t, S1 + S2)[..., 0], ours12) for m, t in MOD.items() if m != 'Ours'}
out['seed_crps'] = {m: arr('odd', t, S1 + S2)[..., 0].mean(1).tolist() for m, t in MOD.items()}
S20 = S1 + S2 + S3
out['gauss20'] = {p: boot(arr(p, MOD['Gaussian+copula'], S20)[..., 0], arr(p, MOD['Ours'], S20)[..., 0]) for p in ('odd', 'even')}
print('gauss20', {p: (round(v['rel'], 2), [round(x, 2) for x in v['ci']]) for p, v in out['gauss20'].items()}, flush=True)
out['ablations'] = {}
for m, t in ABL.items():
    out['ablations'][m] = {p: boot(arr(p, t, S20)[..., 0], arr(p, MOD['Ours'], S20)[..., 0]) for p in ('odd', 'even')}
    print(m, {p: (v['n_seeds'], round(v['rel'], 2), [round(x, 2) for x in v['ci']]) for p, v in out['ablations'][m].items()}, flush=True)


def fcrps_t(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape(1, M, 1)
    return a - ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))


lead = {}
for m, et in LEAD.items():
    acc = np.zeros(96); cnt = np.zeros(96)
    for r, f in FL:
        d = ODD[r][0]
        for s in S1:
            pe = d + f'ens_f{f}_{et}_s{s}.npy'
            if not os.path.exists(pe): continue
            E = np.load(pe).astype(np.float32); o = np.load(d + f'testobs_f{f}.npy').astype(np.float32); ok = np.isfinite(o)
            c = fcrps_t(E, np.nan_to_num(o)); c[~ok] = 0; acc += c.sum(0); cnt += ok.sum(0)
    lead[m] = (acc / np.maximum(cnt, 1)).reshape(24, 4).mean(1).tolist(); print('lead', m, flush=True)
out['lead'] = lead
o = np.array(lead['Ours'])
out['lead_rel'] = {m: {'h0_3': float(100 * (np.mean(v[:3]) / o[:3].mean() - 1)), 'h3_24': float(100 * (np.mean(v[3:]) / o[3:].mean() - 1)),
                       'h12_24': float(100 * (np.mean(v[12:]) / o[12:].mean() - 1))} for m, v in lead.items() if m != 'Ours'}
print('lead_rel', {m: {k: round(x, 1) for k, x in v.items()} for m, v in out['lead_rel'].items()})
json.dump(out, open(B + 'output_summary/fig_data_pooled.json', 'w'))
print('POOLED_DONE', flush=True)
