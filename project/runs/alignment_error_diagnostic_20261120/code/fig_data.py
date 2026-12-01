"""Data for the paper figures (no training). Output: output_summary/fig_data.json
- baselines: per-seed farm-mean CRPS on the odd-month test, relative difference vs our model (CAR) per seed (paired),
  pooled over the seeds available for both (seeds 0-4 + second set), two-level bootstrap CI (seeds x farms)
- ablations (test period): same, over all seeds available per ablation (nb: 0-4 + third set; noU: all 20; others: 0-4)
- lead time: CRPS per hour of the forecast day (seeds 0-4, odd months) for our model and main baselines, from the ensembles
- examples: ensemble quantiles of our model and Transformer + copula for one Jilin farm, seed 0, on the day of median and of
  90th-percentile CRPS of our model (chosen by rule, not by eye)
- coverage and multi-scale results are copied from cover_multi_*_odd.json, pool20c.json, pool20nb.json"""
import json, os, numpy as np
B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
ODD = {'JL': B + 'output_odd/proto/swode/', 'FJ': '/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode/'}
FARMS = {'JL': [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46], 'FJ': list(range(37))}
S1 = [0, 1, 2, 3, 4]; S2 = [271164688, 621370680, 1581198921, 1772121561, 1842263487]
S3 = [1413330150, 1500712865, 1619356827, 764270274, 1557696571, 1516448081, 1050366149, 209650720, 867708627, 404949457]
# name -> (result-file tag, ensemble tag)
MOD = {'Ours': ('nt_J_SW_cdea_car', 'J_SW_cdea_car_roll_esw_nt'),
       'Gaussian+copula': ('J_HET', 'J_HET_roll_esw'), 'QR+copula': ('J_QR', 'J_QR_roll_esw'), 'WODE+copula': ('J_WODE_cop', 'J_WODE_cop_roll_esw'),
       'Det. CDE+noise': ('nt_J_CDEdet_cop', 'J_CDEdet_cop_roll_esw_nt'), 'GRU (15 min)+noise': ('nt_J_GRUlin_cop', None),
       'GRU (hourly)+noise': ('nt_J_GRUhr_cop', None), 'Transformer+noise': ('nt_J_TS_Transformer_cop', 'J_TS_Transformer_cop_roll_esw_nt'),
       'TCN+noise': ('nt_J_TS_TCN_cop', None), 'TiDE+noise': ('nt_J_TS_TiDE_cop', None), 'TFT+noise': ('nt_J_TS_TFT_cop', None),
       'N-BEATSx+noise': ('nt_J_TS_NBEATSx_cop', None), 'TimeXer+noise': ('nt_J_TS_TimeXer_cop', None), 'DLinear+noise': ('nt_J_TS_DLinear_cop', None),
       'Residual diffusion': ('J_CDIF', 'J_CDIF_roll_esw'), 'DeepAR': ('J_DARc', None)}
ABL = {'Drift independent of power state': 'nt_J_SW_cde_car_Fnu', 'No short-time diffusion': 'nt_J_SW_cdea_car_nb',
       'No autonomous term': 'nt_J_SW_cde_car', 'No weather-driven term': 'nt_J_SW_cdea_car_noF', 'Single drift network': 'nt_J_SW_sg_car',
       'Spline weather path': 'nt_J_SW_cdea_car_spl', 'Constant diffusion shape': 'nt_J_SW_cdea_car_cs', 'No slow offset': 'nt_J_SW_cdea'}
LEAD = ['Ours', 'Gaussian+copula', 'QR+copula', 'Det. CDE+noise', 'Transformer+noise', 'Residual diffusion']
rng = np.random.default_rng(3)


def crps_file(reg, f, s, t):
    p = ODD[reg] + f'result_f{f}_s{s}_roll_esw_{t}.json'
    return next(iter(json.load(open(p)).values()))['CRPS_15min'] if os.path.exists(p) else np.nan


def per_seed(reg, t, seeds):
    A = np.array([[crps_file(reg, f, s, t) for f in FARMS[reg]] for s in seeds]); ok = ~np.isnan(A).any(1)
    return A, ok


def compare(reg, t, seeds):
    A, oka = per_seed(reg, t, seeds); R, okr = per_seed(reg, MOD['Ours'][0], seeds); ok = oka & okr
    a, r = A[ok], R[ok]; ns, nf = a.shape
    if ns == 0: return None
    st = lambda si, fi: 100 * (a[np.ix_(si, fi)].mean() / r[np.ix_(si, fi)].mean() - 1)
    bs = [st(rng.integers(0, ns, ns), rng.integers(0, nf, nf)) for _ in range(2000)] if ns > 1 else [st([0], rng.integers(0, nf, nf)) for _ in range(2000)]
    ps = 100 * (a.mean(1) / r.mean(1) - 1)
    return dict(n_seeds=int(ns), rel=float(st(np.arange(ns), np.arange(nf))), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                per_seed=ps.tolist(), crps=float(a.mean()), crps_ours=float(r.mean()), crps_per_seed=a.mean(1).tolist())


def fcrps_t(E, o):   # E [N, M, T], o [N, T] -> per (N, T)
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape(1, M, 1)
    return a - ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))


out = {'baselines': {}, 'ablations': {}, 'lead': {}, 'examples': {}, 'seed_crps': {}}
for reg in ('JL', 'FJ'):
    out['baselines'][reg] = {m: compare(reg, t, S1 + S2) for m, (t, _) in MOD.items() if m != 'Ours'}
    out['seed_crps'][reg] = {m: per_seed(reg, t, S1 + S2)[0].mean(1).tolist() for m, (t, _) in MOD.items()}
    out['ablations'][reg] = {m: compare(reg, t, S1 + S2 + S3) for m, t in ABL.items()}
    print(reg, 'baselines / ablations done', flush=True)
    # lead time (seeds 0-4)
    L = {}
    for m in LEAD:
        et = MOD[m][1]; acc = np.zeros(96); cnt = np.zeros(96)
        for s in S1:
            for f in FARMS[reg]:
                pe = ODD[reg] + f'ens_f{f}_{et}_s{s}.npy'
                if not os.path.exists(pe): continue
                E = np.load(pe).astype(np.float32); o = np.load(ODD[reg] + f'testobs_f{f}.npy').astype(np.float32); ok = np.isfinite(o)
                c = fcrps_t(E, np.nan_to_num(o)); c[~ok] = 0; acc += c.sum(0); cnt += ok.sum(0)
        L[m] = (acc / np.maximum(cnt, 1)).reshape(24, 4).mean(1).tolist()   # hourly mean of the 15-min CRPS
        print(reg, 'lead', m, flush=True)
    out['lead'][reg] = L
# examples: Jilin farm 0, seed 0
f, s = 0, 0; d = ODD['JL']
E = np.load(d + f'ens_f{f}_{MOD["Ours"][1]}_s{s}.npy').astype(np.float32); o = np.load(d + f'testobs_f{f}.npy').astype(np.float32)
Et = np.load(d + f'ens_f{f}_{MOD["Transformer+noise"][1]}_s{s}.npy').astype(np.float32)
full = np.flatnonzero(np.isfinite(o).all(1)); c = fcrps_t(E[full], o[full]).mean(1); order = np.argsort(c)
pick = {'median': int(full[order[len(order) // 2]]), 'p90': int(full[order[int(0.9 * (len(order) - 1))]])}
Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
for k, i in pick.items():
    out['examples'][k] = dict(day_index=i, obs=o[i].tolist(), crps_ours=float(fcrps_t(E[i:i + 1], o[i:i + 1]).mean()),
                              crps_transformer=float(fcrps_t(Et[i:i + 1], o[i:i + 1]).mean()),
                              q=Q, ours=np.quantile(E[i], Q, axis=0).tolist(), transformer=np.quantile(Et[i], Q, axis=0).tolist(),
                              members=E[i, :3].tolist())
for reg in ('JL', 'FJ'):
    out.setdefault('cover', {})[reg] = json.load(open(B + f'output_summary/cover_multi_{reg}_main_odd.json'))
out['multiscale'] = {'slow_offset': json.load(open(B + 'output_summary/pool20c.json'))['noU']['avg4'],
                     'short_diffusion': json.load(open(B + 'output_summary/pool20nb.json'))['nb']['avg4']}
json.dump(out, open(B + 'output_summary/fig_data.json', 'w'))
print('FIG_DATA_DONE', flush=True)
