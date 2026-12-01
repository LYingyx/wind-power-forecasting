"""Farm-level test of the two data-dependence hypotheses (Jilin 53 farms + Fujian 37 farms, test 2024 even months, seeds 0-4).
H1 (slow OU term): the CRPS gain from U is larger where the model without U produces too little slow ensemble variability,
   i.e. deficit = (observed-error statistic) - (member statistic) of the no-U model J_SW_cdea, statistic = 6 h autocorrelation
   and daily-mean share of variance. Gain_U = CRPS(no U) / CRPS(full) - 1 (also for the daily-mean-power CRPS).
H2 (learned intra-hour weather path): the gain over the fixed Hermite spline, Gain_path = CRPS(spline) / CRPS(full) - 1, is larger
   where the hourly weather input is rough: roughness = std(2nd hourly difference) / std(1st), and lag-1 h corr of hourly changes
   (Pangu spd925 at the farm, all days).
Spearman rank correlation within each province and pooled after removing province means; 95 % farm-bootstrap CI and a
permutation p-value (within province). Output: output/farm_level_check_20261127.json"""
import json, numpy as np
from scipy.stats import spearmanr
P = {'JL': ('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/',
            [f for f in range(56) if f not in (40, 47, 51)]),
     'FJ': ('/shared_data_ssd3/liying/fujian_proto/output/proto/', list(range(37)))}
T = {'full': 'J_SW_cdeaU', 'noU': 'J_SW_cdea', 'spl': 'J_SW_cdeaU_spl'}
rng = np.random.default_rng(0)


def acf(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape((1, M) + (1,) * (E.ndim - 2))
    b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1)); r = a - 0.5 * b; r[~np.isfinite(o)] = np.nan; return r


rows = []
for reg, (base, farms) in P.items():
    Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); W = Z['cond'][..., fn.index('spd925')][..., 3::4]   # [D, S, 24]
    S = base + 'swode/'
    for f in farms:
        r = dict(region=reg, farm=f)
        w = W[:, f]; d1 = np.diff(w, axis=1); d2 = np.diff(w, 2, axis=1)
        r['rough'] = float(np.nanstd(d2) / np.nanstd(d1)); r['dlag1'] = acf(d1, 1)
        crps = {k: [] for k in T}; day = {k: [] for k in T}; e_nou, m_nou = [], []
        o = np.load(S + f'testobs_f{f}.npy').astype(np.float32); full_day = np.isfinite(o).all(1)
        for s in range(5):
            for k, v in T.items():
                crps[k].append(json.load(open(S + f'result_f{f}_s{s}_roll_esw_nt_{v}.json'))[v + '_roll_esw_nt']['CRPS_15min'])
                E = np.load(S + f'ens_f{f}_{v}_roll_esw_nt_s{s}.npy').astype(np.float32)
                dd = fcrps(E.mean(-1, keepdims=True), o.mean(-1, keepdims=True))[:, 0]; day[k].append(np.nanmean(dd[full_day]))
                if k == 'noU': mu = E.mean(1); e_nou.append(o - mu); m_nou.append((E[:, :10] - mu[:, None]).reshape(-1, 96))
        r['gain_U'] = 100 * (np.mean(crps['noU']) / np.mean(crps['full']) - 1); r['gain_U_day'] = 100 * (np.mean(day['noU']) / np.mean(day['full']) - 1)
        r['gain_path'] = 100 * (np.mean(crps['spl']) / np.mean(crps['full']) - 1)
        e = np.concatenate(e_nou); m = np.concatenate(m_nou); ok = np.isfinite(e).all(1)
        r['def_acf6h'] = acf(e, 24) - acf(m, 24)
        r['def_daily'] = float(np.var(e[ok].mean(1)) / np.var(e[ok]) - np.var(m.mean(1)) / np.var(m))
        rows.append(r)


def test(x, y, grp):
    x, y, grp = map(np.asarray, (x, y, grp)); out = {}
    for g in ('JL', 'FJ', 'pooled'):
        if g == 'pooled':
            xx = x.astype(float).copy(); yy = y.astype(float).copy()
            for h in ('JL', 'FJ'): k = grp == h; xx[k] -= xx[k].mean(); yy[k] -= yy[k].mean()
            gg = grp
        else: k = grp == g; xx, yy, gg = x[k], y[k], grp[k]
        rho = spearmanr(xx, yy)[0]; n = len(xx)
        bs = [spearmanr(xx[i], yy[i])[0] for i in (rng.integers(0, n, n) for _ in range(2000))]
        perm = []
        for _ in range(2000):
            yp = yy.copy()
            for h in np.unique(gg): kk = np.flatnonzero(gg == h); yp[kk] = yp[rng.permutation(kk)]
            perm.append(spearmanr(xx, yp)[0])
        out[g] = dict(rho=float(rho), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                      p=float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1)), n=int(n))
    return out


g = [r['region'] for r in rows]; col = lambda k: [r[k] for r in rows]
res = {'H1_gainU_vs_def_acf6h': test(col('def_acf6h'), col('gain_U'), g), 'H1_gainU_vs_def_daily': test(col('def_daily'), col('gain_U'), g),
       'H1_gainUday_vs_def_daily': test(col('def_daily'), col('gain_U_day'), g), 'H1_gainUday_vs_def_acf6h': test(col('def_acf6h'), col('gain_U_day'), g),
       'H2_gainPath_vs_rough': test(col('rough'), col('gain_path'), g), 'H2_gainPath_vs_neg_dlag1': test([-x for x in col('dlag1')], col('gain_path'), g)}
summ = {reg: {k: [float(np.mean([r[k] for r in rows if r['region'] == reg])), float(np.median([r[k] for r in rows if r['region'] == reg])),
                  int(sum(r[k] > 0 for r in rows if r['region'] == reg))] for k in ('gain_U', 'gain_U_day', 'gain_path', 'def_acf6h', 'def_daily', 'rough', 'dlag1')}
        for reg in ('JL', 'FJ')}
json.dump(dict(farms=rows, tests=res, summary=summ), open('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/farm_level_check_20261127.json', 'w'), indent=1)
for reg, d in summ.items(): print(reg, {k: [round(v[0], 3), round(v[1], 3), v[2]] for k, v in d.items()})
for k, d in res.items():
    print(k, '  '.join(f"{g}: rho {v['rho']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={v['p']:.3f} n={v['n']}" for g, v in d.items()))
