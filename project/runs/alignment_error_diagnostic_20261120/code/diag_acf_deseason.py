"""Analysis 1: time structure of the day-ahead forecast error of the joint models, with and without the diurnal / seasonal cycle.
e = observed - ensemble mean (test 2024, 18 eval farms, seeds 0-4). Autocorrelation along the 96 x 15-min horizon within a forecast
day, for: raw; minus per-farm mean error at each lead (= clock time, origin fixed at 23:00); additionally divided by the per-farm
per-lead std (removes diurnal variance modulation); additionally minus the per-farm calendar-month mean (removes monthly biases).
Also the model's own deviations (member - ensemble mean), to see which time scales each model reproduces, and the single-exponential
(OU) prediction from the 1 h value."""
import numpy as np, json, sys
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
LAGS = {'1h': 4, '3h': 12, '6h': 24, '12h': 48, '18h': 72}
MODELS = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'no_auto': 'J_SW_cdeU_roll_esw_nt',
          'slow_init_only': 'J_SW_cdeaU_i0_roll_esw_nt', 'HET': 'J_HET_roll_esw'}


def acf(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


def share(X):
    X = X[np.isfinite(X).all(1)]; return float(X.mean(1).var() / X.var())


out = {}
for name, tag in MODELS.items():
    obs = {k: [] for k in ('raw', 'deseason', 'deseason_std', 'deseason_std_month')}; sim = []
    for s in range(5):
        for f in FARMS:
            E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float64); o = np.load(f'{R}testobs_f{f}.npy').astype(np.float64)
            day = np.load(f'{R}testdays_f{f}.npy'); mu = E.mean(1); e = o - mu
            e1 = e - np.nanmean(e, 0, keepdims=True); sd = np.nanstd(e1, 0, keepdims=True); e2 = e1 / sd
            mon = (np.datetime64('2022-01-01') + np.asarray(day).astype('timedelta64[D]')).astype('datetime64[M]').astype(int)   # day index since 2022-01-01
            e3 = e2.copy()
            for mm in np.unique(mon): e3[mon == mm] -= np.nanmean(e2[mon == mm])
            for k, X in zip(obs, (e, e1, e2, e3)): obs[k].append(X)
            d = (E[:, :10] - mu[:, None]).reshape(-1, 96); sim.append(d / d.std(0, keepdims=True))
    res = {}
    for k, L in obs.items():
        X = np.concatenate(L); res[k] = {**{lg: acf(X, l) for lg, l in LAGS.items()}, 'daily_mean_share': share(X)}
    X = np.concatenate(sim); res['model_member_dev'] = {**{lg: acf(X, l) for lg, l in LAGS.items()}, 'daily_mean_share': share(X)}
    out[name] = res
    print(f'== {name}')
    for k, r in res.items():
        T = -1 / np.log(r['1h']); ou = {lg: np.exp(-l / 4 / T) for lg, l in LAGS.items()}
        print(f'  {k:20s} ' + ' '.join(f"{lg} {r[lg]:.3f}" for lg in LAGS) + f" | daily-mean share {r['daily_mean_share']:.3f}"
              + f" | single-exp T={T:.2f}h -> 12h {ou['12h']:.3f} 18h {ou['18h']:.3f}")
json.dump(out, open(R + 'diag_acf_deseason_20261126.json', 'w'), indent=1)
