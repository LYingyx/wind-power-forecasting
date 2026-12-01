"""Part A4: perfect-model consistency check of the temporal dependence, with IDENTICAL processing of real and simulated errors.
real error   e   = o - mean(all 50 members)
pseudo error e_m = member m - mean(other 49 members)   (m = 0..9; exchangeable with e if the ensemble were the true conditional law)
Both go through the same steps: raw -> minus per-(farm, lead) mean -> / per-(farm, lead) std -> minus per-(farm, month) mean.
Reported: lag correlations 1/3/6/12/18 h, daily-mean variance share, and the increment spread-error ratio
r(l) = mean (o_{t+l}-o_t - mean D)^2 / mean ensemble Var(D)  (1 = increment dispersion consistent at lag l).
usage: python diag_dep_consistency.py [model_tag ...]   (default: full and no-slow joint models)"""
import numpy as np, json, sys
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
LAGS = {'1h': 4, '3h': 12, '6h': 24, '12h': 48, '18h': 72}
TAGS = sys.argv[1:] or ['J_SW_cdeaU_roll_esw_nt', 'J_SW_cdea_roll_esw_nt']


def acf(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


def share(X):
    X = X[np.isfinite(X).all(1)]; return float(X.mean(1).var() / X.var())


def process(e, mon):
    out = {'raw': e}; e1 = e - np.nanmean(e, 0, keepdims=True); out['minus_lead_mean'] = e1
    e2 = e1 / np.nanstd(e1, 0, keepdims=True); out['std_by_lead'] = e2; e3 = e2.copy()
    for mm in np.unique(mon): e3[mon == mm] -= np.nanmean(e2[mon == mm])
    out['minus_month_mean'] = e3; return out


res = {}
for tag in TAGS:
    acc = {'real': {}, 'pseudo': {}}; inc_num = {k: 0.0 for k in LAGS}; inc_den = {k: 0.0 for k in LAGS}; seeds = []
    for s in range(5):
        try: np.load(f'{R}ens_f{FARMS[0]}_{tag}_s{s}.npy', mmap_mode='r')
        except FileNotFoundError: continue
        seeds.append(s)
        for f in FARMS:
            E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float64); o = np.load(f'{R}testobs_f{f}.npy').astype(np.float64)
            day = np.load(f'{R}testdays_f{f}.npy'); mon = (np.datetime64('2022-01-01') + day.astype('timedelta64[D]')).astype('datetime64[M]').astype(int)
            M = E.shape[1]; mu = E.mean(1)
            for k, X in process(o - mu, mon).items(): acc['real'].setdefault(k, []).append(X)
            for m in range(10):
                em = E[:, m] - (mu * M - E[:, m]) / (M - 1)
                for k, X in process(em, mon).items(): acc['pseudo'].setdefault(k, []).append(X)
            for k, L in LAGS.items():
                Do = o[:, L:] - o[:, :-L]; De = E[..., L:] - E[..., :-L]; ok = np.isfinite(Do)
                inc_num[k] += ((Do - De.mean(1)) ** 2)[ok].sum(); inc_den[k] += De.var(1, ddof=1)[ok].sum()
    if not seeds: continue
    r = {'seeds': seeds}
    for src in ('real', 'pseudo'):
        r[src] = {k: {**{lg: acf(np.concatenate(v), L) for lg, L in LAGS.items()}, 'daily_share': share(np.concatenate(v))} for k, v in acc[src].items()}
    r['increment_spread_error_ratio'] = {k: float(inc_num[k] / inc_den[k]) for k in LAGS}
    res[tag] = r
    print(f'== {tag} seeds {seeds}')
    for k in r['real']:
        a, b = r['real'][k], r['pseudo'][k]
        print(f'  {k:18s} real  ' + ' '.join(f"{lg} {a[lg]:+.3f}" for lg in LAGS) + f" | daily {a['daily_share']:.3f}")
        print(f'  {"":18s} model ' + ' '.join(f"{lg} {b[lg]:+.3f}" for lg in LAGS) + f" | daily {b['daily_share']:.3f}")
    print('  increment error / spread ratio (1 = consistent):', {k: round(v, 3) for k, v in r['increment_spread_error_ratio'].items()})
json.dump(res, open(R + 'diag_dep_consistency_20261126.json', 'w'), indent=1)
