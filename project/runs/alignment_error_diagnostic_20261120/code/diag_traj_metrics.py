"""Part A1: trajectory-level evaluation of the saved 50-member test ensembles (2024 even months, 18 eval farms, seeds 0-4).
Metrics per model: fair CRPS of power increments over 1/3/6/12 h; fair CRPS of the daily mean power; variogram score (p=0.5)
restricted to lag 1/3/6/12/18 h; coverage and width of central 50/80/90/95 % intervals; Brier score of 1-h ramp events
(|P(t+1h)-P(t)| > 0.15 capacity) ; member-correlation vs observed-error correlation at lag 6/12 h.
Paired comparison vs the full model with (i) farm bootstrap and (ii) date-block bootstrap (blocks of 7 consecutive days, all farms
resampled together, which keeps the cross-farm weather correlation)."""
import numpy as np, json
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
MODELS = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'no_auto': 'J_SW_cdeU_roll_esw_nt',
          'slow_init_only': 'J_SW_cdeaU_i0_roll_esw_nt', 'HET': 'J_HET_roll_esw', 'QR': 'J_QR_roll_esw', 'WODE_cop': 'J_WODE_cop_roll_esw',
          'CDIF': 'J_CDIF_roll_esw'}
import os as _os
if _os.environ.get('TRAJ_SET') == 'r3':   # round 3/4 variants and deterministic baselines
    MODELS = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'single_lead_diff': 'J_SW_cdea_bt_roll_esw_nt',
              'inc_loss': 'J_SW_cdeaU_inc_roll_esw_nt', 'day_loss': 'J_SW_cdeaU_day_roll_esw_nt', 'single_inc_loss': 'J_SW_cdea_inc_roll_esw_nt',
              'U0_hist': 'J_SW_cdeaU_h0_roll_esw_nt', 'single_drift': 'J_SW_sgU_roll_esw_nt', 'spline_path': 'J_SW_cdeaU_spl_roll_esw_nt',
              'b_weather': 'J_SW_cdeaU_bH_roll_esw_nt', 'b_u': 'J_SW_cdeaU_bu_roll_esw_nt', 'b_const': 'J_SW_cdeaU_b0_roll_esw_nt',
              'HET': 'J_HET_roll_esw', 'HET_anchor': 'J_HETa_roll_esw', 'CDEdet_cop': 'J_CDEdet_cop_roll_esw_nt', 'CDEdet_ind': 'J_CDEdet_ind_roll_esw_nt',
              'GRUH_cop': 'J_GRUH_cop_roll_esw_nt', 'WODEa_cop': 'J_WODEa_cop_roll_esw_nt', 'Transformer_cop': 'J_TS_Transformer_cop_roll_esw_nt',
              'TCN_cop': 'J_TS_TCN_cop_roll_esw_nt'}
LAGS = {'1h': 4, '3h': 12, '6h': 24, '12h': 48}
VLAGS = {'1h': 4, '3h': 12, '6h': 24, '12h': 48, '18h': 72}
LEVELS = [0.5, 0.8, 0.9, 0.95]


def fcrps(E, o):
    """fair CRPS, E [N, M, ...], o [N, ...] -> [N, ...] (NaN where o is NaN)"""
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1)
    i = np.arange(1, M + 1).reshape((1, M) + (1,) * (E.ndim - 2))
    b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1)); r = a - 0.5 * b; r[~np.isfinite(o)] = np.nan; return r


def per_day(E, o):
    """per-day metric vectors (day-level so that we can bootstrap by date) -> dict name -> [N]"""
    out = {}
    out['CRPS'] = np.nanmean(fcrps(E, o), 1)
    for k, L in LAGS.items(): out[f'incCRPS_{k}'] = np.nanmean(fcrps(E[..., L:] - E[..., :-L], o[:, L:] - o[:, :-L]), 1)
    full = np.isfinite(o).all(1); d = fcrps(E.mean(-1, keepdims=True), o.mean(-1, keepdims=True))[:, 0]; d[~full] = np.nan; out['dailyCRPS'] = d
    for k, L in VLAGS.items():
        vo = np.abs(o[:, L:] - o[:, :-L]) ** 0.5; ve = (np.abs(E[..., L:] - E[..., :-L]) ** 0.5).mean(1)
        out[f'VS_{k}'] = np.nanmean((vo - ve) ** 2, 1)
    for q in LEVELS:
        lo, hi = np.quantile(E, (1 - q) / 2, 1), np.quantile(E, (1 + q) / 2, 1); m = np.isfinite(o)
        cv = ((o >= lo) & (o <= hi)).astype(float); cv[~m] = np.nan; w = hi - lo; w[~m] = np.nan
        out[f'cov{int(q*100)}'] = np.nanmean(cv, 1); out[f'width{int(q*100)}'] = np.nanmean(w, 1)
    ro = np.abs(o[:, 4:] - o[:, :-4]) > 0.15; pe = (np.abs(E[..., 4:] - E[..., :-4]) > 0.15).mean(1)
    bs = (pe - ro) ** 2; bs[~(np.isfinite(o[:, 4:]) & np.isfinite(o[:, :-4]))] = np.nan; out['rampBrier'] = np.nanmean(bs, 1)
    return out


def corr_lag(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


res = {}; perday = {}
days_ref = {}
for name, tag in MODELS.items():
    acc = {}; mcor = {'6h': [], '12h': []}; ocor = {'6h': [], '12h': []}; Ed, Od = [], []
    for s in range(5):
        for f in FARMS:
            try: E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float32)
            except FileNotFoundError: continue
            o = np.load(f'{R}testobs_f{f}.npy').astype(np.float32); day = np.load(f'{R}testdays_f{f}.npy')
            pd = per_day(E, o)
            for k, v in pd.items(): acc.setdefault((s, f), {})[k] = v
            days_ref[f] = day
            if s == 0:
                mu = E.mean(1); Ed.append((E[:, :10] - mu[:, None]).reshape(-1, 96)); Od.append(o - mu)
    if not acc: continue
    perday[name] = acc
    keys = next(iter(acc.values())).keys(); seeds = sorted({s for s, _ in acc})
    res[name] = {k: float(np.mean([np.nanmean(np.concatenate([acc[(s, f)][k] for f in FARMS if (s, f) in acc])) for s in seeds])) for k in keys}
    res[name]['seeds'] = seeds
    Ed, Od = np.concatenate(Ed), np.concatenate(Od)
    for k, L in (('6h', 24), ('12h', 48)): res[name][f'member_corr_{k}'] = corr_lag(Ed, L); res[name][f'obs_err_corr_{k}'] = corr_lag(Od, L)

# paired comparisons vs full: farm bootstrap and 7-day date-block bootstrap (seed-averaged per (farm, day))
rng = np.random.default_rng(0)
def seed_avg(name, k):
    acc = perday[name]; seeds = sorted({s for s, _ in acc})
    return {f: np.nanmean(np.stack([acc[(s, f)][k] for s in seeds if (s, f) in acc]), 0) for f in FARMS}
pairs = {}
for name in perday:
    if name == 'full': continue
    pairs[name] = {}
    for k in ['CRPS', 'incCRPS_1h', 'incCRPS_3h', 'incCRPS_6h', 'incCRPS_12h', 'dailyCRPS', 'VS_1h', 'VS_6h', 'VS_12h', 'VS_18h', 'rampBrier']:
        A, B = seed_avg(name, k), seed_avg('full', k)
        # date blocks: union of test days, blocks of 7 consecutive day indices
        alld = np.unique(np.concatenate([days_ref[f] for f in FARMS])); blk = (alld - alld.min()) // 7; ub = np.unique(blk)
        def stat(bsel=None, fsel=None):
            fs = FARMS if fsel is None else fsel; na = nb = 0.0
            for f in fs:
                dsel = np.ones(len(days_ref[f]), bool) if bsel is None else None
                if bsel is None: a, b = A[f], B[f]
                else:
                    bb = (days_ref[f] - alld.min()) // 7; idx = np.concatenate([np.flatnonzero(bb == x) for x in bsel]); a, b = A[f][idx], B[f][idx]
                m = np.isfinite(a) & np.isfinite(b); na += a[m].sum(); nb += b[m].sum()
            return 100 * (na / nb - 1)
        point = stat()
        NB = int(_os.environ.get('NBOOT', '1000'))
        fb = [stat(fsel=list(rng.choice(FARMS, len(FARMS)))) for _ in range(NB)]
        db = [stat(bsel=rng.choice(ub, len(ub))) for _ in range(NB)]
        pairs[name][k] = dict(rel=point, farm_ci=[float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))],
                              date_ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))])
out = dict(summary=res, paired_vs_full=pairs)
json.dump(out, open(R + ('diag_traj_metrics_r3_20261126.json' if _os.environ.get('TRAJ_SET') == 'r3' else 'diag_traj_metrics_20261126.json'), 'w'), indent=1)
cols = ['CRPS', 'incCRPS_1h', 'incCRPS_3h', 'incCRPS_6h', 'incCRPS_12h', 'dailyCRPS', 'VS_6h', 'VS_12h', 'rampBrier', 'cov50', 'cov80', 'cov90', 'cov95', 'width80']
print('model           ' + ' '.join(f'{c[:11]:>11s}' for c in cols) + '  memcorr6/12  obscorr6/12')
for n, r in res.items():
    print(f'{n:15s} ' + ' '.join(f'{r[c]:11.5f}' for c in cols) + f"  {r['member_corr_6h']:.3f}/{r['member_corr_12h']:.3f}  {r['obs_err_corr_6h']:.3f}/{r['obs_err_corr_12h']:.3f}")
print('\npaired vs full (%; + = full better): rel [farm CI] [date-block CI]')
for n, d in pairs.items():
    print(n); [print(f'   {k:12s} {v["rel"]:+6.2f} [{v["farm_ci"][0]:+.2f},{v["farm_ci"][1]:+.2f}] [{v["date_ci"][0]:+.2f},{v["date_ci"][1]:+.2f}]') for k, v in d.items()]
