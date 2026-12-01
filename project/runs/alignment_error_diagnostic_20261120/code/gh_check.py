"""Evaluation of the weather-activity-dependent slow forcing J_SW_cdeaU_gH (dU = -lam U dt + gam exp(g(H, |dH/dt|)) dB) against the
full model (constant gam) and the model without U, Jilin (18 eval farms) and Fujian (37 farms), 10 seeds (0-4 + 5 SeedSequence seeds).
(1) paired CRPS and daily-mean-power CRPS: gH vs full, gH vs no-U, full vs no-U (farm and 7-day date-block bootstrap)
(2) test days split into terciles of weather activity (mean |hourly change| of Pangu spd925 at the farm): the same comparisons per tercile
(3) does g raise U on calm days? member spread of the daily mean power (std over members) per tercile, gH vs full vs no-U
Output: output/gh_check_20261127.json"""
import json, os, numpy as np
P = {'JL': ('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/',
            [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]),
     'FJ': ('/shared_data_ssd3/liying/fujian_proto/output/proto/', list(range(37)))}
SEEDS = [0, 1, 2, 3, 4, 271164688, 621370680, 1581198921, 1772121561, 1842263487]
T = {'gH': 'J_SW_cdeaU_gH', 'full': 'J_SW_cdeaU', 'noU': 'J_SW_cdea'}
rng = np.random.default_rng(0)


def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape((1, M) + (1,) * (E.ndim - 2))
    b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1)); r = a - 0.5 * b; r[~np.isfinite(o)] = np.nan; return r


out = {}
for reg, (base, farms) in P.items():
    Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); W = Z['cond'][..., fn.index('spd925')][..., 3::4]
    S = base + 'swode/'; seeds = [s for s in SEEDS if all(os.path.exists(S + f'ens_f{f}_{T[k]}_roll_esw_nt_s{s}.npy') for f in farms for k in T)]
    recs = []   # per (farm, day): activity, then per model: crps, daily crps, member spread of daily mean (seed-averaged)
    for f in farms:
        days = np.load(S + f'testdays_f{f}.npy'); o = np.load(S + f'testobs_f{f}.npy').astype(np.float32); full = np.isfinite(o).all(1)
        act = np.abs(np.diff(W[days, f], axis=1)).mean(1); acc = {}
        for k, v in T.items():
            c, d, sp = [], [], []
            for s in seeds:
                E = np.load(S + f'ens_f{f}_{v}_roll_esw_nt_s{s}.npy').astype(np.float32)
                c.append(np.nanmean(fcrps(E, o), 1)); dd = fcrps(E.mean(-1, keepdims=True), o.mean(-1, keepdims=True))[:, 0]; dd[~full] = np.nan
                d.append(dd); sp.append(E.mean(-1).std(1))
            acc[k] = (np.mean(c, 0), np.mean(d, 0), np.mean(sp, 0))
        for i in range(len(days)):
            recs.append([f, days[i], act[i]] + [acc[k][j][i] for k in T for j in range(3)])
    R = np.array(recs, float); col = {f'{k}_{m}': 3 + 3 * a + j for a, k in enumerate(T) for j, m in enumerate(('crps', 'day', 'spread'))}
    q = np.quantile(R[:, 2], [1 / 3, 2 / 3]); terc = np.digitize(R[:, 2], q)

    def rel(sel, a, b, met):
        X = R[sel]; ka, kb = col[f'{a}_{met}'], col[f'{b}_{met}']; ok = np.isfinite(X[:, ka]) & np.isfinite(X[:, kb]); X = X[ok]
        pt = 100 * (X[:, ka].sum() / X[:, kb].sum() - 1); blk = X[:, 1] // 7; ub = np.unique(blk); fs = np.unique(X[:, 0])
        db, fb = [], []
        for _ in range(1000):
            idx = np.concatenate([np.flatnonzero(blk == u) for u in rng.choice(ub, len(ub))]); db.append(100 * (X[idx, ka].sum() / X[idx, kb].sum() - 1))
            idx = np.concatenate([np.flatnonzero(X[:, 0] == u) for u in rng.choice(fs, len(fs))]); fb.append(100 * (X[idx, ka].sum() / X[idx, kb].sum() - 1))
        return dict(rel=float(pt), farm_ci=[float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))],
                    date_ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))])
    r = dict(seeds=len(seeds), farms=len(farms), activity_cuts=[float(x) for x in q])
    allsel = np.ones(len(R), bool)
    for met in ('crps', 'day'):
        for a, b in (('gH', 'full'), ('noU', 'gH'), ('noU', 'full')):
            r[f'{met}_{a}_vs_{b}'] = rel(allsel, a, b, met)
            for t in range(3): r[f'{met}_{a}_vs_{b}_T{t + 1}'] = rel(terc == t, a, b, met)
    for k in T:
        r[f'{k}_crps'] = float(np.nanmean(R[:, col[f'{k}_crps']])); r[f'{k}_day'] = float(np.nanmean(R[:, col[f'{k}_day']]))
        for t in range(3): r[f'{k}_spread_T{t + 1}'] = float(np.nanmean(R[terc == t, col[f'{k}_spread']]))
    out[reg] = r
json.dump(out, open('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/gh_check_20261127.json', 'w'), indent=1)
fmt = lambda x: f"{x['rel']:+6.2f} [{x['farm_ci'][0]:+.2f},{x['farm_ci'][1]:+.2f}] [{x['date_ci'][0]:+.2f},{x['date_ci'][1]:+.2f}]"
for reg, r in out.items():
    print(f"== {reg}: seeds {r['seeds']}, farms {r['farms']};  CRPS gH {r['gH_crps']:.5f} full {r['full_crps']:.5f} noU {r['noU_crps']:.5f};  day gH {r['gH_day']:.5f} full {r['full_day']:.5f} noU {r['noU_day']:.5f}")
    for met in ('crps', 'day'):
        for a, b in (('gH', 'full'), ('noU', 'gH'), ('noU', 'full')):
            print(f"  {met:4s} {a:>4s} vs {b:4s}  all {fmt(r[f'{met}_{a}_vs_{b}'])}   " + '  '.join(f"T{t + 1} {r[f'{met}_{a}_vs_{b}_T{t + 1}']['rel']:+.2f}" for t in range(3)))
    print('  daily-mean member spread (calm -> active): ' + '  '.join(f"{k} " + '/'.join(f"{r[f'{k}_spread_T{t + 1}']:.4f}" for t in range(3)) for k in T))
