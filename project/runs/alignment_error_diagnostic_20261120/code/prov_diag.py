"""Why do the slow OU term and the learned intra-hour weather path matter in one province and not the other?
Compares Jilin (18 eval farms) and Fujian (37 farms) on:
 (A) weather: hourly Pangu spd925 / spd10 changes, roughness (std of 2nd hourly difference / std of 1st), lag-1 h corr of changes
 (B) power: 15-min increment std, intra-hour non-linear share (deviation from the line between hourly endpoints / 15-min
     increment variance), share of near-zero / near-rated power, how much a per-farm binned power curve on spd925 explains (R2) and
     the autocorrelation of its residual (persistence of weather-unexplained deviations; train split)
 (C) test errors of the full model (o - ensemble mean, seeds 0-4): ACF at 1/3/6/12/18 h, daily-mean share of error variance;
     member-deviation ACF of full / no-slow-U / lead-dependent single diffusion; spread / |error| by lead block.
Output: output/prov_diag_20261127.json"""
import json, numpy as np
P = {'JL': ('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/',
            [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]),
     'FJ': ('/shared_data_ssd3/liying/fujian_proto/output/proto/', list(range(37)))}
JL_ALL = [f for f in range(56) if f not in (40, 47, 51)]


def acf(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])


out = {}
for reg, (base, ev) in P.items():
    Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); C = Z['cond']; Y = Z['y']; sp = Z['split']
    farms = JL_ALL if reg == 'JL' else list(range(37)); r = {}
    # (A) weather, hourly knots (every 4th 15-min point), all splits
    for ch in ('spd925', 'spd10'):
        w = C[:, farms][..., fn.index(ch)][..., 3::4].reshape(-1, 24); d1 = np.diff(w, axis=1); d2 = np.diff(w, 2, axis=1)
        r[f'{ch}_mean'] = float(np.nanmean(w)); r[f'{ch}_dh_std'] = float(np.nanstd(d1)); r[f'{ch}_rough'] = float(np.nanstd(d2) / np.nanstd(d1))
        r[f'{ch}_dlag1'] = acf(d1, 1)
    # (B) power
    y = Y[:, farms]; inc = np.diff(y, axis=-1); r['inc15_std'] = float(np.nanstd(inc))
    # deviation of the 3 interior 15-min points of each hour from the line between the hourly values at k = 4h-1 and 4h+3
    lo, hi = y[..., 3:-1:4], y[..., 7::4]; mids = np.stack([y[..., 4:93:4], y[..., 5:94:4], y[..., 6:95:4]], -1)
    lin = lo[..., None] + (hi - lo)[..., None] * (np.arange(1, 4) / 4)
    r['intrahour_nonlin_share'] = float(np.nanvar(mids - lin) / np.nanvar(inc))
    r['p_zero'] = float(np.nanmean(y < 0.02)); r['p_rated'] = float(np.nanmean(y > 0.9)); r['power_mean'] = float(np.nanmean(y))
    tr = sp == 0; ws = C[tr][:, farms][..., fn.index('spd925')]; yt = Y[tr][:, farms]; R2 = []; res = []
    for j in range(len(farms)):
        a, b = ws[:, j].ravel(), yt[:, j].ravel(); k = np.isfinite(a) & np.isfinite(b)
        bins = np.quantile(a[k], np.linspace(0, 1, 31)); idx = np.clip(np.digitize(a, bins) - 1, 0, 29)
        med = np.array([np.nanmean(b[k & (idx == i)]) if (k & (idx == i)).any() else np.nan for i in range(30)])
        e = b - med[idx]; R2.append(1 - np.nanvar(e[k]) / np.nanvar(b[k])); res.append(e.reshape(-1, 96))
    res = np.concatenate(res); r['powercurve_R2'] = float(np.mean(R2))
    for L, n in ((4, '1h'), (24, '6h'), (48, '12h'), (72, '18h')): r[f'pc_resid_acf_{n}'] = acf(res, L)
    r['pc_resid_daily_share'] = float(np.nanvar(np.nanmean(res, 1)) / np.nanvar(res))
    # (C) test errors of the model ensembles
    S = base + 'swode/'; tags = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'single_lead': 'J_SW_cdea_bt_roll_esw_nt'}
    for nm, tg in tags.items():
        Es, Os, Md = [], [], []
        for s in range(5):
            for f in ev:
                try: E = np.load(S + f'ens_f{f}_{tg}_s{s}.npy').astype(np.float32)
                except FileNotFoundError: continue
                o = np.load(S + f'testobs_f{f}.npy').astype(np.float32); mu = E.mean(1)
                Es.append(o - mu); Md.append((E[:, :10] - mu[:, None]).reshape(-1, 96))
                Os.append(np.stack([E.std(1), np.abs(o - np.median(E, 1))], 0))
        if not Es: continue
        e = np.concatenate(Es); md = np.concatenate(Md); sd = np.concatenate(Os, 1)
        if nm == 'full':
            for L, n in ((4, '1h'), (12, '3h'), (24, '6h'), (48, '12h'), (72, '18h')): r[f'err_acf_{n}'] = acf(e, L)
            full = np.isfinite(e).all(1); r['err_daily_share'] = float(np.var(e[full].mean(1)) / np.var(e[full]))
        for L, n in ((24, '6h'), (48, '12h'), (72, '18h')): r[f'{nm}_member_acf_{n}'] = acf(md, L)
        r[f'{nm}_daily_member_share'] = float(np.var(md.mean(1)) / np.var(md))
        for a0, a1, n in ((0, 24, '0-6h'), (72, 96, '18-24h')):
            k = np.isfinite(sd[1][:, a0:a1]); r[f'{nm}_spread_err_{n}'] = float(sd[0][:, a0:a1][k].mean() / sd[1][:, a0:a1][k].mean())
    out[reg] = r
json.dump(out, open('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/prov_diag_20261127.json', 'w'), indent=1)
for k in out['JL']:
    print(f"{k:32s} JL {out['JL'][k]:9.4f}   FJ {out['FJ'].get(k, np.nan):9.4f}")
