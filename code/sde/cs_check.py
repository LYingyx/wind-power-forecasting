"""Check + analysis of the constant-diffusion ablation J_SW_cdea_car_cs vs the CAR model J_SW_cdea_car (state-dependent
diffusion b*sqrt(w(1-w)+delta)), from the saved 50-member test ensembles ens_f{f}_{tag}_s{s}.npy [days, M, 96].
Settings: JL (18 eval farms), FJ37, FJ33 (FJ without 6, 32, 35, 36, own training runs); both seed sets (main 0-4, rand 5 SeedSequence seeds).
1 integrity: shapes, NaN, ensemble inside [0, 1], fair CRPS from the ensembles vs the CRPS in result_*.json
2 paired CRPS cs vs car per seed and pooled over the 10 seeds (farm bootstrap); seed-to-seed spread of car itself (noise scale)
3 calibration pooled over 10 seeds: coverage 10..95 %, width, IS80 / IS90, ACE, PIT max deviation
4 by power level (ensemble median of car: <0.1, 0.1-0.85, >0.85): CRPS, 80 % coverage, 80 % width of both models
5 FJ: car trained on 37 farms evaluated on the 33 kept farms vs car trained on 33 farms (does training without the 4 farms change
  the forecasts of the other farms, or does the 33-farm table only differ by the evaluated farm set?)
Output: output_summary/cs_check.json + stdout"""
import json, os, numpy as np
SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120'
DIRS = {'JL': SRV + '/output/proto/swode/', 'FJ37': '/shared_data_ssd3/liying/fujian_proto/output/proto/swode/',
        'FJ33': '/shared_data_ssd3/liying/fujian_proto/output_drop4/proto/swode/'}
JLF = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]; DROP = [6, 32, 35, 36]
FARMS = {'JL': JLF, 'FJ37': list(range(37)), 'FJ33': [f for f in range(37) if f not in DROP]}
SEEDS = {'main': [0, 1, 2, 3, 4], 'rand': [271164688, 621370680, 1581198921, 1772121561, 1842263487]}
TAG = {'car': 'J_SW_cdea_car_roll_esw_nt', 'cs': 'J_SW_cdea_car_cs_roll_esw_nt'}
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; LEV = {'low<0.1': (-1, 0.1), 'mid': (0.1, 0.85), 'high>0.85': (0.85, 2)}
rng = np.random.default_rng(0)


def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape(1, M, 1)
    return a - ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))


def metrics(E, o, lvl):
    ok = np.isfinite(o); y = np.nan_to_num(o); r = {}; c = fcrps(E, y); r['CRPS'] = float(c[ok].mean())
    qs = sorted({q for a in LV for q in ((1 - a) / 2, (1 + a) / 2)}); Q = dict(zip(qs, np.quantile(E, qs, axis=1)))
    for a in LV:
        l, u = Q[(1 - a) / 2], Q[(1 + a) / 2]; hit = (y >= l - 1e-6) & (y <= u + 1e-6); al = 1 - a
        r[f'cov{int(a * 100)}'] = float(hit[ok].mean()); r[f'w{int(a * 100)}'] = float((u - l)[ok].mean())
        if a in (0.8, 0.9): r[f'IS{int(a * 100)}'] = float((u - l + 2 / al * np.clip(l - y, 0, None) + 2 / al * np.clip(y - u, 0, None))[ok].mean())
        if a == 0.8:
            for k, (lo, hi) in LEV.items():
                m = ok & (lvl > lo) & (lvl <= hi)
                r[f'{k}_n'] = int(m.sum()); r[f'{k}_CRPS'] = float(c[m].mean()) if m.any() else np.nan
                r[f'{k}_cov80'] = float(hit[m].mean()) if m.any() else np.nan; r[f'{k}_w80'] = float((u - l)[m].mean()) if m.any() else np.nan
    r['ACE'] = float(np.mean([abs(r[f'cov{int(a * 100)}'] - a) for a in LV]))
    M = E.shape[1]; below = (E < y[:, None]).sum(1); ties = (np.abs(E - y[:, None]) < 1e-6).sum(1)
    pit = (below + rng.random(y.shape) * (ties + 1)) / (M + 1); h = np.histogram(pit[ok], 10, (0, 1))[0] / ok.sum()
    r['PITdev'] = float(np.abs(h - 0.1).max()); r['bound_mass'] = float(((E <= 1e-4) | (E >= 1 - 1e-4)).mean()); return r


out = {}; pr = lambda *a: print(*a, flush=True)
for st, D in DIRS.items():
    out[st] = {}
    obs = {f: np.load(D + f'testobs_f{f}.npy').astype(np.float32) for f in FARMS[st]}
    for ss, seeds in SEEDS.items():
        per, integ = {}, []
        for s in seeds:
            for f in FARMS[st]:
                E = {m: np.load(D + f'ens_f{f}_{t}_s{s}.npy').astype(np.float32) for m, t in TAG.items()}
                lvl = np.median(E['car'], 1)
                for m in TAG:
                    e = E[m]; assert e.shape[0] == obs[f].shape[0] and e.shape[2] == 96, (st, s, f, m, e.shape)
                    per[(m, s, f)] = metrics(e, obs[f], lvl)
                    js = json.load(open(D + f'result_f{f}_s{s}_roll_esw_nt_J_SW_cdea_car{"_cs" if m == "cs" else ""}.json'))[TAG[m]]
                    integ.append((np.isnan(e).sum(), float(e.min()), float(e.max()), abs(per[(m, s, f)]['CRPS'] - js['CRPS_15min'])))
        I = np.array(integ); out[st][ss] = dict(nan=int(I[:, 0].sum()), ens_min=float(I[:, 1].min()), ens_max=float(I[:, 2].max()),
                                                crps_vs_result_maxdiff=float(I[:, 3].max()))
        out[st][ss]['per_seed_dCRPS'] = {str(s): 100 * (sum(per[('cs', s, f)]['CRPS'] for f in FARMS[st]) / sum(per[('car', s, f)]['CRPS'] for f in FARMS[st]) - 1) for s in seeds}
        out[st][ss]['car_seed_CRPS'] = {str(s): float(np.mean([per[('car', s, f)]['CRPS'] for f in FARMS[st]])) for s in seeds}
        out[st]['_per_' + ss] = per
# pooled over both seed sets
res = {}
for st in DIRS:
    F = FARMS[st]; P = {**out[st].pop('_per_main'), **out[st].pop('_per_rand')}; S = SEEDS['main'] + SEEDS['rand']
    keys = [k for k in next(iter(P.values()))]
    agg = {m: {k: float(np.nanmean([np.mean([P[(m, s, f)][k] for f in F]) for s in S])) for k in keys} for m in TAG}
    A = {m: {f: np.mean([P[(m, s, f)]['CRPS'] for s in S]) for f in F} for m in TAG}
    stat = lambda fs: 100 * (sum(A['cs'][f] for f in fs) / sum(A['car'][f] for f in fs) - 1)
    bs = [stat(list(rng.choice(F, len(F)))) for _ in range(2000)]
    agg['dCRPS_pooled10'] = dict(rel=stat(F), farm_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                 farms_cs_better=int(sum(A['cs'][f] < A['car'][f] for f in F)), n_farms=len(F))
    for k in ('IS80', 'IS90'):
        a = {m: {f: np.mean([P[(m, s, f)][k] for s in S]) for f in F} for m in TAG}
        st2 = lambda fs: 100 * (sum(a['cs'][f] for f in fs) / sum(a['car'][f] for f in fs) - 1)
        bs = [st2(list(rng.choice(F, len(F)))) for _ in range(2000)]
        agg[f'd{k}_pooled10'] = dict(rel=st2(F), farm_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    # car seed noise: relative CRPS spread between car seeds (sd over the 10 seeds, % of the mean)
    cs_ = [np.mean([P[('car', s, f)]['CRPS'] for f in F]) for s in S]; agg['car_seed_sd_pct'] = float(100 * np.std(cs_, ddof=1) / np.mean(cs_))
    dd = [100 * (np.mean([P[('cs', s, f)]['CRPS'] for f in F]) / np.mean([P[('car', s, f)]['CRPS'] for f in F]) - 1) for s in S]
    agg['dCRPS_seed_list'] = dd; agg['dCRPS_seed_sd'] = float(np.std(dd, ddof=1)); agg['cs_better_seeds'] = int(sum(x < 0 for x in dd))
    res[st] = agg; out[st]['pooled'] = agg
    if st.startswith('FJ'): out[st]['_P'] = P
# 5: FJ37-trained car on the 33 kept farms vs FJ33-trained car
F33 = FARMS['FJ33']; P37, P33 = out['FJ37'].pop('_P'), out['FJ33'].pop('_P'); cmp = {}
for ss, seeds in SEEDS.items():
    for m in TAG:
        a = np.mean([np.mean([P37[(m, s, f)]['CRPS'] for f in F33]) for s in seeds]); b = np.mean([np.mean([P33[(m, s, f)]['CRPS'] for f in F33]) for s in seeds])
        ca = np.mean([np.mean([P37[(m, s, f)]['cov80'] for f in F33]) for s in seeds]); cb = np.mean([np.mean([P33[(m, s, f)]['cov80'] for f in F33]) for s in seeds])
        a37 = np.mean([np.mean([P37[(m, s, f)]['CRPS'] for f in FARMS['FJ37']]) for s in seeds])
        cmp[f'{m}_{ss}'] = dict(CRPS_37train_37eval=float(a37), CRPS_37train_33eval=float(a), CRPS_33train_33eval=float(b), rel_33train_vs_37train=float(100 * (b / a - 1)),
                                cov80_37train_33eval=float(ca), cov80_33train_33eval=float(cb))
out['FJ_train37_vs_train33_on_33farms'] = cmp
json.dump(out, open(SRV + '/output_summary/cs_check.json', 'w'), indent=1, default=float)
for st in DIRS:
    pr(f'=== {st} ({len(FARMS[st])} farms)')
    for ss in SEEDS: pr(f' {ss}: integrity {out[st][ss]["nan"]} NaN, ens in [{out[st][ss]["ens_min"]:.4f}, {out[st][ss]["ens_max"]:.4f}], |CRPS - result| max {out[st][ss]["crps_vs_result_maxdiff"]:.2e}')
    a = res[st]; pr(f' dCRPS cs vs car pooled 10 seeds {a["dCRPS_pooled10"]["rel"]:+.2f} [{a["dCRPS_pooled10"]["farm_ci"][0]:+.2f},{a["dCRPS_pooled10"]["farm_ci"][1]:+.2f}]'
                    f'  farms cs better {a["dCRPS_pooled10"]["farms_cs_better"]}/{a["dCRPS_pooled10"]["n_farms"]}  seeds cs better {a["cs_better_seeds"]}/10'
                    f'  per-seed d sd {a["dCRPS_seed_sd"]:.2f}  car seed sd {a["car_seed_sd_pct"]:.2f}%')
    pr('  per-seed d: ' + ' '.join(f'{x:+.2f}' for x in a['dCRPS_seed_list']))
    pr(f' dIS80 {a["dIS80_pooled10"]["rel"]:+.2f} [{a["dIS80_pooled10"]["farm_ci"][0]:+.2f},{a["dIS80_pooled10"]["farm_ci"][1]:+.2f}]  dIS90 {a["dIS90_pooled10"]["rel"]:+.2f} [{a["dIS90_pooled10"]["farm_ci"][0]:+.2f},{a["dIS90_pooled10"]["farm_ci"][1]:+.2f}]')
    for m in TAG:
        g = a[m]; pr(f'  {m:4s} CRPS {g["CRPS"]:.5f} cov ' + ' '.join(f'{g[f"cov{int(l * 100)}"]:.3f}' for l in LV) + f' ACE {g["ACE"]:.3f} w80 {g["w80"]:.3f} IS80 {g["IS80"]:.4f} PITdev {g["PITdev"]:.3f} bound {g["bound_mass"]:.3f}')
        pr('       ' + '  '.join(f'{k}: n {g[k + "_n"]:.0f} CRPS {g[k + "_CRPS"]:.5f} cov80 {g[k + "_cov80"]:.3f} w80 {g[k + "_w80"]:.3f}' for k in LEV))
pr('=== FJ: car / cs trained on 37 vs 33 farms, evaluated on the 33 kept farms')
for k, v in cmp.items(): pr(f' {k:10s} ' + ' '.join(f'{a} {b:.5f}' if 'CRPS' in a else f'{a} {b:+.2f}' if 'rel' in a else f'{a} {b:.3f}' for a, b in v.items()))
