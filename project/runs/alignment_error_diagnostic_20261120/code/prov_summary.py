"""Per-province summary of the joint experiments (Jilin: 18 eval farms; Fujian: all 37 farms), test = 2024 even months.
REGION=JL|FJ, SEEDSET=main (0-4) | rand (5 SeedSequence seeds, RSEED=1 / HOLDOFF).
Per model (seed mean of farm means): CRPS, MAE (ensemble median), RMSE (ensemble mean), cover80/90, energy score, VS;
paired CRPS / MAE / RMSE vs the reference model (env REF, default the full model J_SW_cdeaU_nt; REF=J_SW_cdea_car_nt for the CAR model): relative difference (+ = full better) with farm bootstrap and 7-day
date-block bootstrap CIs (per-day CRPS from the result files; MAE / RMSE farm bootstrap only), seeds won.
From the saved 50-member ensembles (selected models): daily-mean-power CRPS and variogram score at lag 6 / 12 h, paired vs full.
Deterministic paths of the MSE-trained controls (detresult_*.json): MAE / RMSE.
Output: <swode dir>/prov_summary_<REGION>_<SEEDSET>.json"""
import json, glob, re, os, collections, numpy as np
REG = os.environ.get('REGION', 'JL'); SS = os.environ.get('SEEDSET', 'main')
D = ('/shared_data_ssd3/liying/fujian_proto/output/proto/swode/' if REG == 'FJ' else
     '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/')
FARMS = list(range(37)) if REG == 'FJ' else [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
DROP = [int(x) for x in os.environ.get('FJDROP', '').split(',') if x]   # Fujian farms removed (separate output tree, env SUMDIR)
if REG == 'FJ' and DROP:
    FARMS = [f for f in FARMS if f not in DROP]; D = os.environ['SUMDIR'].rstrip('/') + '/'; assert 'drop' in D
NTAG = f'_{len(FARMS)}farms' if DROP else ''
if os.environ.get('ODDSUM') == '1':   # independent test on the 2024 odd months (odd_eval.py output tree)
    D = os.environ['SUMDIR'].rstrip('/') + '/'; assert 'odd' in D; NTAG += '_odd'
SEEDS = [0, 1, 2, 3, 4] if SS == 'main' else [271164688, 621370680, 1581198921, 1772121561, 1842263487]
FULL = os.environ.get('REF', 'J_SW_cdeaU_nt'); NB = 1000; rng = np.random.default_rng(0)
R = collections.defaultdict(dict)
for fn in glob.glob(D + 'result_f*_s*_roll_esw*_J_*.json'):
    m = re.match(r'.*result_f(\d+)_s(\d+)_roll_esw(_nt)?_(J_\w+)\.json', fn); f, s, nt, v = int(m[1]), int(m[2]), m[3] or '', m[4]
    if s not in SEEDS or f not in FARMS: continue
    d = json.load(open(fn)); k = v + '_roll_esw' + nt
    if k in d: R[(v + nt, s)][f] = d[k]
def seeds(v): return [s for s in SEEDS if (v, s) in R and all(f in R[(v, s)] for f in FARMS)]
DAYS = {f: np.load(D + f'testdays_f{f}.npy') for f in FARMS}
d0 = min(x.min() for x in DAYS.values()); UB = np.unique(np.concatenate([(DAYS[f] - d0) // 7 for f in FARMS]))


def paired(A, B, blocks=True):
    """A, B: dict farm -> per-day vector (seed-averaged) or farm -> scalar. relative % (sum A / sum B - 1), farm CI, date CI"""
    def stat(fs, bsel=None):
        na = nb = 0.0
        for f in fs:
            a, b = np.atleast_1d(A[f]), np.atleast_1d(B[f])
            if bsel is not None:
                bb = (DAYS[f] - d0) // 7; idx = np.concatenate([np.flatnonzero(bb == x) for x in bsel]); a, b = a[idx], b[idx]
            k = np.isfinite(a) & np.isfinite(b); na += a[k].sum(); nb += b[k].sum()
        return 100 * (na / nb - 1)
    pt = stat(FARMS); fb = [stat(list(rng.choice(FARMS, len(FARMS)))) for _ in range(NB)]
    out = dict(rel=pt, farm_ci=[float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))])
    if blocks:
        db = [stat(FARMS, rng.choice(UB, len(UB))) for _ in range(NB)]; out['date_ci'] = [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
    return out


res = {}
for v in sorted({k for k, _ in R}):
    ss = seeds(v)
    if not ss: continue
    r = dict(seeds=len(ss))
    for m in ('CRPS_15min', 'MAE_median', 'RMSE_mean', 'cover80', 'cover90', 'ES', 'VS_p0.5', 'spread_skill'):
        try: r[m] = float(np.mean([np.mean([R[(v, s)][f][m] for f in FARMS]) for s in ss]))
        except (KeyError, TypeError): pass
    com = [s for s in ss if s in seeds(FULL)]
    if v != FULL and com:
        pdc = lambda w: {f: np.mean([np.array([R[(w, s)][f]['_per_day_crps'].get(str(int(x)), np.nan) for x in DAYS[f]], float) for s in com], 0) for f in FARMS}
        r['CRPS_vs_full'] = paired(pdc(v), pdc(FULL))
        for m in ('MAE_median', 'RMSE_mean'):
            sc = lambda w: {f: np.mean([R[(w, s)][f][m] for s in com]) for f in FARMS}
            r[m + '_vs_full'] = paired(sc(v), sc(FULL), blocks=False)
        r['seeds_full_better'] = int(sum(np.mean([R[(v, s)][f]['CRPS_15min'] for f in FARMS]) > np.mean([R[(FULL, s)][f]['CRPS_15min'] for f in FARMS]) for s in com))
        r['n_common'] = len(com)
    res[v] = r

# ensemble-based joint metrics for selected models
def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1); i = np.arange(1, M + 1).reshape((1, M) + (1,) * (E.ndim - 2))
    b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1)); r = a - 0.5 * b; r[~np.isfinite(o)] = np.nan; return r
def ens_metrics(tag, s, f):
    p = D + f'ens_f{f}_{tag}_s{s}.npy'
    if not os.path.exists(p): return None
    E = np.load(p).astype(np.float32); o = np.load(D + f'testobs_f{f}.npy').astype(np.float32); out = {}
    full = np.isfinite(o).all(1); d = fcrps(E.mean(-1, keepdims=True), o.mean(-1, keepdims=True))[:, 0]; d[~full] = np.nan; out['dailyCRPS'] = d
    for k, L in (('6h', 24), ('12h', 48)):
        vo = np.abs(o[:, L:] - o[:, :-L]) ** 0.5; ve = (np.abs(E[..., L:] - E[..., :-L]) ** 0.5).mean(1); out['VS_' + k] = np.nanmean((vo - ve) ** 2, 1)
    return out
ENS = {'J_SW_cdeaU_nt': 'J_SW_cdeaU_roll_esw_nt', 'J_SW_cdea_car_nt': 'J_SW_cdea_car_roll_esw_nt', 'J_SW_cdea_nt': 'J_SW_cdea_roll_esw_nt', 'J_SW_cdeaU_nb_nt': 'J_SW_cdeaU_nb_roll_esw_nt',
       'J_SW_cdea_bt_nt': 'J_SW_cdea_bt_roll_esw_nt', 'J_HET': 'J_HET_roll_esw', 'J_QR': 'J_QR_roll_esw', 'J_WODE_cop': 'J_WODE_cop_roll_esw',
       'J_CDIF': 'J_CDIF_roll_esw', 'J_CDEdet_cop_nt': 'J_CDEdet_cop_roll_esw_nt', 'J_GRUlin_cop_nt': 'J_GRUlin_cop_roll_esw_nt',
       'J_GRUhr_cop_nt': 'J_GRUhr_cop_roll_esw_nt', 'J_WODEa_cop_nt': 'J_WODEa_cop_roll_esw_nt', 'J_TS_Transformer_cop_nt': 'J_TS_Transformer_cop_roll_esw_nt',
       'J_TS_TCN_cop_nt': 'J_TS_TCN_cop_roll_esw_nt', 'J_DARc': 'J_DARc_roll_esw'}
EM = {}
for name, tag in ENS.items():
    ss = [s for s in SEEDS if all(os.path.exists(D + f'ens_f{f}_{tag}_s{s}.npy') for f in FARMS)]
    if not ss: continue
    EM[name] = {(s, f): ens_metrics(tag, s, f) for s in ss for f in FARMS}
for name in EM:
    ss = sorted({s for s, _ in EM[name]}); r = res.setdefault(name, {})
    for k in ('dailyCRPS', 'VS_6h', 'VS_12h'):
        r[k] = float(np.mean([np.nanmean(np.concatenate([EM[name][(s, f)][k] for f in FARMS])) for s in ss]))
    if name != FULL and FULL in EM:
        com = [s for s in ss if any(x == s for x, _ in EM[FULL])]
        for k in ('dailyCRPS', 'VS_12h'):
            av = lambda w: {f: np.nanmean(np.stack([EM[w][(s, f)][k] for s in com]), 0) for f in FARMS}
            r[k + '_vs_full'] = paired(av(name), av(FULL))

det = {}
for v in ('J_GRUlin', 'J_GRUhr', 'J_GRUH', 'J_CDEdet', 'J_WODEd', 'J_WODEa', 'J_TS_Transformer', 'J_TS_TFT', 'J_TS_TiDE', 'J_TS_TimeXer', 'J_TS_DLinear', 'J_TS_NBEATSx', 'J_TS_TCN'):
    fs = [D + f'detresult_{v}_roll_esw_nt_s{s}.json' for s in SEEDS]; fs = [p for p in fs if os.path.exists(p)]
    fs = [p for p in fs if all(str(f) in json.load(open(p)) for f in FARMS)]
    if fs: det[v] = dict(seeds=len(fs), MAE=float(np.mean([np.mean([json.load(open(p))[str(f)]['MAE'] for f in FARMS]) for p in fs])),
                         RMSE=float(np.mean([np.mean([json.load(open(p))[str(f)]['RMSE'] for f in FARMS]) for p in fs])))
json.dump(dict(region=REG, seedset=SS, farms=len(FARMS), models=res, deterministic=det), open(D + f'prov_summary_{REG}_{SS}' + ('' if FULL == 'J_SW_cdeaU_nt' else '_ref_' + FULL) + NTAG + '.json', 'w'), indent=1)
ci = lambda x, k: f"{x['rel']:+6.2f} [{x['farm_ci'][0]:+.2f},{x['farm_ci'][1]:+.2f}]" + (f" [{x['date_ci'][0]:+.2f},{x['date_ci'][1]:+.2f}]" if 'date_ci' in x else '')
print(f'{REG} {SS} farms {len(FARMS)}' + (f' (dropped {DROP})' if DROP else ''))
for v, r in sorted(res.items(), key=lambda kv: kv[1].get('CRPS_15min', 9)):
    if 'CRPS_15min' not in r: continue
    s = f"{v:28s} n{r['seeds']} CRPS {r['CRPS_15min']:.5f} MAE {r['MAE_median']:.5f} RMSE {r['RMSE_mean']:.5f} cov80 {r.get('cover80', np.nan):.3f}"
    if 'dailyCRPS' in r: s += f" day {r['dailyCRPS']:.5f} VS12 {r['VS_12h']:.5f}"
    print(s)
    if 'CRPS_vs_full' in r: print(f"{'':30s}CRPS {ci(r['CRPS_vs_full'], 0)}  MAE {ci(r['MAE_median_vs_full'], 0)}  win {r['seeds_full_better']}/{r['n_common']}"
                                  + (f"  day {ci(r['dailyCRPS_vs_full'], 0)}" if 'dailyCRPS_vs_full' in r else ''))
for v, r in det.items(): print(f'det {v:18s} n{r["seeds"]} MAE {r["MAE"]:.5f} RMSE {r["RMSE"]:.5f}')
