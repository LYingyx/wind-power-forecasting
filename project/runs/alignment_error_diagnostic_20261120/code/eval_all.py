"""Paired evaluation of all single-farm S-WODE / latent / autonomous-drift / unified-SDE-matrix experiments (2024 even months).
For a pair (A, B) of ensemble files ens_f<farm>_<name>.npy: farms where both exist, farm-days with complete observations;
relative CRPS_15min difference (A - B) / B with a day-block bootstrap 95% CI (all farms of a day resampled together),
farms won, CRPS by lead block (0-3 h, 3-12 h, 12-24 h), MAE / RMSE of the ensemble mean, 80% coverage and width.
Seed-averaged comparison: the per-farm-day CRPS is averaged over seeds before the bootstrap.
usage: python3 eval_all.py  -> output/proto/swode/eval_all.json + printed tables"""
import json, os, glob, re
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get('PROTO_OUT', '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output'))
R = OUT / 'proto/swode'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
BLK = {'0-3h': slice(0, 12), '3-12h': slice(12, 48), '12-24h': slice(48, 96)}
OBS = {f: np.load(R / f'testobs_f{f}.npy').astype(np.float64) for f in FARMS}
DAYS = {f: np.load(R / f'testdays_f{f}.npy') for f in FARMS}
FULL = {f: np.isfinite(OBS[f]).all(1) for f in FARMS}
_cache = {}


def fair_crps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); b = np.zeros_like(a)
    for i in range(M - 1): b += np.abs(E[:, i:i + 1] - E[:, i + 1:]).sum(1)
    return a - b / (M * (M - 1))


def stats(f, name):
    """per farm-day arrays (complete days only) or None"""
    k = (f, name)
    if k not in _cache:
        p = R / f'ens_f{f}_{name}.npy'
        if not p.exists(): _cache[k] = None
        else:
            E = np.load(p).astype(np.float64)[FULL[f]]; o = OBS[f][FULL[f]]; c = fair_crps(E, o); m = E.mean(1)
            lo, hi = np.quantile(E, 0.1, 1), np.quantile(E, 0.9, 1)
            d = dict(crps=c.mean(1), ae=np.abs(m - o).mean(1), se=((m - o) ** 2).mean(1), cov=((o >= lo) & (o <= hi)).mean(1), wid=(hi - lo).mean(1))
            for b, sl in BLK.items(): d[b] = c[:, sl].mean(1)
            _cache[k] = d
    return _cache[k]


def boot(A, B, days, nb=2000):
    rng = np.random.default_rng(0); ud = np.unique(days); by = {d: np.flatnonzero(days == d) for d in ud}
    rel = lambda ix: A[ix].mean() / B[ix].mean() - 1
    bs = [rel(np.concatenate([by[d] for d in rng.choice(ud, len(ud))])) for _ in range(nb)]
    return float(rel(np.arange(len(A)))), [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def compare(As, Bs):
    """As, Bs: list of names (seeds) -> averaged over seeds per farm-day"""
    fs = [f for f in FARMS if all(stats(f, n) is not None for n in As + Bs)]
    if not fs: return None
    def cat(names, key): return np.concatenate([np.mean([stats(f, n)[key] for n in names], 0) for f in fs])
    days = np.concatenate([DAYS[f][FULL[f]] for f in fs])
    A, B = cat(As, 'crps'), cat(Bs, 'crps'); rd, ci = boot(A, B, days)
    won = sum(np.mean([stats(f, n)['crps'].mean() for n in As]) < np.mean([stats(f, n)['crps'].mean() for n in Bs]) for f in fs)
    out = dict(n_farms=len(fs), rel=rd, ci=ci, won=int(won), CRPS_A=float(A.mean()), CRPS_B=float(B.mean()),
               MAE_A=float(cat(As, 'ae').mean()), MAE_B=float(cat(Bs, 'ae').mean()),
               RMSE_A=float(np.sqrt(cat(As, 'se').mean())), RMSE_B=float(np.sqrt(cat(Bs, 'se').mean())),
               cover80_A=float(cat(As, 'cov').mean()), width80_A=float(cat(As, 'wid').mean()))
    for b in BLK: out['rel_' + b] = float(cat(As, b).mean() / cat(Bs, b).mean() - 1)
    return out


RES = {}


def show(title, pairs):
    print(f'\n### {title}')
    print(f"{'A':28s} {'B':22s} {'n':>2s} {'relCRPS':>8s} {'95% CI':>17s} {'won':>5s} {'CRPS_A':>7s} {'MAE_A':>7s} {'MAE_B':>7s}"
          f" {'RMSE_A':>7s} {'RMSE_B':>7s} {'cov80':>6s} {'0-3h':>7s} {'3-12h':>7s} {'12-24h':>7s}")
    for a, b in pairs:
        As, Bs = (a if isinstance(a, list) else [a]), (b if isinstance(b, list) else [b])
        r = compare(As, Bs); la = (a if isinstance(a, str) else a[0].replace('_s0', '_s*'))[:28]; lb = (b if isinstance(b, str) else b[0].replace('_s0', '_s*'))[:22]
        if r is None: print(f'{la:28s} {lb:22s}  (missing)'); continue
        RES[f'{la} vs {lb}'] = r
        print(f"{la:28s} {lb:22s} {r['n_farms']:2d} {r['rel'] * 100:+7.2f}% [{r['ci'][0] * 100:+6.2f},{r['ci'][1] * 100:+6.2f}] {r['won']:2d}/{r['n_farms']:<2d}"
              f" {r['CRPS_A']:7.4f} {r['MAE_A']:7.4f} {r['MAE_B']:7.4f} {r['RMSE_A']:7.4f} {r['RMSE_B']:7.4f} {r['cover80_A']:6.3f}"
              + ''.join(f" {r['rel_' + b] * 100:+6.2f}%" for b in BLK))


REF = 'SW_roll_infl_s0'
I = lambda v, s=0: f'{v}_roll_infl_s{s}'
# 1. latent family / OU trend U_t
show('latent unified SDE family and OU stochastic trend (seed 0, vs SW_roll_infl)',
     [(I(v), REF) for v in ('SW_latent', 'SW_lat_b0', 'SW_lat_cH', 'SW_lat_U', 'SW_lat_Uonly', 'SW_lat_scratch', 'SW_U')])
show('U_t / b / c_H / pretraining effects (paired, seed 0)',
     [(I('SW_lat_U'), I('SW_lat_cH')), (I('SW_lat_Uonly'), I('SW_lat_U')), (I('SW_lat_b0'), I('SW_latent')), (I('SW_lat_cH'), I('SW_latent')),
      (I('SW_lat_scratch'), I('SW_lat_cH')), (I('SW_U'), REF)])
# 2. autonomous drift in WODE stage 1
show('autonomous power-evolution term a(.)dt in stage 1 (seed 0)',
     [(I(f'SW_A{a}'), REF) for a in ('zH', 'z', 'lin', 'zc')] + [(f'WODE_cop_A{a}_roll_s0', 'WODE_cop_roll_s0') for a in ('zH', 'z', 'lin', 'zc', 'zHt', 'zHct')])
# 3. unified SDE matrix
MX = ['U_S0', 'U_S1', 'U_S3', 'U_S4', 'U_lam0', 'U_lam0.1', 'U_lam1', 'U_es', 'U_AB', 'U_AC', 'U_scr', 'U_W1', 'U_W0', 'U_dz32', 'U_h128', 'HET', 'GEN', 'GEN_es']
show('unified SDE matrix vs U_ref (seed 0, inflated)', [(I(v), I('U_ref')) for v in MX])
show('unified SDE matrix vs SW_roll_infl (seed 0, inflated)', [(I(v), REF) for v in ['U_ref'] + MX])
show('unified SDE matrix, raw (no inflation) vs U_ref raw', [(f'{v}_roll_s0', 'U_ref_roll_s0') for v in MX])
# 4. extra seeds for the power-space variants
SV = ['SW_buH', 'SW_cH', 'SW_M8', 'SW_bu', 'SW_e2e']
for s in (1, 2):
    show(f'power-space variants, seed {s} vs SW_roll_infl seed {s}', [(I(v, s), I('SW', s)) for v in SV])
show('power-space variants, mean over seeds 0-2 vs SW_roll_infl mean over seeds 0-2',
     [([I(v, s) for s in (0, 1, 2)], [I('SW', s) for s in (0, 1, 2)]) for v in SV])
show('SW_e2e per seed and mean over seeds 0-4 vs SW_roll_infl',
     [(I('SW_e2e', s), I('SW', s)) for s in range(5)] + [([I('SW_e2e', s) for s in range(5)], [I('SW', s) for s in range(5)])])

# 5. mechanism test of the autonomous term: strict pure CDE (pointwise hourly knots, no lead / hour channels -> dH = 0 when
#    the weather is constant), controls with time channels (pw) and BiLSTM without time channels (nt)
show('autonomous term on the strict pure CDE and controls (seed 0)',
     [(f'WODE_cop_A{a}_roll_nt_pw_s0', 'WODE_cop_roll_nt_pw_s0') for a in ('zH', 'zHt', 'z', 'lin')] +
     [('SW_AzHt_roll_nt_pw_infl_s0', 'SW_roll_nt_pw_infl_s0'), ('WODE_cop_AzHt_roll_pw_s0', 'WODE_cop_roll_pw_s0'),
      ('WODE_cop_AzHt_roll_nt_s0', 'WODE_cop_roll_nt_s0'), ('WODE_cop_roll_nt_pw_s0', 'WODE_cop_roll_s0'),
      ('WODE_cop_roll_pw_s0', 'WODE_cop_roll_s0'), ('WODE_cop_roll_nt_s0', 'WODE_cop_roll_s0'), ('SW_roll_nt_pw_infl_s0', REF)])
MECH = {}
for fp in glob.glob(str(R / 'result_f*_s0_roll*.json')):
    f = int(re.search(r'result_f(\d+)_s0', fp).group(1))
    for k, v in json.load(open(fp)).items():
        if k.startswith('diag_') and isinstance(v, dict) and 'MAE_blk' in v: MECH.setdefault(k[5:], {})[f] = v
print('\n### stage-1 mechanism diagnostics (mean over farms): MAE by lead block, frozen-weather drift 3/12/24 h, |a|/|F dH|')
for k in sorted(MECH):
    L = list(MECH[k].values()); g = lambda a, b: np.mean([x[a][b] for x in L])
    RES['mech_' + k] = dict(n=len(L), MAE_blk={b: g('MAE_blk', b) for b in BLK}, frozen={h: g('frozen_drift', h) for h in ('3h', '12h', '24h')},
                            ratio=float(np.mean([x['norm_a'] / x['norm_cde'] for x in L])) if 'norm_a' in L[0] else None)
    print(f"{k:22s} n={len(L):2d} MAE " + ' / '.join(f"{g('MAE_blk', b):.4f}" for b in BLK) + '  frozen ' + ' / '.join(f"{g('frozen_drift', h):.3f}" for h in ('3h', '12h', '24h'))
          + (f"  |a|/|FdH| {RES['mech_' + k]['ratio']:.2f}" if RES['mech_' + k]['ratio'] is not None else ''))
# 6. direct power-space CDE-SDE (M3) and the anchored latent SDE (M5) against M0 (SW, SW_e2e), M1 (U_*), M2 (SW_free)
M3 = [I('SW_cdea'), I('SW_cde'), I('SW_cdea_c')]
show('M3 / M5, seed 0', [(m, REF) for m in M3] + [(I('SW_cdea'), I('SW_e2e')), (I('SW_cdea'), I('SW_free')), (I('SW_cde'), I('SW_cdea')),
     (I('SW_cdea_c'), I('SW_cdea')), (I('U_anc'), I('U_ref')), (I('U_scr_anc'), I('U_scr')), (I('U_anc'), REF), (I('U_scr_anc'), REF), (I('SW_cdea'), I('U_scr_anc')),
     (I('U_ancd'), I('U_ref')), (I('U_scr_ancd'), I('U_scr')), (I('U_ancd'), REF), (I('U_scr_ancd'), REF), (I('U_ancd'), I('U_anc'))])
SS = lambda v, ss=(0, 1, 2): [I(v, s) for s in ss]
show('M3 / M5 / SW_free, mean over seeds 0-2', [(SS(v), SS('SW')) for v in ('SW_cdea', 'SW_cde', 'SW_cdea_c', 'SW_free', 'SW_e2e', 'U_anc', 'U_scr_anc', 'U_ancd', 'U_scr_ancd', 'U_ref', 'U_scr')]
     + [(SS('SW_cdea'), SS('SW_e2e')), (SS('SW_cdea'), SS('SW_free')), (SS('SW_cde'), SS('SW_cdea')), (SS('U_anc'), SS('U_ref')), (SS('U_scr_anc'), SS('U_scr')), (SS('U_ancd'), SS('U_ref')), (SS('U_scr_ancd'), SS('U_scr')), (SS('U_scr_ancd'), SS('SW_e2e'))])
show('latent matrix winners, mean over seeds 0-2 vs U_ref', [(SS(v), SS('U_ref')) for v in ('U_scr', 'HET', 'U_W1', 'U_AC', 'U_dz32', 'U_lam0.1', 'U_lam0', 'U_h128')])

# 7. joint training on the 53-farm cluster, evaluated per farm on the single-farm protocol (18 evaluation farms)
JP = [('J_SW', 'SW'), ('J_SW_e2e', 'SW_e2e'), ('J_SW_free', 'SW_free'), ('J_SW_cdea', 'SW_cdea'), ('J_SW_ft', 'SW_e2e')]
show('joint (53 farms) vs single-farm counterpart, seed 0', [(I(a), I(b)) for a, b in JP] + [(I(a), REF) for a, _ in JP]
     + [('J_WODE_cop_roll_s0', 'WODE_cop_roll_s0'), (I('J_SW_ft'), I('J_SW_e2e'))])
show('joint vs single-farm, mean over seeds 0-2', [(SS(a), SS(b)) for a, b in JP] + [(SS(a), SS('SW')) for a, _ in JP]
     + [([f'J_WODE_cop_roll_s{s}' for s in (0, 1, 2)], [f'WODE_cop_roll_s{s}' for s in (0, 1, 2)]), (SS('J_SW_ft'), SS('J_SW_e2e'))])

# deterministic stage-1 (MSE) paths: test MAE / RMSE per farm from the result files
det = {}
for fp in glob.glob(str(R / 'result_f*_s0_roll*.json')):
    f = int(re.search(r'result_f(\d+)_s0', fp).group(1))
    for k, v in json.load(open(fp)).items():
        if k.startswith('stage1_') and isinstance(v, dict) and 'test_MAE' in v: det.setdefault(k, {})[f] = (v['test_MAE'], v['test_RMSE'])
    for k, v in json.load(open(fp)).items():
        if k.startswith(('U_', 'HET')) and k.endswith('_roll') and isinstance(v, dict) and 'stageA_test' in v:
            det.setdefault('stageA_' + k, {})[f] = (v['stageA_test']['MAE'], v['stageA_test']['RMSE'])
print('\n### deterministic stage 1 (MSE): mean test MAE / RMSE over common farms vs stage1_learned (pure CDE)')
base = det.get('stage1_learned', {})
for k in sorted(det):
    fs = [f for f in det[k] if f in base]
    if not fs: continue
    ma, ra = np.mean([det[k][f][0] for f in fs]), np.mean([det[k][f][1] for f in fs]); mb, rb = np.mean([base[f][0] for f in fs]), np.mean([base[f][1] for f in fs])
    w = sum(det[k][f][0] < base[f][0] for f in fs)
    RES['det_' + k] = dict(n=len(fs), MAE=ma, RMSE=ra, MAE_base=mb, RMSE_base=rb, mae_won=w)
    print(f'{k:28s} n={len(fs):2d} MAE {ma:.4f} ({(ma / mb - 1) * 100:+.2f}%)  RMSE {ra:.4f} ({(ra / rb - 1) * 100:+.2f}%)  MAE better {w}/{len(fs)}')
# step-size check of U_ref
sc = []
for fp in glob.glob(str(R / 'result_f*_s0_roll_U_ref.json')):
    v = json.load(open(fp)).get('U_ref_roll', {})
    if 'stepcheck' in v: sc.append([v['CRPS_15min'], v['stepcheck']['nsub6']['CRPS_15min'], v['stepcheck']['nsub12']['CRPS_15min']])
if sc:
    sc = np.array(sc); print(f'\nU_ref step check (n={len(sc)}): CRPS nsub3 {sc[:, 0].mean():.4f}  nsub6 {sc[:, 1].mean():.4f}  nsub12 {sc[:, 2].mean():.4f}')
    RES['stepcheck'] = sc.mean(0).tolist()
(R / 'eval_all.json').write_text(json.dumps(RES, indent=1) + '\n')
