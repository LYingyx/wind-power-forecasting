"""Paired comparison of ASTAFN (deterministic; per farm-day MAE = CRPS) with single-farm S-WODE and baselines
on the 18 S-WODE farms, common cleaned test farm-days (daily 23:00 BJT protocol, 2024 even months).
Same statistic as swode_summary.py: relative CRPS_15min difference, day-block bootstrap 95% CI, farms won.
usage: python astafn_vs_swode.py <tag> [<tag> ...]   (first tag = reference for ASTAFN-vs-ASTAFN pairs; tag 'single' = 18 single-farm models)"""
import json, sys, glob, re
import numpy as np
from common import *

FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
REFS = ['SW_roll_infl', 'SW_roll', 'SW', 'WODE_cop_roll', 'WODE_cop', 'SW_e2e_roll_infl', 'SW_free_roll_infl']
R = OUT / 'proto/swode'


def load_pd():
    pd = {}   # model -> farm -> day -> list over seeds
    for f in glob.glob(str(R / 'result_f*_s*.json')):
        farm, seed = map(int, re.search(r'result_f(\d+)_s(\d+)', f).groups())
        for k, v in json.load(open(f)).items():
            if k in REFS and isinstance(v, dict):
                for d, c in v['_per_day_crps'].items(): pd.setdefault(k, {}).setdefault(farm, {}).setdefault(int(d), {})[seed] = c
    for farm in FARMS:
        for fn, k, nm in [(f'result_GH_f{farm}_pf.json', f'GH_f{farm}_cop', 'GH_cop'), (f'result_QR_f{farm}_pf.json', f'QR_f{farm}_cop', 'QR_cop')]:
            p = OUT / 'proto' / fn
            if p.exists():
                d = json.load(open(p))
                if k in d:
                    for dd, c in d[k]['_per_day_crps'].items(): pd.setdefault(nm, {}).setdefault(farm, {}).setdefault(int(dd), {})[0] = c
    return {m: {f: {d: float(np.mean(list(s.values()))) for d, s in dm.items()} for f, dm in fm.items()} for m, fm in pd.items()}


def paired(A, B, rng=np.random.default_rng(0), nb=2000):
    rows = np.array([(d, f, A[f][d], B[f][d]) for f in FARMS if f in A and f in B for d in set(A[f]) & set(B[f])])
    days = np.unique(rows[:, 0]); by = {d: rows[rows[:, 0] == d] for d in days}
    rel = lambda r: (r[:, 2].mean() - r[:, 3].mean()) / r[:, 3].mean()
    bs = [rel(np.concatenate([by[d] for d in rng.choice(days, len(days))])) for _ in range(nb)]
    win = sum(rows[rows[:, 1] == f, 2].mean() < rows[rows[:, 1] == f, 3].mean() for f in np.unique(rows[:, 1]))
    return dict(rel_diff=float(rel(rows)), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], A_mean=float(rows[:, 2].mean()),
                B_mean=float(rows[:, 3].mean()), n_farm_days=len(rows), farms_won=int(win), n_farms=len(np.unique(rows[:, 1])))


if __name__ == '__main__':
    O = OUT / 'astafn'; meta = np.load(O / 'JILIN/meta.npz'); farms = list(meta['farms']); days = meta['days_test']
    lab = np.load(O / 'JILIN/test.npz')['obs_fut'][..., 0]
    PD = load_pd(); res = {}; AST = {}
    for tag in sys.argv[1:]:
        if tag.startswith('single'):   # 18 single-farm models (N=1; single = k 2, single_k<k>), each [S, L, 1], placed in their farm column
            P = np.full_like(lab, np.nan)
            for f in FARMS: P[:, :, farms.index(f)] = np.load(O / 'save' / f'test_pred_{tag}_f{f}.npy')[:, :, 0]
        else:
            P = np.load(O / 'save' / f'test_pred_{tag}.npy')
        A = {}
        for f in FARMS:
            j = farms.index(f); e = np.abs(P[:, :, j] - lab[:, :, j])
            A[f] = {int(days[i]): float(e[i].mean()) for i in range(len(days)) if np.isfinite(e[i]).all()}
        AST[tag] = A
        J = np.array([farms.index(f) for f in FARMS]); e = (P[:, :, J] - lab[:, :, J]); e = e[np.isfinite(e)]
        res[f'ASTAFN_{tag}_18farms'] = dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))))
        print(f"ASTAFN_{tag} on 18 farms: RMSE {res[f'ASTAFN_{tag}_18farms']['RMSE']:.4f} MAE {res[f'ASTAFN_{tag}_18farms']['MAE']:.4f}")
        for ref in REFS + ['GH_cop', 'QR_cop']:
            if ref in PD:
                r = paired(PD[ref], A); res[f'{ref}_vs_ASTAFN_{tag}'] = r
                print(f"{ref:14s} vs ASTAFN_{tag:9s} CRPS {r['A_mean']:.4f} vs {r['B_mean']:.4f}  rel {r['rel_diff']*100:+6.2f}% "
                      f"CI [{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]  won {r['farms_won']}/{r['n_farms']}  n={r['n_farm_days']}")
    for a in AST:
        for b in AST:
            if a != b and b == sys.argv[1]:
                r = paired(AST[a], AST[b]); res[f'ASTAFN_{a}_vs_ASTAFN_{b}'] = r
                print(f"ASTAFN_{a:9s} vs ASTAFN_{b:9s} MAE {r['A_mean']:.4f} vs {r['B_mean']:.4f}  rel {r['rel_diff']*100:+6.2f}% "
                      f"CI [{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]  won {r['farms_won']}/{r['n_farms']}  n={r['n_farm_days']}")
    save_json('astafn/vs_swode.json', res)
