"""Summarise single-farm S-WODE experiments and per-farm baselines.
Inputs (output/proto): swode/result_f<farm>_s<seed>[_roll][_A|_B|_C].json, result_{GH,QR,DAR_c1_p0.3_ms}_f<farm>_pf.json
Per model: metrics averaged over farms (seeds averaged first); paired comparison on common test farm-days
(per-day CRPS_15min), relative difference vs reference, day-block bootstrap 95% CI, farms won.
Output: output/proto/swode/summary.json and a printed table."""
import json, glob, re, os
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get('PROTO_OUT', '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output'))
P = OUT / 'proto'; R = P / 'swode'
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
MET = ['CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'MAE_median', 'cover80', 'width80', 'cover90', 'ES', 'VS_p0.5', 'spread_skill']

runs = {}   # model -> farm -> list of result dicts (seeds)
for f in sorted(glob.glob(str(R / 'result_f*_s*.json'))):
    m = re.search(r'result_f(\d+)_s(\d+)', f); farm, seed = int(m.group(1)), int(m.group(2))
    d = json.loads(Path(f).read_text())
    for k, v in d.items():
        if k.startswith('_') or k.startswith('stage1') or not isinstance(v, dict) or 'CRPS_15min' not in v: continue
        runs.setdefault(k, {}).setdefault(farm, {})[seed] = v      # one entry per (model, farm, seed)
for farm in FARMS:
    for fn, keys in [(f'result_GH_f{farm}_pf.json', {f'GH_f{farm}_cop': 'GH_cop'}),
                     (f'result_QR_f{farm}_pf.json', {f'QR_f{farm}_cop': 'QR_cop'}),
                     (f'result_DAR_c1_p0.3_ms_f{farm}_pf.json', {f'DAR_c1_p0.3_ms_f{farm}_infl': 'DAR_ms_infl'})]:
        p = P / fn
        if not p.exists(): continue
        d = json.loads(p.read_text())
        for k, nm in keys.items():
            if k in d: runs.setdefault(nm, {}).setdefault(farm, {})[0] = d[k]


def seed_mean(lst):
    out = {}
    for k in MET:
        vals = [r[k] for r in lst if k in r]
        if vals: out[k] = float(np.mean(vals))
    inc = [r['std_15min_increment']['scen'] / r['std_15min_increment']['obs'] for r in lst if 'std_15min_increment' in r]
    if inc: out['inc_std_ratio'] = float(np.mean(inc))
    ac = [r['autocorr_dev']['lag180min'] for r in lst if 'autocorr_dev' in r]
    if ac: out['ac3h_scen'] = float(np.mean([a['scen'] for a in ac])); out['ac3h_obs'] = float(np.mean([a['obs'] for a in ac]))
    pd = {}
    for r in lst:
        for d, v in r.get('_per_day_crps', {}).items(): pd.setdefault(int(d), []).append(v)
    out['_pd'] = {d: float(np.mean(v)) for d, v in pd.items()}
    out['n_seeds'] = len(lst)
    return out


S = {m: {f: seed_mean(list(l.values())) for f, l in fm.items()} for m, fm in runs.items()}
summary = {'models': {}, 'paired': {}}
for m, fm in S.items():
    farms = sorted(fm)
    row = {k: float(np.mean([fm[f][k] for f in farms if k in fm[f]])) for k in MET + ['inc_std_ratio', 'ac3h_scen', 'ac3h_obs'] if any(k in fm[f] for f in farms)}
    row['n_farms'] = len(farms); row['n_seeds'] = int(np.mean([fm[f]['n_seeds'] for f in farms]))
    summary['models'][m] = row


def paired(a, b, B=2000, rng=np.random.default_rng(0)):
    """relative CRPS difference (a - b) / b on common farm-days; bootstrap over days (all farms of a day together)"""
    rows = []
    for f in FARMS:
        if f in S.get(a, {}) and f in S.get(b, {}):
            da, db = S[a][f]['_pd'], S[b][f]['_pd']
            for d in set(da) & set(db):
                if np.isfinite(da[d]) and np.isfinite(db[d]): rows.append((d, f, da[d], db[d]))
    if not rows: return None
    rows = np.array(rows); days = np.unique(rows[:, 0])
    rel = lambda r: (r[:, 2].mean() - r[:, 3].mean()) / r[:, 3].mean()
    by = {d: rows[rows[:, 0] == d] for d in days}
    bs = [rel(np.concatenate([by[d] for d in rng.choice(days, len(days))])) for _ in range(B)]
    farms = np.unique(rows[:, 1]); win = sum(rows[rows[:, 1] == f, 2].mean() < rows[rows[:, 1] == f, 3].mean() for f in farms)
    return dict(rel_diff=float(rel(rows)), ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                n_farm_days=int(len(rows)), farms_won=int(win), n_farms=int(len(farms)))


refs = [m for m in ('GH_cop', 'QR_cop', 'DAR_ms_infl', 'WODE_cop', 'WODE_cop_roll', 'SW_const', 'SW', 'SW_roll', 'SW_roll_infl') if m in S]
for a in S:
    for b in refs:
        if a != b:
            r = paired(a, b)
            if r: summary['paired'][f'{a}_vs_{b}'] = r
(R / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
cols = ['CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'cover80', 'cover90', 'ES', 'VS_p0.5', 'inc_std_ratio', 'ac3h_scen']
print(f"{'model':22s}" + ''.join(f'{c[:11]:>12s}' for c in cols) + '  farms seeds')
for m, row in sorted(summary['models'].items(), key=lambda x: x[1].get('CRPS_15min', 9)):
    print(f'{m:22s}' + ''.join(f"{row.get(c, float('nan')):12.4f}" for c in cols) + f"  {row['n_farms']:5d} {row['n_seeds']:5d}")
for k, v in summary['paired'].items():
    if k.startswith('SW') and (k.endswith('_vs_GH_cop') or k.endswith('_vs_QR_cop') or k.endswith('_vs_SW') or k.endswith('_vs_SW_roll') or k.endswith('_vs_SW_roll_infl')):
        print(f"{k:34s} rel {v['rel_diff']*100:+6.2f}%  CI [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]  won {v['farms_won']}/{v['n_farms']}  n={v['n_farm_days']}")
