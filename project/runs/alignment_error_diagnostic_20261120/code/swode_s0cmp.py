"""Seed-0 paired comparison of SW_e2e / SW_free / SW_free_pre with SW_roll(_infl); stage-1 WODE point accuracy before/after joint fine-tuning.
Run from the run root: python3 code/swode_s0cmp.py"""
import json,glob,re,numpy as np
from pathlib import Path
R=Path('output/proto/swode'); FARMS=[0,2,3,4,6,8,10,11,12,14,15,17,19,22,26,27,37,46]
runs={}; st1={}
for f in glob.glob(str(R/'result_f*_s0*.json')):
    farm=int(re.search(r'result_f(\d+)_s0',f).group(1)); d=json.load(open(f))
    for k,v in d.items():
        if k=='stage1_e2e': st1.setdefault(farm,{}).update(e2e=v)
        elif k=='stage1_learned' and '_roll_E' in f: st1.setdefault(farm,{})['orig']=v
        elif isinstance(v,dict) and 'CRPS_15min' in v: runs.setdefault(k,{})[farm]=v
def pd(m,f): return {int(d):x for d,x in runs[m][f]['_per_day_crps'].items()}
def paired(a,b,B=2000,rng=np.random.default_rng(0)):
    rows=[(d,f,pd(a,f)[d],pd(b,f)[d]) for f in FARMS for d in set(pd(a,f))&set(pd(b,f))]
    rows=np.array(rows); days=np.unique(rows[:,0]); by={d:rows[rows[:,0]==d] for d in days}
    rel=lambda r:(r[:,2].mean()-r[:,3].mean())/r[:,3].mean()
    bs=[rel(np.concatenate([by[d] for d in rng.choice(days,len(days))])) for _ in range(B)]
    win=sum(rows[rows[:,1]==f,2].mean()<rows[rows[:,1]==f,3].mean() for f in FARMS)
    return f"{rel(rows)*100:+.2f}% [{np.quantile(bs,.025)*100:+.2f},{np.quantile(bs,.975)*100:+.2f}] won {win}/18"
ms=['SW_roll','SW_roll_infl','SW_e2e_roll','SW_e2e_roll_infl','SW_free_roll','SW_free_roll_infl','SW_free_pre_roll','SW_free_pre_roll_infl','WODE_cop_roll']
for m in ms:
    r=runs[m]; g=lambda k:np.mean([r[f][k] for f in FARMS])
    ac=np.mean([r[f]['autocorr_dev']['lag180min']['scen'] for f in FARMS]); aco=np.mean([r[f]['autocorr_dev']['lag180min']['obs'] for f in FARMS])
    inc=np.mean([r[f]['std_15min_increment']['scen']/r[f]['std_15min_increment']['obs'] for f in FARMS])
    print(f"{m:24s} CRPS {g('CRPS_15min'):.4f} RMSE {g('RMSE_mean'):.4f} MAEmed {g('MAE_median'):.4f} c80 {g('cover80'):.3f} c90 {g('cover90'):.3f} ES {g('ES'):.4f} inc {inc:.2f} ac3h {ac:.3f}/{aco:.3f}")
for a,b in [('SW_e2e_roll','SW_roll'),('SW_e2e_roll_infl','SW_roll_infl'),('SW_free_roll','SW_roll'),('SW_free_roll_infl','SW_roll_infl'),('SW_free_pre_roll_infl','SW_roll_infl'),('SW_free_pre_roll_infl','SW_free_roll_infl'),('SW_free_roll_infl','SW_e2e_roll_infl'),('SW_free_roll_infl','WODE_cop_roll')]:
    print(f"s0 {a} vs {b}: {paired(a,b)}")
o = np.array([[st1[f]['orig'][k] for k in ('test_MAE', 'test_RMSE')] for f in FARMS if 'e2e' in st1.get(f, {})])
e = np.array([[st1[f]['e2e'][k] for k in ('test_MAE', 'test_RMSE')] for f in FARMS if 'e2e' in st1.get(f, {})])
print('WODE path m, test MAE/RMSE: stage1', o.mean(0).round(4), 'after e2e', e.mean(0).round(4), 'MAE improved on', int((e[:, 0] < o[:, 0]).sum()), '/', len(e))
