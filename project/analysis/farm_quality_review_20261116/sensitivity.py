"""Fixed quality-only subsets; no subset search using model performance."""
from pathlib import Path
import json,csv,datetime
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
RUN=ROOT/'project/runs/daily_state_representation_20261116_v2'


def main():
    rules=json.loads((OUT/'SENSITIVITY_RULES.json').read_text())
    ids=json.loads((RUN/'assets/COHORT.json').read_text())['station_ids']
    primary={r['id'] for r in rules['primary']['excluded']}
    secondary=primary|{r['id'] for r in rules['secondary']['additional']}
    masks={label:np.array([s not in drop for s in ids]) for label,drop in
           [('all55',set()),('scale52',primary),('quality49',secondary)]}
    groups={}
    for group in ['R0','TF_R3']:
        groups[group]={seed:json.loads((RUN/'reference_metrics'/group/str(seed)/'metrics.json').read_text())['metrics'] for seed in range(42,47)}
    for spec in json.loads((RUN/'manifest.json').read_text()):
        p=RUN/'jobs'/spec['id']
        if not (p/'SUCCESS.json').exists():continue
        groups.setdefault(spec['group'],{})[spec['seed']]=json.loads((p/'metrics.json').read_text())['metrics']
    pairs=[('R0','TF_R3'),('R0','TF_E2L'),('R0+H','R0'),('R3','R0'),('R3','R2'),
           ('R4','R0'),('R4','R4-noS'),('R4','R4-wrongS')]
    rows=[]
    for a,b in pairs:
        if a not in groups or b not in groups:continue
        seeds=sorted(set(groups[a]) & set(groups[b]))
        if not seeds:continue
        for cohort,mask in masks.items():
            row=dict(candidate=a,reference=b,cohort=cohort,farms=int(mask.sum()),seeds=len(seeds),seed_ids=','.join(map(str,seeds)))
            win=[]
            for metric,key in [('mae','per_farm_mae'),('rmse','per_farm_rmse'),('high_power_rmse','high_power_per_farm_rmse')]:
                x=np.array([groups[a][s][key] for s in seeds])[:,mask]
                y=np.array([groups[b][s][key] for s in seeds])[:,mask]
                assert np.isfinite(x).all() and np.isfinite(y).all()
                row[metric+'_candidate']=float(x.mean());row[metric+'_reference']=float(y.mean())
                row[metric+'_change_percent']=float(100*(x.mean()/y.mean()-1))
                row[metric+'_farm_wins']=int((x.mean(0)<y.mean(0)).sum())
                if metric!='high_power_rmse':win.append(x.mean(1)<y.mean(1))
            row['both_metrics_seed_wins']=int(np.logical_and(*win).sum())
            row['dual_01']=row['mae_change_percent']<=-.1 and row['rmse_change_percent']<=-.1
            row['high_guard']=row['high_power_rmse_change_percent']<=.1
            row['main_pass']=bool(len(seeds)==5 and row['dual_01'] and row['high_guard'] and
                row['both_metrics_seed_wins']>=4 and row['mae_farm_wins']>mask.sum()/2 and row['rmse_farm_wins']>mask.sum()/2)
            rows.append(row)
    effects=[]
    for a,b in pairs:
        r={x['cohort']:x for x in rows if x['candidate']==a and x['reference']==b}
        if not r:continue
        base=r['all55']
        for subset in ['scale52','quality49']:
            value=r[subset]
            shift={m: value[m+'_change_percent']-base[m+'_change_percent'] for m in ['mae','rmse','high_power_rmse']}
            sign=[m for m in shift if (value[m+'_change_percent']<0)!=(base[m+'_change_percent']<0)]
            gate=[m for m in ['dual_01','high_guard','main_pass'] if value[m]!=base[m]]
            effects.append(dict(candidate=a,reference=b,cohort=subset,seeds=base['seeds'],
                effect_change_percentage_points=shift,sign_changes=sign,gate_changes=gate,
                dual_seed_wins_change=value['both_metrics_seed_wins']-base['both_metrics_seed_wins'],
                material=bool(max(abs(x) for x in shift.values())>=.1 or sign or gate)))
    result=dict(timestamp=datetime.datetime.now().astimezone().isoformat(),rules=rules,
        comparisons=rows,effects=effects,training_unchanged=True,
        limitations='Existing predictions only; not a cleaned-training result; thresholds fixed before per-farm model-error reading for this audit.')
    (OUT/'SENSITIVITY_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'sensitivity_comparisons.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:
        print(r['candidate'],r['reference'],r['cohort'],r['seeds'],
              *[round(r[m+'_change_percent'],4) for m in ['mae','rmse','high_power_rmse']],
              'seed_wins',r['both_metrics_seed_wins'],'main_pass',r['main_pass'])
    print('MATERIAL',json.dumps([e for e in effects if e['material']],ensure_ascii=False))


if __name__=='__main__':main()
