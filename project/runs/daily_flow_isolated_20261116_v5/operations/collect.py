"""Full paired seeds only; attribution and overall superiority are distinct gates."""
from pathlib import Path
import sys,json,csv,collections
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
from settings import JOBS,atomic_json,now,sha


def records():
    groups=collections.defaultdict(dict)
    for group in ['R0','TF_R3','TF_E2L','R2','R3','R4','R4-noS','R4-wrongS']:
        for seed in range(42,47):
            p=RUN/'reference_metrics'/group/str(seed)/'metrics.json'
            if p.exists():groups[group][seed]=json.loads(p.read_text())
    for spec in json.loads((RUN/'manifest.json').read_text()):
        out=JOBS/spec['id']
        if not (out/'SUCCESS.json').exists():continue
        value=json.loads((out/'metrics.json').read_text())
        assert value['requested_spec']==spec and not value['smoke_only'] and value['evaluation_year']==2023
        groups[spec['group']][spec['seed']]=value
    return dict(groups)


def compare(groups,a,b):
    seeds=range(42,47);assert set(groups[a])==set(groups[b])==set(seeds)
    out=dict(candidate=a,reference=b);wins=[]
    for metric in ['mae','rmse','high_power_rmse']:
        key={'mae':'per_farm_mae','rmse':'per_farm_rmse','high_power_rmse':'high_power_per_farm_rmse'}[metric]
        x=np.array([groups[a][s]['metrics'][key] for s in seeds]);y=np.array([groups[b][s]['metrics'][key] for s in seeds])
        assert x.shape==y.shape==(5,55) and np.isfinite(x).all() and np.isfinite(y).all()
        out[metric+'_change_percent']=float(100*(x.mean()/y.mean()-1))
        out[metric+'_farm_wins']=int((x.mean(0)<y.mean(0)).sum())
        out[metric+'_per_seed_change_percent']=(100*(x.mean(1)/y.mean(1)-1)).tolist()
        if metric!='high_power_rmse':wins.append(x.mean(1)<y.mean(1))
    out['both_metrics_seed_wins']=int(np.logical_and(*wins).sum())
    out['dual_threshold']=bool(out['mae_change_percent']<=-.1 and out['rmse_change_percent']<=-.1)
    out['main_pass']=bool(out['dual_threshold'] and out['mae_farm_wins']>=28 and out['rmse_farm_wins']>=28
                         and out['both_metrics_seed_wins']>=4 and out['high_power_rmse_change_percent']<=.1)
    return out


def collect():
    groups=records();complete={g for g,v in groups.items() if set(v)==set(range(42,47))}
    specs=json.loads((RUN/'manifest.json').read_text());planned={s['group'] for s in specs}
    comparisons={}
    for a in complete & planned:
        for b in complete- {a}:
            comparisons[a,b]=compare(groups,a,b)
    def gate(a,b,field='dual_threshold'):
        return comparisons.get((a,b),{}).get(field)
    primary='R4-ISO'
    mechanism_refs=['R3','R4-ISO-noS','R4-ISO-wrongS']
    ready={primary,*mechanism_refs}<=complete
    gates=dict(timestamp=now(),complete_groups=sorted(complete),finished=planned<=complete,
        isolated_flow_main=all(gate(primary,g,'main_pass') for g in ['R0','TF_R3','TF_E2L']) if primary in complete else None,
        isolated_flow_mechanism=all(gate(primary,g) for g in mechanism_refs) if ready else None,
        A_timing_only_claim=False)
    # Old R4 has only seeds 42,43,45. Pair exactly those seeds, descriptively.
    paired=[]
    for new,old in [('R4-ISO','R4'),('R4-ISO-noS','R4-noS'),('R4-ISO-wrongS','R4-wrongS')]:
        seeds=sorted(set(groups.get(new,{})) & set(groups.get(old,{})))
        if not seeds:continue
        row=dict(candidate=new,reference=old,seeds=seeds,descriptive_only=True)
        for metric,key in [('mae','per_farm_mae'),('rmse','per_farm_rmse'),('high_power_rmse','high_power_per_farm_rmse')]:
            x=np.array([groups[new][s]['metrics'][key] for s in seeds])
            y=np.array([groups[old][s]['metrics'][key] for s in seeds])
            row[metric+'_change_percent']=float(100*(x.mean()/y.mean()-1))
        paired.append(row)
    atomic_json(RUN/'analysis/OLD_FLOW_PAIRED.json',paired)
    out=RUN/'analysis';out.mkdir(exist_ok=True)
    atomic_json(out/'GATES.json',gates);atomic_json(out/'COMPARISONS.json',list(comparisons.values()))
    summaries=[dict(group=g,seeds=len(v),**{m:float(np.mean([r['metrics'][m] for r in v.values()]))
        for m in ['mae','rmse','high_power_rmse']}) for g,v in sorted(groups.items())]
    atomic_json(out/'GROUPS.json',summaries)
    rows=[{k:v for k,v in r.items() if not isinstance(v,list)} for r in comparisons.values()]
    if rows:
        with (out/'comparisons.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=['# 教师梯度隔离生成式实验结果','',f'更新：{gates["timestamp"]}。',
        '仅完整 5-seed 组用于判定；未完成组的均值不能与完整组直接比较。2023 为开发/选择集。','',
        '|组|完成 seeds|MAE|RMSE|高功率 RMSE|','|---|---:|---:|---:|---:|']
    text += [f'|{r["group"]}|{r["seeds"]}|{r["mae"]:.8f}|{r["rmse"]:.8f}|{r["high_power_rmse"]:.8f}|' for r in summaries]
    text += ['','判定见 [GATES.json](GATES.json)，完整配对见 [COMPARISONS.json](COMPARISONS.json)。',
             '本轮固定原 55 站。与旧 R4 的同 seed 描述性比较见 OLD_FLOW_PAIRED.json。高功率下行诊断见 DIAGNOSTICS.json。']
    (out/'README_CN.md').write_text('\n'.join(text)+'\n')
    return gates


if __name__=='__main__':print(json.dumps(collect(),ensure_ascii=False))
