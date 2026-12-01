"""Complete-seed performance and attribution gates for the isolated v7 run."""
from pathlib import Path
import sys,json,csv,collections
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
from settings import JOBS,atomic_json,now


def records():
    groups=collections.defaultdict(dict)
    for group in ['R0','TF_R3','TF_E2L','B-additive']:
        for seed in range(42,47):
            groups[group][seed]=json.loads((RUN/'reference_metrics'/group/str(seed)/'metrics.json').read_text())
    for spec in json.loads((RUN/'manifest.json').read_text()):
        out=JOBS/spec['id']
        if not (out/'SUCCESS.json').exists():continue
        assert json.loads((out/'SUCCESS.json').read_text())['passed']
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
    planned={s['group'] for s in json.loads((RUN/'manifest.json').read_text())}
    comparisons={(a,b):compare(groups,a,b) for a in sorted(complete) for b in sorted(complete-{a})}
    def gate(a,refs,field):
        if not {a,*refs}<=complete:return None
        return all(comparisons[a,b][field] for b in refs)
    history=gate('H-FULL',['H-SUMMARY','H-noS','H-wrongS'],'dual_threshold')
    base=gate('H-FULL',['R0','B-additive'],'main_pass')
    gates=dict(timestamp=now(),complete_groups=sorted(complete),finished=planned<=complete,
        history_attribution=None if history is None or base is None else history and base,
        history_main=gate('H-FULL',['R0','B-additive','TF_R3','TF_E2L'],'main_pass'),
        additive_state_attribution=gate('B-additive',['ADD-noS','ADD-wrongS'],'dual_threshold'),
        additive_vs_R0=gate('B-additive',['R0'],'main_pass'),
        history_transfer=gate('TF-H-FULL',['TF_E2L','TF-ADD'],'main_pass'),
        additive_transfer=gate('TF-ADD',['TF_E2L'],'main_pass'),
        pure_timing_or_physical_weather_recovery_claim=False)
    out=RUN/'analysis';out.mkdir(exist_ok=True)
    atomic_json(out/'GATES.json',gates);atomic_json(out/'COMPARISONS.json',list(comparisons.values()))
    summaries=[dict(group=g,seeds=len(v),**{m:float(np.mean([r['metrics'][m] for r in v.values()]))
        for m in ['mae','rmse','high_power_rmse']}) for g,v in sorted(groups.items())]
    atomic_json(out/'GROUPS.json',summaries)
    rows=[{k:v for k,v in r.items() if not isinstance(v,list)} for r in comparisons.values()]
    if rows:
        with (out/'comparisons.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=['# 完整历史条件下的 15 分钟表示：实验结果','',f'更新：{gates["timestamp"]}。',
        '仅完整五种子用于判断；未完成组不与完整基线混比。2023 为开发/选择集。','',
        '|组|完成 seeds|MAE|RMSE|高功率 RMSE|','|---|---:|---:|---:|---:|']
    text += [f'|{r["group"]}|{r["seeds"]}|{r["mae"]:.8f}|{r["rmse"]:.8f}|{r["high_power_rmse"]:.8f}|' for r in summaries]
    text += ['','[预设判定](GATES.json)；[完整配对](COMPARISONS.json)；[工况诊断](DIAGNOSTICS.json)。',
             'H-FULL 须超过 B-additive 与 H-SUMMARY，才支持完整历史直接参与生成的额外价值。']
    (out/'README_CN.md').write_text('\n'.join(text)+'\n')
    return gates


if __name__=='__main__':print(json.dumps(collect(),ensure_ascii=False))
