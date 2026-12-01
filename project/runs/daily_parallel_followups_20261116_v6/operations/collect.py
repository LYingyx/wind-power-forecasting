"""Report every precomputation; select architecture only from upstream MAE runs."""
from pathlib import Path
import sys,json,collections,csv
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
from settings import JOBS,atomic_json,now,sha

def records():
    groups=collections.defaultdict(dict)
    for p in (RUN/'reference_metrics').glob('*/*/metrics.json'):
        groups[p.parents[1].name][int(p.parent.name)]=json.loads(p.read_text())
    for seed in range(42,47):
        d=RUN.parent/'daily_flow_isolated_20261116_v5'/'jobs'/f'R4_ISO_r{seed}'
        if (d/'SUCCESS.json').exists():
            v=json.loads((d/'metrics.json').read_text())
            assert not v['smoke_only'] and v['spec']['mse_weight']==0 and v['spec']['teacher_isolation']
            groups['R4-ISO'][seed]=v
    for s in json.loads((RUN/'manifest.json').read_text()):
        d=JOBS/s['id']
        if (d/'SUCCESS.json').exists():
            v=json.loads((d/'metrics.json').read_text())
            assert v['requested_spec']==s and not v['smoke_only'] and v['evaluation_year']==2023
            groups[s['group']][s['seed']]=v
    return dict(groups)

def compare(groups,a,b):
    assert set(groups[a])==set(groups[b])==set(range(42,47))
    out=dict(candidate=a,reference=b);wins=[]
    for metric,key in [('mae','per_farm_mae'),('rmse','per_farm_rmse'),('high_power_rmse','high_power_per_farm_rmse')]:
        x=np.array([groups[a][s]['metrics'][key] for s in range(42,47)])
        y=np.array([groups[b][s]['metrics'][key] for s in range(42,47)])
        assert x.shape==y.shape==(5,55) and np.isfinite(x).all() and np.isfinite(y).all()
        out[metric+'_change_percent']=float(100*(x.mean()/y.mean()-1))
        out[metric+'_farm_wins']=int((x.mean(0)<y.mean(0)).sum())
        out[metric+'_per_seed_change_percent']=(100*(x.mean(1)/y.mean(1)-1)).tolist()
        if metric!='high_power_rmse':wins.append(x.mean(1)<y.mean(1))
    out['both_metrics_seed_wins']=int(np.logical_and(*wins).sum())
    out['dual_improvement']=bool(out['mae_change_percent']<0 and out['rmse_change_percent']<0)
    out['main_pass']=bool(out['mae_change_percent']<=-.1 and out['rmse_change_percent']<=-.1 and
        out['mae_farm_wins']>=28 and out['rmse_farm_wins']>=28 and out['both_metrics_seed_wins']>=4 and
        out['high_power_rmse_change_percent']<=.1)
    return out

def collect():
    groups=records();complete={g for g,v in groups.items() if set(v)==set(range(42,47))}
    planned={s['group'] for s in json.loads((RUN/'manifest.json').read_text())}
    pairs={(a,b):compare(groups,a,b) for a in complete&planned for b in complete-{a}}
    upstream=RUN.parent/'daily_flow_isolated_20261116_v5'/'analysis/GATES.json'
    parent=json.loads(upstream.read_text()) if upstream.exists() else {}
    selection_ready=parent.get('finished',False)
    candidate=('R4-ISO' if parent.get('isolated_flow_main') and parent.get('isolated_flow_mechanism') else 'R0') if selection_ready else None
    loss_group={'R0':'LOSS_R0','R4-ISO':'LOSS_R4_ISO'}.get(candidate);adopt=None
    if candidate and {candidate,loss_group,'LOSS_TF_R3','LOSS_TF_E2L'}<=complete:
        self_row=pairs[loss_group,candidate]
        adopt=bool(all(pairs[loss_group,g]['dual_improvement'] for g in ['LOSS_TF_R3','LOSS_TF_E2L']) and
                   self_row['mae_change_percent']<=0 and self_row['rmse_change_percent']<=0)
    tf_transfer=None
    if selection_ready and 'TF_R4_ISO' in complete:
        tf_transfer=bool(parent.get('isolated_flow_main') and parent.get('isolated_flow_mechanism') and pairs['TF_R4_ISO','TF_E2L']['main_pass'])
    gates=dict(timestamp=now(),complete_groups=sorted(complete),training_finished=planned<=complete,
        finished=planned<=complete and selection_ready,architecture_selection_ready=selection_ready,
        selected_architecture=candidate,adopt_mixed_loss=adopt,generative_transfer=tf_transfer,
        precomputation_not_qualification=True,A_AplusB_started=False,upstream_gate_snapshot=parent)
    out=RUN/'analysis';out.mkdir(exist_ok=True)
    atomic_json(out/'GATES.json',gates);atomic_json(out/'COMPARISONS.json',list(pairs.values()))
    summaries=[dict(group=g,seeds=len(v),**{k:float(np.mean([r['metrics'][k] for r in v.values()]))
               for k in ['mae','rmse','high_power_rmse']}) for g,v in sorted(groups.items())]
    atomic_json(out/'GROUPS.json',summaries)
    raw=[]
    for seed in range(42,47):
        p=RUN.parent/'daily_flow_isolated_20261116_v5'/'jobs'/f'R4_ISO_r{seed}'/'metrics.json'
        if 'R4-ISO' in groups and seed in groups['R4-ISO']:raw.append(dict(path=str(p),sha256=sha(p)))
    atomic_json(out/'UPSTREAM_SOURCES.json',raw)
    if pairs:
        rows=[{k:v for k,v in r.items() if not isinstance(v,list)} for r in pairs.values()]
        with (out/'comparisons.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=['# 并行预计算结果','',f'更新：{gates["timestamp"]}。完整五种子才参与判断；2023 为开发集。','',
          '|组|完成 seeds|MAE|RMSE|高功率 RMSE|','|---|---:|---:|---:|---:|']
    text += [f'|{r["group"]}|{r["seeds"]}|{r["mae"]:.8f}|{r["rmse"]:.8f}|{r["high_power_rmse"]:.8f}|' for r in summaries]
    text += ['',f'纯 MAE 候选判定完成：{selection_ready}；最终候选：{candidate}；采用混合损失：{adopt}。',
             '预计算完成不等于通过机制门槛；候选结构不根据混合损失成绩选择。']
    (out/'README_CN.md').write_text('\n'.join(text)+'\n');return gates

if __name__=='__main__':print(json.dumps(collect(),ensure_ascii=False))
