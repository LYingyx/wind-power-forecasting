"""Aggregate fixed-protocol diagnostics; no selection or tuning."""
import csv
import json
from pathlib import Path
import numpy as np
from sampling_audit import ROOTS,FARMS,TAGS

HERE=Path(__file__).resolve().parent
METRICS=['CRPS','MAE','RMSE','cover80','IS80','ACE','daily_CRPS','VS_6h','VS_12h']


def ci_compare(a,b):
    # Arrays [training seed, farm]; shared resampled indices preserve pairing.
    rng=np.random.default_rng(20261201)
    ns,nf=a.shape; draws=[]
    for _ in range(2000):
        si=rng.integers(ns,size=ns); fi=rng.integers(nf,size=nf)
        draws.append(100*(a[np.ix_(si,fi)].mean()/b[np.ix_(si,fi)].mean()-1))
    return dict(relative_pct=float(100*(a.mean()/b.mean()-1)),ci95=np.quantile(draws,[.025,.975]).tolist(),
                farms_improved=int((a.mean(0)<b.mean(0)).sum()),farms=nf)


def main():
    sampling={}; cells={}; flat=[]
    for region in ROOTS:
        sampling[region]={}
        for model in TAGS:
            records=[json.loads((HERE/'sampling'/f'{region}_{model}_s{s}_f{f}.json').read_text()) for s in range(5) for f in FARMS[region]]
            sampling[region][model]={}
            for members in (50,100,200):
                repetitions=range(1 if members==200 else 5)
                values={}
                for key in METRICS:
                    x=np.array([[[next(row[key] for row in records[s*len(FARMS[region])+i]['metrics'] if row['members']==members and row['repeat']==r)
                                  for i,f in enumerate(FARMS[region])] for s in range(5)] for r in repetitions])
                    cells[(region,model,members,key)]=x
                    replicate_means=x.mean((1,2))
                    values[key]=dict(mean=float(x.mean()),subset_sd=float(replicate_means.std(ddof=1)) if len(x)>1 else None,
                                     subset_minmax=[float(replicate_means.min()),float(replicate_means.max())])
                sampling[region][model][str(members)]=values
                flat.append(dict(region=region,model=model,members=members,**{k:v['mean'] for k,v in values.items()}))
    for region,models in sampling.items():
        for model,counts in models.items():
            for members,scores in counts.items():
                for key,value in scores.items():
                    value['relative_to_200_pct']=100*(value['mean']/counts['200'][key]['mean']-1)
    (HERE/'SAMPLING_SUMMARY.json').write_text(json.dumps(sampling,indent=2)+'\n')
    with (HERE/'SAMPLING_SUMMARY.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(flat[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(flat)

    mc={}; missing=[]
    for region in ROOTS:
        mc[region]={}
        for family in ('Transformer','TiDE'):
            paths=[HERE/'mc_dropout'/region/f'{family}_s{s}'/'result.json' for s in range(5)]
            if not all(p.exists() for p in paths):
                missing.extend(str(p) for p in paths if not p.exists()); continue
            records=[json.loads(p.read_text()) for p in paths]
            entry=dict(seeds=5,members=200,farms=len(FARMS[region]),mean={},versus_copula={},versus_CAR={},
                       max_deterministic_replay_error=max(d['deterministic_replay_max_abs'] for d in records),
                       peak_cuda_mb=max(d['peak_cuda_mb'] for d in records))
            for key in METRICS:
                a=np.array([[rec['per_farm'][str(f)][key] for f in FARMS[region]] for rec in records])
                entry['mean'][key]=float(a.mean())
                if key in ('CRPS','MAE','RMSE','IS80','ACE','daily_CRPS'):
                    entry['versus_copula'][key]=ci_compare(a,cells[(region,family+'_copula',200,key)][0])
                    entry['versus_CAR'][key]=ci_compare(a,cells[(region,'CAR',200,key)][0])
            mc[region][family]=entry
    (HERE/'MC_DROPOUT_SUMMARY.json').write_text(json.dumps(dict(results=mc,missing=missing),indent=2)+'\n')
    lines=['# 概率基线与集合成员数核查结果','',
           '结论：统一 200 成员的主表口径应保留。50/100/200 的附录检查有必要：50 相对 200 的 fair CRPS 变化不足 0.06%，但 MAE 高 0.85%–1.48%、RMSE 高 0.52%–0.78%，80% 覆盖率低 1.54–2.45 个百分点。100 相对 200 的 MAE 仍高 0.29%–0.51%、RMSE 高 0.17%–0.25%。不能把这些小幅点指标差异一概解释为模型结构优势。', '',
           '新增 MC dropout 的 20 个固定检查点评价已经完成。相对同骨干 copula，RMSE 降低约 0.50%–1.00%，但 CRPS 增加 21.81%–32.79%，名义 80% 覆盖率只有 8.1%–23.0%。保留 copula 概率基线，同时完整报告 dropout 的点指标优势和区间不足。吉林 Transformer + MC dropout 的 RMSE 为 0.121713，低于 SDE 的 0.122398；相对差为 −0.56%，95% 配对区间 [−1.51%, 0.37%]，差异未明确。该区间不是非劣效检验。', '',
           '口径：2024 奇数月；吉林 18 站、福建 37 站；seeds 0–4；各站等权、再对种子平均。所有模型使用最终集合：MAE 取逐时刻集合中位数，RMSE 取逐时刻集合均值。数值单位为 P/C。', '',
           '## 50 / 100 / 200 成员','',
           '固定原模型及已保存的 200 成员集合。50/100 为五次随机排列下的嵌套无放回子集平均，200 为完整集合；fair CRPS 使用 M(M−1) 分母。没有重训。子集重复不是新的训练 seed，不能估计 200 成员相对无限集合的绝对偏差。','',
           '| 省份 | 模型 | 成员 | CRPS | MAE | RMSE | 80%覆盖 | 日均CRPS |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in flat:
        lines.append(f"| {row['region']} | {row['model']} | {row['members']} | {row['CRPS']:.6f} | {row['MAE']:.6f} | {row['RMSE']:.6f} | {row['cover80']:.4f} | {row['daily_CRPS']:.6f} |")
    lines+=['','## MC dropout','',
            '复用相同 Transformer / TiDE 检查点和训练 dropout p=0.1，不附加 copula、不拟合方差放大系数。每个随机前向同时输出 96 步完整轨迹，每个样本 200 成员。独立控制 dropout 与 attention dropout，所有参数冻结；关闭 dropout 时先与原始逐样本点预测核对。', '',
            '| 省份 | 模型 | CRPS | MAE | RMSE | 80%覆盖 | CRPS相对同骨干copula | MAE相对copula | RMSE相对copula |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for region,families in mc.items():
        for family,entry in families.items():
            x=entry['mean']; c=entry['versus_copula']
            lines.append(f"| {region} | {family} + MC dropout | {x['CRPS']:.6f} | {x['MAE']:.6f} | {x['RMSE']:.6f} | {x['cover80']:.4f} | {c['CRPS']['relative_pct']:+.2f}% | {c['MAE']['relative_pct']:+.2f}% | {c['RMSE']['relative_pct']:+.2f}% |")
    lines+=['','相对差采用 100 × (MC dropout / 对照 − 1)，正值表示 MC dropout 误差更大。配对两级 bootstrap 区间及逐站胜率见 MC_DROPOUT_SUMMARY.json，区间覆盖 seed 与站点变异、条件于现有日期。', '',
            '这些结果属于事后稳健性检查与新增固定设置基线，不用于重选主模型。MC dropout 未显式加入观测噪声；若覆盖不足，应描述为本设置的不确定性不足，不能泛化成所有 dropout 概率模型无效。', '',
            f'完成情况：采样 {len(flat)} 个汇总单元；MC dropout 完整组合 {sum(map(len,mc.values()))}/4；缺失任务 {len(missing)}。']
    (HERE/'RESULTS_CN.md').write_text('\n'.join(lines)+'\n')
    print('summary ready; missing MC jobs:',len(missing),flush=True)


if __name__=='__main__': main()
