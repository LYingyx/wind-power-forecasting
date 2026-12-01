"""Summarize every preregistered test run, with paired seeds and farm-macro metrics."""
from pathlib import Path
import collections,csv,datetime,hashlib,json
import numpy as np

RUN=Path(__file__).resolve().parent
KEYS=['mae','rmse','high_power_rmse']

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    manifest=json.loads((RUN/'manifest.json').read_text());groups=collections.defaultdict(dict);missing=[];records=[]
    protocol_sha=hashlib.sha256((RUN/'PROTOCOL.json').read_bytes()).hexdigest()
    data_sha=hashlib.sha256((RUN/'DATA_AUDIT.json').read_bytes()).hexdigest()
    for j in manifest:
        p=RUN/'jobs'/j['id']
        if not (p/'SUCCESS.json').exists():missing.append(j['id']);continue
        r=json.loads((p/'metrics.json').read_text())
        assert r['evaluation_year']==2024 and not r['smoke_only'] and r['no_training']
        assert r['checkpoint_sha256']==j['checkpoint_sha256']
        assert r['protocol_sha256']==protocol_sha and r['data_audit_sha256']==data_sha
        assert r['metrics']['counts']==[27982]*55
        m=r['metrics']
        for k in ['mae','rmse']:
            np.testing.assert_allclose(m[k],np.mean(m['per_farm_'+k]),rtol=0,atol=1e-14)
        np.testing.assert_allclose(m['per_farm_rmse'],np.sqrt(np.mean(np.asarray(m['lead_rmse'])**2,axis=1)),rtol=0,atol=1e-14)
        np.testing.assert_allclose(m['per_farm_mae'],np.mean(m['lead_mae'],axis=1),rtol=0,atol=1e-14)
        valid=np.asarray(m['high_power_counts'])>0
        np.testing.assert_allclose(m['high_power_rmse'],np.mean(np.asarray(m['high_power_per_farm_rmse'])[valid]),rtol=0,atol=1e-14)
        assert r['seed'] not in groups[r['group']]
        groups[r['group']][r['seed']]=r;records.append(r)
    status=dict(timestamp=datetime.datetime.now().astimezone().isoformat(),complete=len(records),total=len(manifest),missing=missing)
    dump(RUN/'STATUS.json',status)
    print(json.dumps(status,ensure_ascii=False))
    if missing:return
    assert all(sorted(v)==list(range(42,47)) for v in groups.values())
    summary={}
    for name,byseed in groups.items():
        summary[name]={}
        for year,field in [(2023,'validation_2023'),(2024,'metrics')]:
            summary[name][str(year)]={key:float(np.mean([byseed[s][field][key] for s in range(42,47)])) for key in KEYS}
    def pair(a,b,year):
        field='metrics' if year==2024 else 'validation_2023';aa=groups[a];bb=groups[b]
        delta={key:100*(summary[a][str(year)][key]/summary[b][str(year)][key]-1) for key in KEYS}
        dual=sum(all(aa[s][field][k]<bb[s][field][k] for k in ['mae','rmse']) for s in range(42,47))
        farm={k:int(np.sum(np.mean([aa[s][field]['per_farm_'+k] for s in range(42,47)],0)<np.mean([bb[s][field]['per_farm_'+k] for s in range(42,47)],0))) for k in ['mae','rmse']}
        rows=[dict(seed=s,**{k:100*(aa[s][field][k]/bb[s][field][k]-1) for k in KEYS}) for s in range(42,47)]
        gate=dict(both_at_least_point_one_pct=delta['mae']<=-.1 and delta['rmse']<=-.1,
            majority_farms_each=all(v>=28 for v in farm.values()),at_least_four_dual_seeds=dual>=4,
            high_power_guard=delta['high_power_rmse']<=.1)
        return dict(candidate=a,reference=b,year=year,delta_pct=delta,dual_seed_wins=dual,farm_wins=farm,
            seed_delta_pct=rows,gate=gate,all_main_gate_conditions=all(gate.values()))
    pairs={(g,'R0') for g in groups if g!='R0'}
    for g in ['H-FULL','B-additive','B','TF-H-FULL','TF-ADD','R4-ISO','TF_R4_ISO']:
        for base in ['TF_R3','TF_E2L']:pairs.add((g,base))
    pairs.update([('H-FULL','H-SUMMARY'),('H-FULL','H-noS'),('H-FULL','H-wrongS'),('H-FULL','B-additive'),
        ('B-additive','ADD-noS'),('B-additive','ADD-wrongS'),('B','B-noS'),('B','B-wrongS'),
        ('B','B-additive'),('B','B-symmetric'),('TF+B','TF_E2L'),('R4-ISO','R4-ISO-noS'),
        ('R4-ISO','R4-ISO-wrongS'),('LOSS_TF_E2L','TF_E2L'),('LOSS_R4_ISO','R4-ISO')])
    comparisons=[pair(a,b,y) for a,b in sorted(pairs) for y in [2023,2024]]
    diagnostics={}
    for g,ss in groups.items():
        diagnostics[g]={}
        for year,field in [(2023,'validation_2023'),(2024,'metrics')]:
            bins={}
            for name in ['high_up','high_down','large_change_0_1h','large_change_1_3h','large_change_3_6h']:
                x=[ss[s][field].get('diagnostics',{}).get('bins',{}).get(name) for s in range(42,47)]
                if all(v is not None for v in x):
                    bins[name]={key:float(np.mean([v[key] for v in x])) for key in ['mae','mse','capture_ratio']}
                    bins[name]['count_per_seed']=x[0]['count']
            diagnostics[g][str(year)]=bins
    evidence=dict(status=status,protocol=json.loads((RUN/'PROTOCOL.json').read_text()),
        data_audit=json.loads((RUN/'DATA_AUDIT.json').read_text()),summary=summary,
        comparisons=comparisons,diagnostics=diagnostics,records=records)
    dump(RUN/'TEST2024_EVIDENCE.json',evidence)
    with (RUN/'TEST2024_SUMMARY.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['group','year',*KEYS])
        for g,years in summary.items():
            for y,m in years.items():w.writerow([g,y,*[m[k] for k in KEYS]])
    with (RUN/'TEST2024_PAIRED_COMPARISONS.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['candidate','reference','year','delta_mae_pct','delta_rmse_pct','delta_high_rmse_pct','dual_seed_wins','mae_farm_wins','rmse_farm_wins','main_gate'])
        for c in comparisons:w.writerow([c['candidate'],c['reference'],c['year'],*[c['delta_pct'][k] for k in KEYS],c['dual_seed_wins'],c['farm_wins']['mae'],c['farm_wins']['rmse'],c['all_main_gate_conditions']])
    text=['# 2024 跨年测试复评：冻结 2023 检查点的完整结果','',
        '此前发布的新增实验结论来自 2023 验证／开发集。本报告补充 2024 测试复评，120/120 检查点完成；24 组均为相同的 5 个种子（42–46）。',
        '', '2024 在历史研究中曾被查看，本轮属于跨年测试复评，不能称为从未查看的盲测。没有根据本轮测试误差重训、调整超参数、重选检查点或筛选风场。',
        '', '## 固定评价协议','',
        '- 2022 训练与归一化；2023 风场宏平均 MAE 选择检查点；本次只在 2024 推理。',
        '- 沿用冻结的 55 个风场和原协议全部 27,982 个预测起点，共 1,539,010 个风场—起点样本，每个预测未来 24 个 15 分钟点。',
        '- 原测试缓存中因已知数据问题排除的 2024 年 11 月保持排除，未新增剔除。',
        '- MAE、RMSE：先按风场计算、55 场等权，再对 5 个种子等权。高功率组按预测起点实测功率 ≥ 0.75 定义。',
        '- 错状态对照仅从 2022 年同月同钟点的另一天取状态，不读取未来标签；生成式沿用 8 条样本的功率均值。',
        '- 数据入口在 103 个 2023 起点上与原缓存逐项一致；权重严格加载；复制后的源代码、数据、资产校验 SHA-256。',
        '', '## 2024 全部指标','',
        '下表相对 R0 的变化采用百分数；负数表示误差降低。功率为容量归一化值。','',
        '| 模型 | MAE | RMSE | 高功率 RMSE | ΔMAE vs R0 | ΔRMSE vs R0 | Δ高功率 vs R0 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g,years in summary.items():
        m=years['2024'];delta={k:100*(m[k]/summary['R0']['2024'][k]-1) for k in KEYS}
        text.append(f"| {g} | {m['mae']:.8f} | {m['rmse']:.8f} | {m['high_power_rmse']:.8f} | {delta['mae']:+.4f}% | {delta['rmse']:+.4f}% | {delta['high_power_rmse']:+.4f}% |")
    text+=['','## 核心配对比较与预定门槛','',
        '主门槛：MAE、RMSE 各改善 ≥0.1%，各自 ≥28/55 风场改善，至少 4/5 种子两项同时改善，高功率 RMSE 退化 ≤0.1%。内部对照仍需分别检验，平均误差下降不能替代机制归因。','',
        '| 候选 / 对照 | ΔMAE | ΔRMSE | Δ高功率 RMSE | 双指标胜出种子 | 改善风场 MAE / RMSE | 双指标各≥0.1% | 完整主门槛 |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    focus=['H-FULL','B-additive','B','R4-ISO','TF-H-FULL','TF-ADD','LOSS_R0','LOSS_TF_E2L']
    for c in comparisons:
        if c['year']!=2024 or c['candidate'] not in focus:continue
        d=c['delta_pct'];f=c['farm_wins']
        text.append(f"| {c['candidate']} / {c['reference']} | {d['mae']:+.4f}% | {d['rmse']:+.4f}% | {d['high_power_rmse']:+.4f}% | {c['dual_seed_wins']}/5 | {f['mae']}/55 · {f['rmse']}/55 | {'通过' if c['gate']['both_at_least_point_one_pct'] else '未通过'} | {'通过' if c['all_main_gate_conditions'] else '未全部通过'} |")
    text+=['','## 2023 与 2024 是否同向','',
        '| 候选 / 对照 | 2023 ΔMAE / ΔRMSE | 2024 ΔMAE / ΔRMSE |',
        '|---|---:|---:|']
    for a,b in [('H-FULL','R0'),('B-additive','R0'),('H-FULL','B-additive'),('H-FULL','H-SUMMARY'),('H-FULL','H-noS'),('H-FULL','H-wrongS'),('B-additive','ADD-noS'),('B-additive','ADD-wrongS'),('R4-ISO','R0'),('LOSS_R0','R0'),('LOSS_TF_E2L','TF_E2L')]:
        d=[pair(a,b,y)['delta_pct'] for y in [2023,2024]]
        text.append(f"| {a} / {b} | {d[0]['mae']:+.4f}% / {d[0]['rmse']:+.4f}% | {d[1]['mae']:+.4f}% / {d[1]['rmse']:+.4f}% |")
    text+=['','## 完整历史模块的分时效表现','',
        '| 候选 / 对照 | 时效 | 2024 ΔMAE | 2024 ΔRMSE |','|---|---|---:|---:|']
    for a,b in [('H-FULL','R0'),('B-additive','R0'),('TF-H-FULL','TF_E2L')]:
        for horizon in ['0_1h','1_3h','3_6h']:
            delta={k:100*(np.mean([groups[a][s]['metrics']['horizons'][horizon][k] for s in range(42,47)])/np.mean([groups[b][s]['metrics']['horizons'][horizon][k] for s in range(42,47)])-1) for k in ['mae','rmse']}
            text.append(f"| {a} / {b} | {horizon} | {delta['mae']:+.4f}% | {delta['rmse']:+.4f}% |")
    text+=['','## 高出力后的下降段','',
        '以下为池化诊断 MSE（起点功率 ≥0.75、真实未来功率下降），与上面的风场宏平均 RMSE 是不同统计量，不能混用。','',
        '| 模型 | 2024 下降段 MAE | 2024 下降段 MSE | 相对 R0 的 MSE 变化 |','|---|---:|---:|---:|']
    for g in ['R0','TF_R3','TF_E2L','B','B-additive','H-FULL','R4-ISO']:
        d=diagnostics[g]['2024']['high_down'];b=diagnostics['R0']['2024']['high_down']
        text.append(f"| {g} | {d['mae']:.8f} | {d['mse']:.8f} | {100*(d['mse']/b['mse']-1):+.4f}% |")
    text+=['','## 可复核文件','',
        '- `TEST2024_EVIDENCE.json`：所有 120 次测试及对应 2023 指标，逐风场、逐时效、逐种子与诊断结果。',
        '- `TEST2024_SUMMARY.csv`：24 组模型的两年指标。',
        '- `TEST2024_PAIRED_COMPARISONS.csv`：配对变化、风场数、种子数和门槛。',
        '- `PROTOCOL.json`、`manifest.json`、`DATA_AUDIT.json`：测试前固定范围、权重哈希和数据核查。',
        '', 'H-FULL 是读取完整历史的确定性表示修正，不等同于已经验证了随机生成式超分辨率；R4-ISO 才是本轮流匹配生成式。5 个训练种子反映优化随机性，不等于 5 个独立年份。']
    actual=evidence['data_audit']['validation_rows'];text=[s.replace('103 个 2023',f'{actual} 个 2023') for s in text]
    (RUN/'TEST2024_RESULTS_CN.md').write_text('\n'.join(text)+'\n')
    dump(RUN/'COMPLETE.json',dict(passed=True,completed=len(records),timestamp=status['timestamp']))

if __name__=='__main__':main()
