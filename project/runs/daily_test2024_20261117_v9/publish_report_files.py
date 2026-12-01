"""Prepare review documents after all test runs finish; does not commit or push."""
from pathlib import Path
import copy,hashlib,json,shutil

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[2]

def main():
    assert json.loads((RUN/'COMPLETE.json').read_text())['completed']==120
    e=json.loads((RUN/'TEST2024_EVIDENCE.json').read_text())
    def pair(a,b,y=2024):return next(c for c in e['comparisons'] if c['candidate']==a and c['reference']==b and c['year']==y)
    def short(a,b):
        c=pair(a,b);d=c['delta_pct']
        return f"MAE {d['mae']:+.4f}%、RMSE {d['rmse']:+.4f}%、高功率 RMSE {d['high_power_rmse']:+.4f}%"
    hf=pair('H-FULL','R0');flow=pair('R4-ISO','R0')
    conclusions=['## 结论','',
        f"1. **H-FULL 的净预测增益跨年保持。** 相对 R0，2024 {short('H-FULL','R0')}；{hf['dual_seed_wins']}/5 seeds 双指标改善，MAE/RMSE 分别有 {hf['farm_wins']['mae']}/55、{hf['farm_wins']['rmse']}/55 场改善，{'通过' if hf['all_main_gate_conditions'] else '未全部通过'}相对 R0 的完整门槛。2023 对 R0 也通过。",
        f"2. **加性修正有总体收益，但测试集高功率护栏失败。** B-additive 对 R0 为 {short('B-additive','R0')}，高功率退化超过 +0.1%，不能延续验证集上的“完整通过”结论。",
        f"3. **完整历史有正向对照，但状态归因仍未闭合。** H-FULL 对 H-SUMMARY 为 {short('H-FULL','H-SUMMARY')}；对 H-noS 为 {short('H-FULL','H-noS')}，对 H-wrongS 为 {short('H-FULL','H-wrongS')}。因此不能把净预测增益全部归因于真实运行状态，也不能据此认定独立兑现机制成立。",
        f"4. **跨骨干测试结果为正。** TF-H-FULL 对 TF_E2L 为 {short('TF-H-FULL','TF_E2L')}，{pair('TF-H-FULL','TF_E2L')['dual_seed_wins']}/5 seeds 双指标改善；2023 只有 3/5 双指标改善，应把两年证据分别列明。H-FULL 对 TF_E2L 的测试完整门槛{'通过' if pair('H-FULL','TF_E2L')['all_main_gate_conditions'] else '未通过'}；对 TF_R3 的完整门槛{'通过' if pair('H-FULL','TF_R3')['all_main_gate_conditions'] else '未通过'}。",
        f"5. **流匹配生成式的测试结果：** R4-ISO 对 R0 为 {short('R4-ISO','R0')}，{'通过' if flow['all_main_gate_conditions'] else '未通过'}完整门槛。H-FULL 是确定性修正，其收益不能算作随机生成式超分辨率已成立。",
        '', '这些是冻结 2023 检查点后的跨年复评结果，没有依据 2024 改选模型或调整损失权重。2023/2024 的相同趋势增加证据，但 2024 历史上已被查看，不能称完全盲测。','']
    report=(RUN/'TEST2024_RESULTS_CN.md').read_text()
    report=report.replace('## 固定评价协议','\n'.join(conclusions)+'\n## 固定评价协议',1)
    (RUN/'TEST2024_RESULTS_CN.md').write_text(report)
    compact=copy.deepcopy(e)
    for r in compact['records']:
        for field in ['metrics','validation_2023']:
            r[field].pop('lead_mae',None);r[field].pop('lead_rmse',None)
    compact['export_note']='All 120 run-level metrics, per-farm metrics, horizons, diagnostics and paired comparisons retained. Per-farm x 24-lead matrices are omitted from this GitHub copy; complete originals remain in the server v9 directory. No raw power/weather, weights or per-example predictions are published.'
    compact['full_evidence_sha256']=hashlib.sha256((RUN/'TEST2024_EVIDENCE.json').read_bytes()).hexdigest()
    compact['evaluation_source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.glob('*.py')}
    docs=ROOT/'docs'
    (docs/'TEST2024_RESULTS_20261117_EVIDENCE.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    public=report.replace('`TEST2024_EVIDENCE.json`：所有 120 次测试及对应 2023 指标，逐风场、逐时效、逐种子与诊断结果。',
        '[TEST2024_RESULTS_20261117_EVIDENCE.json](TEST2024_RESULTS_20261117_EVIDENCE.json)：120 次测试及对应 2023 指标、逐风场、时效分段、种子与诊断结果；省略逐场×24时效矩阵，该矩阵保留在服务器完整原件。')
    public=public.replace('`TEST2024_SUMMARY.csv`','[TEST2024_SUMMARY_20261117.csv](TEST2024_SUMMARY_20261117.csv)')
    public=public.replace('`TEST2024_PAIRED_COMPARISONS.csv`','[TEST2024_COMPARISONS_20261117.csv](TEST2024_COMPARISONS_20261117.csv)')
    public=public.replace('`PROTOCOL.json`、`manifest.json`、`DATA_AUDIT.json`：测试前固定范围、权重哈希和数据核查。',
        '服务器 `project/runs/daily_test2024_20261117_v9/` 保存完整清单、脚本及逐任务结果；公开证据 JSON 包含测试协议、数据审计和每个检查点哈希。本次发布为结果证据，未补称已发布全部 v4–v7 训练源码。')
    (docs/'TEST2024_RESULTS_20261117_CN.md').write_text(public)
    shutil.copy2(RUN/'TEST2024_SUMMARY.csv',docs/'TEST2024_SUMMARY_20261117.csv')
    shutil.copy2(RUN/'TEST2024_PAIRED_COMPARISONS.csv',docs/'TEST2024_COMPARISONS_20261117.csv')
    old=docs/'EXPERIMENT_RESULTS_20261117_CN.md';s=old.read_text()
    s=s.replace('# 最新完成实验总结：加性修正、完整历史条件与生成式复核',
        '# 2023 验证集完成实验总结：加性修正、完整历史条件与生成式复核',1)
    notice='**评价集说明：本文数字均来自 2023 验证／开发集。2024 的 120 个冻结检查点复评已完成，见 [2024 测试报告](TEST2024_RESULTS_20261117_CN.md)。B-additive 在测试集上未通过高功率护栏，不能把本文的验证集门槛结论直接当成测试结论。**\n\n'
    s=s.replace('## 1. 完成范围',notice+'## 1. 完成范围',1)
    s=s.replace('这批候选的新 10-seed 与 2024 复评也未完成。','这批候选的新 10-seed 尚未完成；2024 五种子复评已完成，见上方测试报告。')
    old.write_text(s)
    path=ROOT/'README.md';s=path.read_text()
    s=s.replace('2026-11-17 最新结果：','2026-11-17 验证集结果（2023）：',1)
    note='2026-11-17 最新测试：[2024 跨年测试复评](docs/TEST2024_RESULTS_20261117_CN.md)，**120/120 个冻结检查点全部完成**。H-FULL 相对 R0 的 MAE/RMSE 改善 0.1994%/0.1433%，通过该对比门槛；B-additive 总体改善但高功率护栏失败，内部机制归因仍未闭合。2024 历史上曾被查看，本次不称完全盲测。\n\n'
    s=s.replace('2026-11-17 验证集结果（2023）：',note+'2026-11-17 验证集结果（2023）：',1)
    s=s.replace('最新一轮直接读取 [06 完成结果纯文本]',
        '2024 测试读取 [07 测试结果纯文本](docs/gemini_plain_text/07_test2024_results_20261117.txt)；2023 验证读取 [06 完成结果纯文本]',1)
    path.write_text(s)
    path=docs/'GEMINI_READING_GUIDE_CN.md';s=path.read_text()
    s=s.replace('先读本文及[最新完成结果总结](EXPERIMENT_RESULTS_20261117_CN.md)',
        '先读本文及[2024 测试报告](TEST2024_RESULTS_20261117_CN.md)、[2023 验证集总结](EXPERIMENT_RESULTS_20261117_CN.md)',1)
    s=s.replace('最新 v4–v7 共','2023 验证／开发集：v4–v7 共',1)
    note='2024 跨年测试已完成 **120/120 个冻结检查点**，见[测试证据 JSON](TEST2024_RESULTS_20261117_EVIDENCE.json)或 [07 测试纯文本](gemini_plain_text/07_test2024_results_20261117.txt)。H-FULL 对 R0 的净收益跨年保持；B-additive 在测试集上的高功率护栏失败；状态归因不能仅凭总体收益认定。下面的 105 次新训练结果属于 2023 验证集，请勿混用。\n\n'
    s=s.replace('2023 验证／开发集：v4–v7 共',note+'2023 验证／开发集：v4–v7 共',1)
    s=s.replace('本批候选的新 10-seed 与 2024 复评尚未完成。','本批候选的新 10-seed 尚未完成；2024 五种子复评已完成，见页首报告。')
    s=s.replace('TF_E2L 已完成，但十种子与 2024 探索性复评尚未完成；十种子本身不能消除选择偏差。',
        'TF_E2L 五种子与本批 2024 探索性复评均已完成，十种子尚未完成；十种子本身不能消除选择偏差。')
    s=s.replace('docs/GEMINI_READING_GUIDE_CN.md、docs/EXPERIMENT_RESULTS_20261117_CN.md 及其两份证据 JSON，',
        'docs/GEMINI_READING_GUIDE_CN.md、docs/TEST2024_RESULTS_20261117_CN.md 及测试证据 JSON，\n再区分阅读 docs/EXPERIMENT_RESULTS_20261117_CN.md 的 2023 验证集结果及其两份证据 JSON，')
    path.write_text(s)
    path=docs/'STATE_REALIZATION_AND_CROSS_RESOLUTION_PROPOSAL_CN.md';s=path.read_text()
    s=s.replace('结果见[最新完成报告]','2023 验证集结果见[完成报告]',1)
    s=s.replace('## 1. 核心判断','**2024 测试补充：**120 个冻结检查点已复评完成，见[独立列明的测试报告](TEST2024_RESULTS_20261117_CN.md)。其中 H-FULL 对 R0 的收益保持，B-additive 未通过测试集高功率护栏。\n\n## 1. 核心判断',1)
    path.write_text(s)
    path=docs/'gemini_plain_text/README.md';s=path.read_text().replace('这六个 `.txt`','这七个 `.txt`',1)
    s=s.replace('查看 11-17 最新完成结果时优先读第 6 份；','查看 2024 测试结果优先读第 7 份；第 6 份是 2023 验证结果；',1)
    s=s.replace('：11-17 完成报告、v4–v7','：11-17 完成报告（2023 验证集）、v4–v7',1)
    s=s.replace('实际训练过程见','7. [07_test2024_results_20261117.txt](07_test2024_results_20261117.txt)：2024 跨年测试报告、120 个冻结检查点的逐风场逐种子证据及两年配对比较；不包含原始数据、权重或全部训练源码。\n\n实际训练过程见',1)
    path.write_text(s)

if __name__=='__main__':main()
