#!/usr/bin/env python3
"""Build an additive SDE-only reading release from research files; never import research code."""
from pathlib import Path
import argparse, ast, csv, hashlib, io, json, re, shutil, zipfile

ap = argparse.ArgumentParser()
ap.add_argument('--source', required=True)
ap.add_argument('--dest', required=True)
args = ap.parse_args()
SRC, DST = Path(args.source).resolve(), Path(args.dest).resolve()
assert SRC != DST and not (DST / 'project').exists(), 'Use a separate empty export/clone'
RUN = SRC / 'sde/experiments/alignment_error_diagnostic_20261120'
AUD = SRC / 'project/runs/probability_audit_20261201'
records = []
def sha(b): return hashlib.sha256(b).hexdigest()
def write(p, t):
    p = DST / p; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t.strip() + '\n', encoding='utf-8')
def cp(p, target):
    p = Path(p); b = p.read_bytes(); q = DST / target
    q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(b)
    records.append(dict(source=p.relative_to(SRC).as_posix(), published=target, bytes=len(b), sha256=sha(b)))
def js(p): return json.loads(p.read_text())

# Manuscripts are immutable snapshots of the user's latest local source, not overwritten drafts.
for lang in ('en', 'zh'):
    d = SRC / f'sde/manuscripts/wpf_powerspace_sde_{lang}'
    for name in ('main.tex', 'refs.bib', 'IEEEtran.cls', 'IEEEtran.bst', 'main.bbl', 'main.pdf'):
        if (d/name).exists(): cp(d/name, f'manuscripts/{lang}/{name}')
    for p in sorted((d/'figs').glob('*')):
        if p.suffix in {'.pdf', '.png', '.jpg', '.eps'}: cp(p, f'manuscripts/{lang}/figs/{p.name}')

# Full original files, including locally imported dependencies. Files retain research paths.
names = set('swode_joint swode2 proto_data2 roll_data data_quality2 baselines_joint det_joint ts_baselines odd_eval prov_summary cover_multi pool20 pool20c pool20nb pool20m fig_data fig_data_pooled make_figs_pooled car_check cs_check diag_cond diag_cover cf_adapt cf_summary'.split())
todo = list(names)
while todo:
    name = todo.pop(); p = RUN/'code'/f'{name}.py'
    if not p.exists(): raise FileNotFoundError(p)
    for node in ast.walk(ast.parse(p.read_text())):
        deps = [a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else [])
        for dep in deps:
            if dep not in names and (RUN/'code'/f'{dep}.py').exists(): names.add(dep); todo.append(dep)
for name in sorted(names): cp(RUN/'code'/f'{name}.py', f'code/sde/{name}.py')
for name in ('sampling_audit.py','mc_dropout.py','metrics.py','summarize.py','ts_baselines.py','export_inputs.py'):
    cp(AUD/name, 'code/probability_audit/'+name)

result_names = ['fig_data_pooled.json','fig_data.json','pool20.json','pool20c.json','pool20nb.json','pool20m.json','cf_summary.json',
                'cs_check.json','diag_acf_deseason_20261126.json','diag_dep_consistency_20261126.json','diag_traj_metrics_r3_20261126.json']
result_names += [f'{prefix}_{r}_main{tail}.json' for r in ('JL','FJ') for prefix,tail in [('prov_summary','_ref_J_SW_cdea_car_nt_odd'),('cover_multi','_odd')]]
for name in result_names: cp(RUN/'output_summary'/name, 'evidence/sde/'+name)
if (RUN/'output/car_check_20261128.json').exists(): cp(RUN/'output/car_check_20261128.json','evidence/sde/car_check_20261128.json')
for name in ('RESULTS_CN.md','SAMPLING_SUMMARY.json','SAMPLING_SUMMARY.csv','MC_DROPOUT_SUMMARY.json','VERIFICATION.json'):
    cp(AUD/name, 'evidence/probability_audit/'+name)
full = (RUN/'RESULTS_joint_20261126_CN.md').read_text()
excerpt = full[full.index('## 25.'):]
write('evidence/sde/RESEARCH_LOG_SECTIONS_25_ONWARD_CN.md', '# SDE 研究记录摘录（历史解释须服从当前证据台账）\n\n这是原记录第 25 节以后的原文，不是新的统一结论。文中保留旧文件路径、当时的称谓、旧成员数与阶段判断；正文数值以 docs/04_RESULTS_LEDGER_CN.md 指定的数据键为准。迁移实验仅为补充，不进入主论文。\n\n原始文件 SHA256：`'+sha(full.encode())+'`\n\n'+excerpt)
records.append(dict(source='sde/experiments/alignment_error_diagnostic_20261120/RESULTS_joint_20261126_CN.md',published='evidence/sde/RESEARCH_LOG_SECTIONS_25_ONWARD_CN.md',transformation='verbatim excerpt from section 25 with status header',source_sha256=sha(full.encode())))
cp(SRC/'project/figures/sde_framework_v7_20261201/sde_framework_v7_final.png','figures/framework_v7.png')

write('docs/00_GEMINI_START_HERE_CN.md', r'''
# 给 Gemini：先重置上下文，再阅读完整 SDE 论文材料

本包是 2026-12-01 的 SDE 专用发布。当前唯一论文主线是 **Weather-Driven Neural SDEs for Wind Power Trajectories with Persistent Uncertainty**。请把本包视为新的研究上下文；此前对话中的方法和数字不自动适用。

## 本次工作与旧方法的界限

当前研究是按省共享训练、逐风场评价的 **24 h / 96 个 15 min 点的功率轨迹概率预测**，主模型 `J_SW_cdea_car`。当前论文不使用早期 0–6 h W0/TF*、SEL、三距离环、区域功率记忆、ERA5 特权校正、共享后逐场微调等贡献叙事。代码中保留的其他 SDE 变体是对照，不是最终模型。WODE 连续天气表征作为继承的构件和基线仍然相关。

请先阅读本包，不能根据历史记忆、任务书摘要或上一轮生成文本假装已经阅读正文。附件被截断时，只报告实际读取到的范围。

## 阅读顺序与完整性

1. `gemini/01_COMPLETE_RESEARCH_BRIEF_CN.txt`：科学问题、模型输入输出、协议、结果台账、当前稿待修问题、图示规范。
2. `gemini/02_ENGLISH_MANUSCRIPT_AND_REFERENCES.txt`：**完整**英文 main.tex、refs.bib 和当前 bbl；这是改稿起点。`manuscripts/en/main.pdf` 供查看排版。
3. `gemini/03_MODEL_AND_PROTOCOL_CODE.txt`：关键模型、数据协议、训练与基线的完整实现，不是伪代码。
4. `gemini/04_RESULTS_AND_EVIDENCE.txt`：完整关键汇总 JSON、概率核查及研究记录摘录；正文数字可定位到文件和键。
5. `figures/framework_v7.png`：新框架图审阅稿。以 docs/06_FIGURE_GUIDE_CN.md 为解释；它还未替换当前稿中的图。

每份 txt 的文件块都有 BEGIN/END、来源路径、字节数和 SHA256，包尾有 END BUNDLE。首次答复请列出实际读完的文件，引用当前英文引言中的一句原文，说明 eq:car 的噪声形式，并准确指出一处结果的数据来源。无法读完的附件不能列为已读。

## 希望交付什么

先完善**英文全文**：修正科学事实和论证跳步，优化标题、摘要、引言、方法叙述、结果分析与讨论，使其符合论文规范且可读。不要按代码执行顺序写成操作手册；公式、模块输入输出与数值仍须忠于已验证实现。

以 docs/05_MANUSCRIPT_REVIEW_CN.md 的核查事项为起点。保留合理的叙事自由，但不能创造新实验、虚构引文、扩大结论。尤其不要把“论文当前写着”当作“证据已成立”。

交付：修改后的完整英文 main.tex（或可应用且有上下文的 diff）；按章节列出的实质修改；每项新增/调整数字的文件和 JSON 键；尚需作者确认的参考文献/作者信息清单。英文内容定稿后，再**逐段翻译为中文**，保持公式、表格、数字、引用和结论一一对应，不独立写另一套故事。

如有真实可用的终端及 USTC 登录，可拉取作者的最新网页稿、合并改动、编译并回传；不要用旧快照覆盖更晚改动。英文项目：<https://latex.ustc.edu.cn/project/6b0d96edb9724a2088c89578>；中文项目：<https://latex.ustc.edu.cn/project/6b0d96efb9724a2088c8958f>。若没有这些能力，直接基于完整附件交付 LaTeX/补丁即可；无需反复索要登录或声称已经连接。包内不包含登录凭证。

## 使用优先级

当前真实代码与匹配协议的结果 → 新证据台账和核查文档 → 当前英文稿（待润色）→ 研究记录中的阶段性解释。发生冲突时明确指出，不挑效果较好的版本。原始 JSON 中 NaN 表示缺失，不能当零。原始代码包含本机数据路径且部分脚本在 import 时启动任务；本包供阅读核查，禁止为了润色直接运行训练脚本。
''')

write('docs/01_RESEARCH_SUMMARY_CN.md', r'''
# 当前研究的科学问题、贡献与故事线

## 一句话定位

在已知逐小时天气预报和最近功率的条件下，从当前实测功率出发，在功率空间描述未来一天的随机演化，生成能够表达误差持续性的轨迹集合，并分别检验边际、时间依赖和日均功率的不确定性。

这里“轨迹集合”是条件联合分布的样本。调度或储能关心连续数小时偏低的概率，而不仅是每个时刻的区间；相同边际分布可能对应完全不同的持续短缺。这是应用动机，本研究没有验证实际调度收益。

## 科学问题与方法回答

小时级、0.25°天气给出大尺度条件，不能唯一确定15分钟功率。插值对齐时间轴，不能创造未观测的微尺度天气。功率转换、运行状态和预报误差都可能贡献剩余不确定性，本研究不从功率残差中识别唯一物理来源。

核心问题：**如何在给定可用预报与观测初值时，描述未来功率不确定性沿轨迹传播、累积和持续的方式？**

1. 用继承 WODE 的连续天气表征组织条件；它不是本文新发明的天气超分辨率方法。
2. 直接演化功率状态，漂移响应天气表征的变化及当前条件；状态依赖扩散在积分过程中不断引入新创新，并影响之后的路径。
3. 加入独立、平滑、均值回复的功率水平偏移，给持续数小时的同向偏离一个显式统计自由度。它在功率水平上合成，不反馈进主状态。
4. 数值积分实现条件过程的样本路径，得到完整预测集合。概率分数、集合中位数 MAE 和集合均值 RMSE 都针对同一集合。

## 建议的贡献层次

| 层次 | 可以提出的贡献 | 证据与边界 |
|---|---|---|
| 主体框架 | 从实测初值出发、由预报天气条件化的功率空间神经 SDE，用统一路径分布联系边际和时间依赖 | 55场主表及强概率对照；不能宣称 SDE/CDE 或连续天气路径本身首次出现 |
| 随机结构 | 对本任务比较局部随机创新与显式持续水平偏移的作用 | 去扩散有较稳健退化；慢偏移对VS/日均CRPS是较小、依赖汇总范围的补充，非各指标显著 |
| 实证评价 | 在共享参数、逐场预测的设定下，用强copula、生成基线、消融、种子与采样敏感性检查界定收益 | 5种子主表、15/20种子选择性对照；无跨年盲测和联合空间情景性能主张 |

“天气强迫 + 自主项”是解释模型的结构组织，二者独立必要性的消融证据不稳健。状态无关漂移对照还改变随机结构，不能将所有差异归因于状态依赖。模型初始化与短时效优势相容，但没有单独证明因果。

## 建议的全文递进

引言依次回答：为什么需要路径 → 有哪些已知条件、哪些不确定性仍存在 → 现有方法如何建模时间依赖 → 本文选择什么结构 → 用什么实验判断它是否有用。对相关文献应具体比较，避免“所有 copula 都没有状态依赖”“一个布朗运动只能产生一个时间尺度”等普遍断言。

方法按“已知信息与单位 → 天气/历史条件 → 从实测出发的功率动力学 → 持续水平偏移 → 数值采样与训练”写。先解释变量含义，再给紧邻的公式。实现细节放表或附录，不必将无效消融写成方法亮点。

实验先给同集合口径主表，再给强对照的扩种子与分省结论，再展示校准/时效，最后用消融回答随机成分的作用。把5种子点估计和20种子区间分开。主表55场平均优势与某一省RMSE并非最佳可以同时成立。

讨论区分整体模型的价值、慢偏移的有限增量和适用范围。结论回答原科学问题，不增加未检验的物理因果、实时业务收益或任意分辨率精度主张。

## 当前总体判断

完整模型有作为日前轨迹概率预测论文主体的证据。最强支持是合理的条件路径建模与扩散消融；显式慢偏移更适合作为针对持续不确定性的有解释力的小补充。最强copula的20种子55场合并CRPS差异约+0.71%，但分省福建区间含0；不要把它写成普遍且大幅的胜出。详细数字和不同分母见结果台账。

不建议为故事好看重新引入早期区域实况贡献，也不建议把相关性分析提升为物理机制识别。主线应是“条件轨迹如何定义、随机结构提供什么、证据支持到哪里”。
''')

write('docs/02_MODEL_AND_CODE_MAP_CN.md', r'''
# 模型结构、输入输出与代码地图

## 最终模型身份

主模型 `J_SW_cdea_car`，常见结果名后缀 `_nt`。当前协议采用 `JNT=1`、`JESI=1`；`JNT` 将显式时效/钟点从天气路径中移走，`JESI` 使用训练年份留出周进行早停和基线残差拟合。它按省共享参数，无主表逐场微调。

`J_SW_cdeaU` 是慢随机强迫加在漂移上的OU对照，`J_SW_cdeaU_car` 同时含U与CAR，是另一个变体；**最终模型没有U**。类名 WODE 和其返回的均值路径不等于最终模型“确定性预测 + 末端噪声”：`head_feats` 对最终模型将均值路径置零，只使用天气路径、天气变化率和历史上下文。

## 模块接口

| 模块 | 输入 | 输出 | 作用 |
|---|---|---|---|
| 天气编码 | 当时可用的25个逐小时预报节点（覆盖0–24h）、场站身份及季节条件 | 32维天气节点、天气摘要 | 双向LSTM + 映射；双向读取未来预报不等于读取未来观测 |
| 连续天气表征 | 天气节点和摘要 | H(t)，实际计算路径为97个15min节点 | Hermite基线 + 节点间门控残差ODE，继承WODE；不是实测天气重建 |
| 本站功率历史编码 | 前24h、96个15min功率值 | 32维c | LSTM，平均/末状态拼接投影 |
| 实测初值通路 | 最新功率P(t0)/C | w(0)=P(t0)/(1.05C) | 所有成员同一起点 |
| F网络 | w、规范化H、c | 32维天气响应向量 | 与天气变化率内积形成天气强迫 |
| a网络 | w、H、c、lead/24、钟点sin/cos | 标量自主漂移 | 容许固定编码天气下的演化，不强制物理平衡或回复律 |
| b网络 | w、H、c | 正标量扩散幅度 | 与边界形状相乘调节局部随机创新 |
| CAR慢偏移 | 独立布朗噪声B、正参数lambda_V/gamma_V/kappa，零初值 | V(t)与平滑后的X(t) | V提供相关强迫，X提供持续功率水平偏移；不读取区域功率 |
| 功率合成 | w、X | 有界功率过程u | 状态相关缩放 + clip；不是额外学习的解码器 |
| 轨迹采样 | 模型参数、条件/初值、独立W/B噪声路径 | M×96条目组成的样本集合 | 5min投影Euler–Maruyama；评价M=200 |

天气通道及代理特征的实际拼装见 `proto_data2.py`/`swode_joint.py`，不要套用旧缓存的“14通道、8个未来节点”。场站身份通过天气编码进入模型，不是区域邻站观测。

## 方程与变量

```text
dw = [F(w,H,c) · Hdot + a(w,H,c,tau,hour)] dt
     + b(w,H,c) sqrt(w(1-w)+delta) dW
dV = -lambda_V V dt + gamma_V dB
dX = kappa (V-X) dt
u  = clip(w + 2 sqrt(w(1-w)+delta) X, 0, 1)
w(0)=P(t0)/(1.05 C), V(0)=X(0)=0, delta=0.01
reported power P/C = 1.05 u
```

W与B独立，gamma_V是参数名，**没有额外乘V**。X没有反馈到w。w本身已是随机状态，而非确定性中心曲线。慢过程零初值后逐渐建立方差；正参数有平稳极限，不意味着从t0就平稳。Var∞(X)=gamma_V² kappa/[2 lambda_V(lambda_V+kappa)]。sqrt项在边界不为零，投影/截断保证数值有界，不能仅凭sqrt项证明有界SDE。

## 实现与概念的对应

`swode2.py::WODE.forward` 返回 m[B,97] 与 H[B,97,32]，历史上下文存在 `_cy`。主模型不使用m预测功率；`swode_joint.py::head_feats` 拼接 `[H,dHt(H),c]`，送入 `CDEHead`。`dHt` 是15min节点的前向差分，末点复用末次差分，除以0.25h。`simulate` 在5min子步对这些特征线性插值，并非每子步重新求解析H导数。

`CDEHead.F` 和a有两层64维隐藏层；b只有一层64维隐藏层。主状态经每个5min步clip到[0,1]。CAR子步先用旧V更新X，再更新V；输出端在15min时刻合成并clip，最后乘1.05。Python局部变量u承载论文w，不能只看变量名误判状态含义。

目前接口固定输出96个15min点。连续时间数学形式可扩展到其他查询网格，但未实现/验证的任意查询接口与其他分辨率精度不能作为已完成实验。

## 训练

第一阶段以观测15min转移的高斯近似NLL初始化天气编码和局部动力学，慢偏移不进入此损失。第二阶段模拟完整轨迹，优化15min fair CRPS、小时平均fair CRPS与ES/sqrt(96)。第二阶段联合更新参数，因而两阶段设计**不保证**快慢成分统计可辨识或绝不互相补偿。

fair CRPS使用M(M−1)分母；训练模拟M=4，早停评分使用另行配置的集合，评价主表M=200。这三个成员数不可混同。参数和早停细节以 `nll_phase`、`crps_phase` 及实际主模型分支为准，不执行脚本来阅读。

## 关键源文件

| 目标 | 仓库路径与定位 |
|---|---|
| 最终变体、协议开关、共享训练 | `code/sde/swode_joint.py`：ABL、make_abl_head、head_feats、nll_phase、crps_phase及文件末尾主训练分支 |
| 天气/历史编码、漂移/扩散、采样、损失 | `code/sde/swode2.py`：Herm、WODE、CDEHead、simulate、onestep_nll、ens_loss |
| UTC/BJT、数据、QC | `code/sde/proto_data2.py`、`roll_data.py`、`data_quality2.py`及其依赖 |
| 概率/确定性基线 | `code/sde/baselines_joint.py`、`det_joint.py`、`ts_baselines.py` |
| 冻结模型评价 | `code/sde/odd_eval.py` |
| 55场汇总与bootstrap | `code/sde/fig_data_pooled.py`、`pool20.py`、`pool20c.py`、`pool20nb.py` |
| 成员数与dropout检查 | `code/probability_audit/` |

代码是完整原文件，包括对照分支和共享依赖，没有为了讲故事重写。运行需要私有数据、权重和服务器路径；这是证据阅读包，不是下载即可训练的独立软件包。
''')

write('docs/03_PROTOCOL_AND_METRICS_CN.md', r'''
# 数据、时间对齐与评价口径

| 项目 | 当前SDE协议 |
|---|---|
| 训练/评价风场 | 吉林53/18，福建37/37；共55个评价场站 |
| 训练 | 2022–2023，福建从2022年8月开始；训练年份留出周用于早停及基线残差拟合 |
| 开发/指定评价 | 2024偶数月开发、奇数月评价，月首/月末边界排除；不等于整个2024未见盲测 |
| 功率起报 | 每日北京时间23:00 = UTC15:00 |
| 天气初始化 | 同日UTC00:00 = 北京时间08:00，因此功率起报时weather age为15h |
| 天气有效时刻 | 气象预报提前期15–39h，覆盖功率时效0–24h，共25个小时节点 |
| 空间取值 | 每站取周边四个0.25°格点，双线性采样；不是输入整个区域格点图 |
| 历史/目标 | 历史24h；目标从BJT23:15到次日23:00，96个15min点 |
| 内部/报告单位 | 内部P/(1.05C)；报告P/C。内部w=1对应1.05C，并非严格额定功率C |
| ERA5角色 | Pangu初始化来源；训练期代理拟合；事后QC。未来ERA5不作为预测模型输入 |
| QC | 缺失、冻结功率、疑似停机/限电等历史/目标质量掩码，含ERA5辅助诊断；评价是清洗样本条件下的表现 |

不要套用旧0–6h项目的56站、2023选择、固定11月剔除或12h业务缓存协议。当前SDE论文既不是实时ERA5观测输入，也没有验证上线气象服务的实时可用性；准确表述为ERA5初值后报/准业务时间设定。不能通过删除事后QC描述来宣称完全实时业务评估。

## 所有概率模型用同一集合口径

确定性骨干的一条功率曲线是原始点预测；“骨干 + 残差Gaussian copula”才是完整概率基线。它在训练年份留出周拟合误差的条件尺度/位置及跨时刻依赖，然后生成相关残差轨迹与点曲线合成。WODE基线采用功率分档，其他骨干细节见对应代码；不是所有基线都只加独立噪声。

评价主表所有模型统一200成员：CRPS对最终集合；MAE对逐时刻集合中位数；RMSE对逐时刻集合均值。原JSON的 `deterministic` 节仍保留原始点输出指标，只能作为另一个清楚标注的对象，不能与集合概率指标混入同一模型行。当前表从 `models` 节或经核查的55场汇总读取。

主表为seeds0–4；强对照及部分消融另有15/20种子。开发期常用50成员，奇数月200成员，同一比较内成员数相同。两省两期的合并分析应注明此差异，不说所有实验一律200。

## 汇总与百分比不可混用

主表先计算逐场站指标，再对55场和种子等权平均；RMSE是逐场RMSE的平均，不是把所有误差池化后开根号。

`fig_data_pooled.json.main[*].impr` = 100×(1−ours/comparator)，可写“相对对照降低”。该JSON的 `gauss20`/`ablations`，以及 `pool20*.json` 的 `rel` = 100×(comparator/ours−1)，正值表示对照更差。两种数值分母不同，不能直接换措辞；1.6%降低与+0.71%还属于不同种子集合。

主表与 `fig_data_pooled.gauss20` 按55场等权，吉林占18/55、福建37/55。`pool20c.noU.avg4` 先分省分期计算相对差，再对四个“省×期”单元等权平均，**不是55场等权**；`avg_odd` 对两个省的奇数月相对差等权。多尺度表必须准确说明此口径。

`fig_data_pooled.py` 的时效曲线先在每个目标时刻按有效观测数量累计CRPS，再合并小时，属于有效观测加权，与主表逐场等权不同。需要统一图表口径时应重新计算，不能只改图注称“逐场等权”。

ACE先按每场/seed各名义覆盖水平取绝对偏差，再平均；它通常不等于把全体场站覆盖率先平均后的曲线偏差。`cover_multi`及主表为10个水平(10%到90%加95%)；`pool20c`多尺度ACE为9个水平(10%到90%)。这两个ACE不要默认为同定义。

置信区间主要为seed与风场的配对重抽样，条件于当前评价日期，不包含未知未来年份的不确定性。主表JSON中的farm_ci/date_ci与20种子两层bootstrap不是同一个区间。区间含0表示差异未明确，不能据此证明非劣效；区间不含0也不证明跨场景普遍成立。

## 采样与dropout补充

50/100/200研究是固定200成员集合上，五次随机排列形成嵌套无放回子集，非新训练种子，也不估计200相对无限集合的误差。MC dropout是Transformer/TiDE已有检查点、p=0.1、200次随机前向，不叠加copula且不校准；只支持对该具体设置的结论。
''')

write('docs/05_MANUSCRIPT_REVIEW_CN.md', r'''
# 当前英文稿：润色前应处理的事实与论证问题

当前英文全文为 `manuscripts/en/main.tex` 的原样快照。它比先前阅读分支更晚；我们没有在本次发布中替作者改写正文。以下是代码/证据核查发现，供Gemini修改时使用，不能忽略它们而直接润色旧说法。定位用唯一短语，行号可能随编辑变化。

| 当前稿定位/说法 | 建议与依据 |
|---|---|
| “Trajectories can be evaluated at arbitrary times because the SDE is integrated on a time grid that contains every query time” | 当前simulate固定96个输出/5min子步，天气变化率来自15min节点差分；没有通用query-time接口。区分数学形式的潜在扩展与已实现/验证能力。方法数值段写明实际近似，摘要不将任意查询作为已验证贡献。 |
| “a single white-noise diffusion provides only one time scale” | 一般非线性/多维SDE不受此限制。单指数性质应限定到特定线性回复模型。CAR是显式建模选择，非由所有单扩散不足必然推出。 |
| “which prevents either of them from absorbing the variability that the other is intended to represent” | 两阶段初始化不保证成分可辨识，第二阶段会联合更新。改为提供不同训练信号/有助初始化，不写严格分解或物理归因。 |
| “the drift and diffusion networks ... two hidden layers of 64 units”及实现表 | CDEHead.F/a两层64，b一层64。修正表格，参数量及GPU耗时若无核查记录宜谨慎表述。 |
| “on the evaluation period ... best value of every score among all listed models” | 55场平均、当前列出copula等主表范围内点估计成立；不可扩展为每省、每场或包含新增dropout的所有指标最优。补充采样与dropout附录。 |
| Table scale/caption “averaged over farms and over the development and evaluation periods” | pool20c/nb的avg4实际是四个省×期相对差等权，不是55场同权合并。表注明确，不能悄悄换汇总方法却沿用数值。 |
| Fig lead/caption “averaged over all 55 farms” | fig_data_pooled的lead按有效观测计数加权。解释为跨有效观测的时效汇总，或另行一致重算后再改图。 |
| “the state-dependent shape is retained for its boundedness” | delta>0时形状因子不能保证有界；投影和输出clip才保证数值有界。内部上界还对应1.05C而非C。 |
| 高功率偏窄“because errors caused by curtailment and outages ...” | 这是解释假设，当前还有停机/限电QC，不能说已定量识别该原因。用“可能”并承认其他成因。 |
| 对copula/生成模型统一声称不能锚定初值、不随条件变化、不满足边界 | 限定到本研究采用的具体对照实现。相关方法可以有条件依赖、截断或初值约束；不要泛化整个方法类。 |
| 稿件中未保留完整MC dropout和50/100/200结果 | evidence/probability_audit/中核查已完成；不能因正文暂缺而当成未做，也不能只报告其中有利结果。 |
| 稿件称“independent period” | 正文已说明2024偶/奇交错且旧项目用过2024。摘要用指定评价月份或清楚限定，避免全局未见/未来跨年盲测暗示。 |

## 本轮核查还更新了两个旧说法

早期文档写迁移仅7/10种子；当前 `cf_summary.json.seeds` 已为0–9共10个。该补充实验按既定写作范围仍不进入主论文，但不能继续报告“未完成7/10”。

早期“所有模型均为200成员”只适用于奇数月主表及该次概率核查；开发期及合并组件实验还有50成员，不能把简写扩展到整个研究。

## 文风与交付重点

让题目/摘要先说轨迹与持续不确定性，方法逐步引入变量，不把V/X说成未定义的中间符号。正文减少审计式提醒，把协议与适用边界集中到数据/讨论，保留关键限定即可。图展示完整流程，WODE继承关系放正文引用。

参考文献 `refs.bib` 的 VERIFY/WODE待补条目必须核实，不能因为存在citation key就认定元数据正确。作者、单位、基金待作者提供。当前PDF是现有本地编译输出的快照，本次没有重新编译或与在线稿同步；若在线稿更新更晚，先合并再改。

本次只组织证据与发布，不更换模型、不重选结果、不新增训练。Gemini若发现必须新增实验才能成立的句子，应删减/降格或列为后续建议，不能编造实验补齐故事。
''')

write('docs/06_FIGURE_GUIDE_CN.md', r'''
# 当前框架图与图注

`figures/framework_v7.png` 是最新独立框架图审阅稿，还未替换论文中的旧结构图。原图由GPT Image生成，旧版保留在本地；本次仅复制现有v7，没有重新绘图。

主线必须是 **输入编码 → 条件随机过程模型 → 轨迹采样 → 多条样本轨迹**。下方面板展开“过程模型定义”，而非把SDE整体叫sampling。模型给出条件规律，采样用独立布朗路径和数值积分实现轨迹；不是先得到一个完整随机数组再从数组抽样。

dW驱动主功率状态w；dB驱动V，V经平滑动力学形成X；w和X形成u。两条噪声通路独立，X不反馈w。图中不能又把dB直接送进最终功率合成，又在详细图里送V而不解释。V是辅助均值回复强迫，X是平滑慢功率偏移，w是随机功率状态。避免“readout”用词，功率合成和trajectory sampling分开。

连续天气路径需要画以呈现完整模型，但来源在正文引用WODE，不作为新贡献。图不需要堆满公式；简洁主流程加模型展开框即可。所有示意曲线仅作结构解释，不能作为真实模型实验输出。

建议图注：

**Framework of weather-conditioned stochastic power forecasting.** Available hourly weather forecasts and recent power observations specify a conditional stochastic model. The power-state SDE is combined with an independent CAR(2) level offset, initialized at zero, to define the output power process. A separate numerical sampling stage realizes an ensemble using independent Brownian paths and projected Euler–Maruyama integration. All members start from the measured power. The expanded panels show the weather representation and the stochastic model; miniature curves are schematic.
''')

# Results ledger: numeric tables are read directly from evidence, no hand-transcribed replacements.
p = js(RUN/'output_summary/fig_data_pooled.json')
c = js(RUN/'output_summary/pool20c.json')
pool = js(RUN/'output_summary/pool20.json')
def est(x): return f"{x['rel']:+.2f}% [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
lines = ['# 当前实验结果台账（直接读取汇总文件）', '', '所有数值均来自本包原始证据；本次未训练或重算逐样本预测。JSON键与汇总方法列在各表旁。', '',
'## 1. 主表：2024奇数月，55场等权，seeds0–4，200成员', '',
'来源：`evidence/sde/fig_data_pooled.json["main"]`。每行是最终集合，MAE=中位数，RMSE=均值；下面保留六位小数便于核对。此表未包括后补的MC dropout，后者见第5节。', '',
'| 模型 | CRPS | MAE | RMSE | IS80 | ACE | Ours的CRPS胜场 |','|---|---:|---:|---:|---:|---:|---:|']
rows=[]
for name,v in p['main'].items():
    row={'model':name,**{k:v[k] for k in ('CRPS_15min','MAE_median','RMSE_mean')},'IS80':v.get('IS80'),'ACE':v.get('ACE'),'farms_ours_better':v['farms_ours_better']}
    rows.append(row)
    lines.append('| '+name.replace('+noise',' + copula')+' | '+' | '.join(f'{v[k]:.6f}' for k in ('CRPS_15min','MAE_median','RMSE_mean'))+' | '+ ' | '.join(f'{v[k]:.6f}' if k in v else '未汇总' for k in ('IS80','ACE'))+f" | {v['farms_ours_better']}/55 |")
lines += ['', 'Ours行的0/55只是其与自身相比的字段，应在论文表中写“—”。缺少IS/ACE的行不是0，不支持“已对所有列、所有模型验证最好”。', '',
'相对Gaussian+copula的5种子55场平均降低（分母为对照）：'+', '.join(f'{k} {p["main"]["Gaussian+copula"]["impr"][k]:.4f}%' for k in ('CRPS_15min','MAE_median','RMSE_mean'))+'；CRPS胜场43/55。', '',
'## 2. 强对照：20种子，与主表点估计分开', '',
'以下采用Δ=100×(对照/CAR−1)。`fig_data_pooled.gauss20`为55场同权；`pool20.{省_期}.HET.all`为分省结果。', '',
'| 范围 | ΔCRPS [95%CI] | 数据键 |','|---|---:|---|']
for per in ('odd','even'): lines.append(f'| 55场，{per}，20seeds | {est(p["gauss20"][per])} | fig_data_pooled.gauss20.{per} |')
for reg in ('JL','FJ'): lines.append(f'| {reg}，odd，20seeds | {est(pool[reg+"_odd"]["HET"]["all"])} | pool20.{reg}_odd.HET.all |')
lines += ['', '合并结果是较小优势；福建单独比较尚未明确。CI条件于当前评价日期，不等于未来跨年保证。', '',
'## 3. 组件消融', '', '| 消融 | 奇数月ΔCRPS [95%CI] | 种子 |','|---|---:|---:|']
for name,v in p['ablations'].items(): lines.append(f'| {name} | {est(v["odd"])} | {v["odd"]["n_seeds"]} |')
lines += ['', '来源：`fig_data_pooled.ablations`，55场同权。状态无关对照同时改变随机结构，不能独立识别状态依赖；弱效果不能包装为已成立机制。', '',
'慢偏移多尺度证据来自 `pool20c.noU.avg4`：**四个省×期相对差等权平均**，开发+指定评价期合并，20seeds。与上表汇总权重不同。', '',
'| 指标 | 去掉慢偏移后的Δ [95%CI] |','|---|---:|']
for metric in ('CRPS','MAE','RMSE','ES','VS','IS80','day_CRPS'): lines.append(f'| {metric} | {est(c["noU"]["avg4"][metric])} |')
lines += ['', '仅奇数月、两省相对差等权的日均CRPS：'+est(c['noU']['avg_odd']['day_CRPS'])+'，来自 `pool20c.noU.avg_odd.day_CRPS`。不能把合并期显著性称为纯评价期显著。CAR与OU总体相近；局部扩散也影响日均不确定性，两成分并非严格互斥时间尺度。', '',
'## 4. 时效与机制解释', '', '来源：`fig_data_pooled.lead_rel`。Gaussian copula相对CAR在0–3h CRPS高'+f'{p["lead_rel"]["Gaussian+copula"]["h0_3"]:.2f}%'+'；3–24h高'+f'{p["lead_rel"]["Gaussian+copula"]["h3_24"]:.2f}%'+'。曲线按有效观测加权，非逐场等权。与初值信息的短时效价值相容，但未单独隔离初始化的因果效果。', '',
'## 5. 已完成的采样及MC dropout核查', '', '详见 `evidence/probability_audit/RESULTS_CN.md` 与两个SUMMARY.json，包含逐模型/省数值、配对区间与胜率。', '',
'50相对200成员：fair CRPS变化不足0.06%，MAE高0.85%–1.48%、RMSE高0.52%–0.78%，80%覆盖低1.54–2.45个百分点。100相对200：MAE高0.29%–0.51%、RMSE高0.17%–0.25%。五次子集重复不是新增训练种子。', '',
'Transformer/TiDE两个省×5seeds共20个固定检查点评价已齐全。MC dropout p=0.1：相对同骨干copula，RMSE低约0.5%–1%，CRPS却高21.81%–32.79%，80%覆盖仅8.1%–23%。吉林Transformer+dropout RMSE0.121713，CAR0.122398，差异−0.56% [−1.51%,0.37%]，未明确。不得说所有地区所有点指标最好，也不能据此否定所有dropout方法。', '',
'## 6. 补充实验与缺口', '',
'跨场迁移 `cf_summary.json.seeds` 当前含'+str(len(js(RUN/'output_summary/cf_summary.json')['seeds']))+'个种子，已不再是旧报告的7/10。为完整记录保留，但既定论文范围不把它写成贡献；不同任务结果不能混入55场主表。', '',
'未在本包声称完成：任意查询网格验证、真实业务初值天气验证、未来独立年份评价、跨场联合概率校准、调度收益、独立物理误差源识别。样本筛选、one-hot场站身份及高功率区间偏窄是应报告的限制。']
write('docs/04_RESULTS_LEDGER_CN.md','\n'.join(lines))
write('evidence/MAIN_TABLE_NORMALIZED.json', json.dumps({'protocol':'2024 odd; 55 equally weighted farms; seeds 0-4; M=200; MAE ensemble median; RMSE ensemble mean','source':'evidence/sde/fig_data_pooled.json/main','rows':rows},ensure_ascii=False,indent=2,allow_nan=False))
buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);write('evidence/MAIN_TABLE_NORMALIZED.csv',buf.getvalue())

write('README.md', r'''
# Wind power trajectory forecasting with neural SDEs

This repository's current tree is dedicated to the **power-space neural SDE** study. The English manuscript is the master; the Chinese version is its translation. Earlier deterministic/regional-memory research is excluded from this publication tree and retained locally. Git history is preserved for provenance.

**给 Gemini 的入口：** [阅读任务与上下文重置](docs/00_GEMINI_START_HERE_CN.md)。请在新会话/新notebook中使用下列材料，并移除旧来源；更新GitHub文件不会自动清除Gemini历史记忆。

| 上传材料 | 内容 |
|---|---|
| [01 完整研究说明](gemini/01_COMPLETE_RESEARCH_BRIEF_CN.txt) | 科学问题、贡献、故事线、模型接口、数据协议、结果台账、稿件待修问题 |
| [02 英文全文与参考文献](gemini/02_ENGLISH_MANUSCRIPT_AND_REFERENCES.txt) | 完整main.tex、refs.bib、bbl，作为改稿起点 |
| [03 模型与协议源码](gemini/03_MODEL_AND_PROTOCOL_CODE.txt) | 关键结构、训练、采样、数据与基线代码全文 |
| [04 结果与证据](gemini/04_RESULTS_AND_EVIDENCE.txt) | 关键原始汇总JSON、成员数/dropout核查、研究记录摘录 |
| [框架图v7](figures/framework_v7.png) / [英文PDF](manuscripts/en/main.pdf) | 视觉参考，框架图仍为独立审阅稿 |

[一键下载上传包](gemini/GEMINI_SDE_UPLOAD_20261201.zip)；建议解压后上传四份txt及图/PDF，部分平台不直接读取zip内部。

## Repository map

- `docs/`：当前统一说明与证据边界；优先于旧记录中的阶段判断。
- `manuscripts/en/`、`manuscripts/zh/`：作者最新本地稿件快照，包含编译依赖和图；本次未改稿或在线同步。
- `code/sde/`：完整研究源文件及本地模块依赖，保留原始内容；包含对照分支，不代表所有分支都是主模型。
- `code/probability_audit/`：50/100/200成员与MC dropout核查。
- `evidence/`：主表、选择性扩种子、消融、校准及补充证据；缺失JSON值不等于零。
- `figures/`：当前框架图。
- `provenance/`：原文件映射、哈希、发布检查与完整性信息。

This is a manuscript/evidence reading release, not a standalone training distribution. Raw observations, weather archives, trained weights and full per-sample ensembles are not included. Research scripts retain server data paths and may execute work at import time; read them without importing them for manuscript review.

The reported study uses ERA5-initialized Pangu hindcasts, 2022–2023 training and interleaved 2024 development/evaluation months. It does not claim prospective live-operation performance. See [protocol](docs/03_PROTOCOL_AND_METRICS_CN.md), [results](docs/04_RESULTS_LEDGER_CN.md) and [manuscript issues](docs/05_MANUSCRIPT_REVIEW_CN.md) before editing scientific claims.
''')
write('.gitignore','__pycache__/\n*.pyc\n.DS_Store\n*.aux\n*.log\n*.blg\n.env\n.olcli.json\n')

keycodes = ['swode_joint','swode2','proto_data2','roll_data','data_quality2','baselines_joint','det_joint','ts_baselines','odd_eval']
groups = {
 '01_COMPLETE_RESEARCH_BRIEF_CN.txt':sorted(DST.glob('docs/*.md')),
 '02_ENGLISH_MANUSCRIPT_AND_REFERENCES.txt':[DST/'manuscripts/en'/n for n in ('main.tex','refs.bib','main.bbl') if (DST/'manuscripts/en'/n).exists()],
 '03_MODEL_AND_PROTOCOL_CODE.txt':[DST/'docs/02_MODEL_AND_CODE_MAP_CN.md']+[DST/f'code/sde/{n}.py' for n in keycodes],
 '04_RESULTS_AND_EVIDENCE.txt':[DST/'docs/04_RESULTS_LEDGER_CN.md',DST/'evidence/MAIN_TABLE_NORMALIZED.json']+sorted(DST.glob('evidence/sde/*'))+sorted(DST.glob('evidence/probability_audit/*')),
}
bundles={}
for name, paths in groups.items():
    parts=['SDE ONLY — 2026-12-01. Read docs/00_GEMINI_START_HERE_CN.md. English first, then faithful Chinese translation.\n']
    manifest=[]
    for pth in paths:
        b=pth.read_bytes(); rel=pth.relative_to(DST).as_posix(); b.decode('utf-8')
        parts.append(f'\n===== BEGIN FILE {rel} =====\nSHA256: {sha(b)}\nBYTES: {len(b)}\n\n'+b.decode('utf-8')+'\n===== END FILE '+rel+' =====\n')
        manifest.append(dict(path=rel,bytes=len(b),sha256=sha(b)))
    parts.append('\n===== END BUNDLE '+name+' =====\n')
    write('gemini/'+name,''.join(parts)); b=(DST/'gemini'/name).read_bytes()
    bundles[name]=dict(bytes=len(b),sha256=sha(b),files=manifest)
write('gemini/00_START_HERE_CN.md',(DST/'docs/00_GEMINI_START_HERE_CN.md').read_text())
write('gemini/UPLOAD_MESSAGE_CN.txt','请以本次SDE专用材料重置上下文，不沿用旧W0/区域实况方法记忆。先完整阅读01–04附件和当前英文稿，按00说明报告实际读取范围，再修改英文全文以完善逻辑与论文表达；英文定稿后逐段翻译中文。所有数字核对04数据键，重点处理01中稿件核查事项。不能联网/连接USTC时直接返回完整LaTeX或可应用diff，无需停在能力说明。')
write('provenance/SOURCE_MAP.json',json.dumps({'date':'2026-12-01','source_files':records},ensure_ascii=False,indent=2))
write('gemini/MANIFEST.json',json.dumps({'date':'2026-12-01','bundles':bundles},ensure_ascii=False,indent=2))
cp(Path(__file__), 'tools/build_sde_release_20261201.py')
cp(Path(__file__).with_name('verify_sde_release_20261201.py'), 'tools/verify_sde_release_20261201.py')
# Keep source-map complete after including this script.
write('provenance/SOURCE_MAP.json',json.dumps({'date':'2026-12-01','source_files':records},ensure_ascii=False,indent=2))
with zipfile.ZipFile(DST/'gemini/GEMINI_SDE_UPLOAD_20261201.zip','w',zipfile.ZIP_DEFLATED) as z:
    for pth in sorted((DST/'gemini').iterdir()):
        if pth.suffix in {'.txt','.md','.json'}: z.write(pth,pth.name)
    for name in ('figures/framework_v7.png','manuscripts/en/main.pdf'): z.write(DST/name,Path(name).name)
print(json.dumps({'source_copies':len(records),'code_files':len(names),'bundles':{k:v['bytes'] for k,v in bundles.items()},'destination':str(DST)},ensure_ascii=False))
