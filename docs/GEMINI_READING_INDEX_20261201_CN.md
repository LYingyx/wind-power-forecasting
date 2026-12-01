# Gemini 阅读入口：SDE 论文与实验（2026-12-01）

**新增概率基线与采样核查已完成：** 所有主表模型统一为 200 条轨迹，MAE 取集合中位数、RMSE 取集合均值。50/100/200 敏感性检查及 Transformer/TiDE 的 MC dropout（两省 × 5 seeds，固定训练 dropout p=0.1）见[完整结果](../project/runs/probability_audit_20261201/RESULTS_CN.md)或[06 独立附件](gemini_20261201/06_PROBABILITY_BASELINE_AUDIT.txt)。Dropout 的 RMSE 可更低，但区间严重不足；不得写所有点指标全面最佳，也不得把这一负结果推广到所有 dropout 概率模型。

**改稿任务请从 [Gemini SDE 论文修改任务书](GEMINI_SDE_WRITING_BRIEF_20261201_CN.md) 开始**（[独立 TXT 附件](gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt)）。它说明具体方法逻辑和结果位置，并要求连接两个 USTC 项目，基于当前初稿直接完成修改、回传和编译。

**网页 Gemini 无终端时改用 [分段润色任务](GEMINI_WEB_REVISION_20261201_CN.md)及 [04 英文全文与证据单附件](gemini_20261201/04_WEB_ENGLISH_EDITING_PACKET.txt)**。先审阅英文摘要与引言，由 Codex 校验与同步；不再依赖模型自行打开仓库链接或登录 USTC。

当前任务是 **日前 24 h、15 min 分辨率的功率空间神经 SDE 概率轨迹预测**。11 月 19–21 日以前的 55 场、0–6 h 确定性研究属于历史路线，不能与本轮拼接指标或贡献。

## 先读这五项

1. [英文主稿、中文翻译与主表口径修订](../manuscripts/english_first_20261201/README_CN.md)。以英文为唯一主稿；主表已统一为最终集合指标，原始确定性点预测另存。
2. [当前英文主稿](../manuscripts/wpf_powerspace_sde_en/main.tex)、[英文 PDF](../manuscripts/wpf_powerspace_sde_en/main.pdf)、[中文翻译稿](../manuscripts/wpf_powerspace_sde_zh/main.tex)与[中文 PDF](../manuscripts/wpf_powerspace_sde_zh/main.pdf)。两版已回传并在线编译，通过[回读核验](../manuscripts/ONLINE_SYNC_20261201.json)；`review_20261201/` 是历史版本。
3. [当前实验概览](../project/runs/alignment_error_diagnostic_20261120/summary_overview_CN.md)。这是研究记录原文，其中较强的机制表述须结合修订说明审视。
4. [完整结果记录](../project/runs/alignment_error_diagnostic_20261120/RESULTS_joint_20261126_CN.md)，先读第 25–29 节。文件开头是较早模型与开发期结论，不代表最终 CAR 结果。
5. [汇总 JSON](../project/runs/alignment_error_diagnostic_20261120/output_summary/)：`pool20.json`、`pool20c.json`、`pool20nb.json` 分别支持跨种子比较、慢偏移合并分析、短时扩散比较。

## 可以支持的结论与边界

| 内容 | 当前证据 |
|---|---|
| 比较对象 | `J_SW_cdea_car`；吉林 53 场共享训练/18 场评价，福建 37 场训练/评价 |
| 时间轴 | 功率在北京 23:00 起报，Pangu 初始化为当天 UTC 00:00/北京 08:00，气象预报年龄 15 h；目标为其后 96 个 15 min 点 |
| 数据划分 | 2022–2023 训练；2024 偶数月开发、奇数月指定评价；不能把整个 2024 称为全局未查看的盲测 |
| 主表 | 种子 0–4；选择性扩种子比较为 15 或 20 个种子，不能假定所有模型都有 20 个种子 |
| Gaussian-copula 强对照 | 20 种子吉林奇数月 CRPS 比 CAR 高 1.42% [0.72,2.13]；福建高 0.36% [-0.58,1.28]，不能认定超过 |
| 短时扩散 | 15 种子下，去掉后两省两期 CRPS 均变差约 1.1%–2.7% |
| 慢偏移 | 20 种子、开发+评价合并：VS +0.41%、日均 CRPS +0.68% 的区间不含零；15 min CRPS +0.17% 区间含零，不能写成全面显著收益 |
| 架构细项 | CAR 相对 OU 精度接近；漂移拆分和复杂天气路径的独立收益未稳健确立；状态无关漂移对照同时改变随机结构 |
| 数据质量 | 主表使用事后质量掩码，包含 ERA5 辅助异常识别；不是所有业务时刻的无条件指标 |
| 未完成证据 | 跨场迁移 `cf_summary.json` 以快照中的 `seeds` 为准；本次捕获 7/10 个种子，不作为完成的主贡献 |

相对差统一为 `100 × (对照评分 / CAR 评分 − 1)`，正值表示对照更差。开发集和评价集合并的分析需明确标注。快扰动也影响日均不确定性，不能写成快慢作用完全分离。零初始化 CAR 具有平稳极限，但起报时并不平稳。

## 源码入口

- 数据与时间：[proto_data2.py](../project/runs/alignment_error_diagnostic_20261120/code/proto_data2.py)、[roll_data.py](../project/runs/alignment_error_diagnostic_20261120/code/roll_data.py)、[data_quality2.py](../project/runs/alignment_error_diagnostic_20261120/code/data_quality2.py)。
- 主模型：[swode_joint.py](../project/runs/alignment_error_diagnostic_20261120/code/swode_joint.py)、[swode2.py](../project/runs/alignment_error_diagnostic_20261120/code/swode2.py)。
- 对照：[baselines_joint.py](../project/runs/alignment_error_diagnostic_20261120/code/baselines_joint.py)、[det_joint.py](../project/runs/alignment_error_diagnostic_20261120/code/det_joint.py)。
- 评价：[odd_eval.py](../project/runs/alignment_error_diagnostic_20261120/code/odd_eval.py)、[pool20.py](../project/runs/alignment_error_diagnostic_20261120/code/pool20.py)、[pool20c.py](../project/runs/alignment_error_diagnostic_20261120/code/pool20c.py)、[pool20nb.py](../project/runs/alignment_error_diagnostic_20261120/code/pool20nb.py)。

文件仍有研究服务器路径，仓库不是可直接执行训练的完整环境。原始天气/功率、缓存、权重和完整逐样本预测不在公开仓库。少量图表数据仅用于复核已发表在本快照中的示例图。

## 给 Gemini 的文件

- [00 修改任务书：方法、证据位置与 USTC 在线改稿流程](gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt)
- [01 论文与关键证据全文](gemini_20261201/01_paper_and_evidence.txt)
- [02 当前实验源码全文](gemini_20261201/02_source_code.txt)
- [03 汇总结果原文](gemini_20261201/03_aggregate_results.txt)
- [04 网页 Gemini 专用：润色任务、英文全文、文献和关键 JSON](gemini_20261201/04_WEB_ENGLISH_EDITING_PACKET.txt)
- [05 英文正文单文件：直接上传给网页 Gemini](gemini_20261201/05_ENGLISH_MAIN.txt)
- [文件清单及 SHA-256](gemini_20261201/manifest.json)

每段包含仓库路径与原文件哈希，正文保留原始字节对应的 UTF-8 文本。某些历史诊断 JSON 含非标准 `NaN`，保留原样并在清单中标记，不把它改成零。

历史证据完整分支：<https://github.com/LYingyx/wind-power-forecasting/tree/paper-evidence-20261119>。

当前 SDE 精简阅读分支：<https://github.com/LYingyx/wind-power-forecasting/tree/gemini-reading-20261201>。完整历史分支体积较大，优先使用精简分支或上述 TXT 附件；只粘贴链接不代表 Gemini 已读取内容。本次验证文件完整性及远端可访问性，不声称已在 Gemini 网页中完成导入。

## 可复制的提问

> 请按《Gemini SDE 论文修改任务书》直接执行改稿：先列出实际读取的文件，按“决策需求→轨迹不确定性→模型构造→可检验预测→实验结论”完善故事线，再连接 latex.ustc.edu.cn 拉取最新中英文稿，完成修改、回传和编译。保留开发/评价、种子数及不显著结果的区别，不混入旧 0–6 h 确定性研究。项目 ID、方法与结果位置、操作步骤均在任务书内。若当前环境没有在线编辑能力，交付修改后的源码并明确尚未同步。
