# 风电功率预测：当前 SDE 论文与历史实验

**交给 Gemini 改稿：[SDE 论文修改任务书](docs/GEMINI_SDE_WRITING_BRIEF_20261201_CN.md) / [可上传的 TXT](docs/gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt)。** 包含方法逻辑、关键设计与结果的精确位置，以及连接两个 USTC LaTeX 项目、基于现有初稿修改并编译的操作流程。

**网页 Gemini 没有终端时：** 上传[当前英文全文与关键证据单附件](docs/gemini_20261201/04_WEB_ENGLISH_EDITING_PACKET.txt)，按[分段润色任务](docs/GEMINI_WEB_REVISION_20261201_CN.md)先改摘要和引言，由 Codex 核查与回传。上一轮生成片段存在公式和协议错误，尚未应用到论文。

**2026-12-01 最新入口：[Gemini / 论文阅读目录](docs/GEMINI_READING_INDEX_20261201_CN.md)。** 当前工作为日前 24 h、15 min 分辨率的功率空间神经 SDE 概率轨迹预测，包含吉林和福建两省结果。

**当前采用英文主稿、中文翻译流程。** 请读[本轮修订与主表口径说明](manuscripts/english_first_20261201/README_CN.md)、[英文主稿](manuscripts/wpf_powerspace_sde_en/main.tex)、[英文 PDF](manuscripts/wpf_powerspace_sde_en/main.pdf)及[中文翻译 PDF](manuscripts/wpf_powerspace_sde_zh/main.pdf)。两份在线稿均已编译并回读核验，见[同步记录](manuscripts/ONLINE_SYNC_20261201.json)。主表现在统一使用最终预测集合的 CRPS、集合中位数 MAE 和集合均值 RMSE；原始点预测单列在审计记录中。`review_20261201/` 是上一轮快照。

网页 Gemini 优先直接上传[英文正文 TXT](docs/gemini_20261201/05_ENGLISH_MAIN.txt)，确保它读到实际论文；证据可另用 04 阅读包。

主要证据位于 [当前实验概览](project/runs/alignment_error_diagnostic_20261120/summary_overview_CN.md)、[完整结果记录第 25–29 节](project/runs/alignment_error_diagnostic_20261120/RESULTS_joint_20261126_CN.md)和[汇总结果](project/runs/alignment_error_diagnostic_20261120/output_summary/)。当前结论支持短时随机扩散；慢偏移主要补充时间相关与日均不确定性。与最强 Gaussian-copula 基线相比，福建奇数月的 CRPS 差距尚不明确。未齐全迁移结果不是完成的主贡献。

## Gemini 阅读

可直接使用 [01 论文与证据](docs/gemini_20261201/01_paper_and_evidence.txt)、[02 源码](docs/gemini_20261201/02_source_code.txt)、[03 汇总结果](docs/gemini_20261201/03_aggregate_results.txt)。文件正文与哈希一一对应，使用 `python3 project/scripts/export_gemini_review_20261201.py --check-only` 复核。

完整历史发布分支为 [`paper-evidence-20261119`](https://github.com/LYingyx/wind-power-forecasting/tree/paper-evidence-20261119)；当前 SDE 精简阅读分支为 [`gemini-reading-20261201`](https://github.com/LYingyx/wind-power-forecasting/tree/gemini-reading-20261201)。默认 `main` 并非本次更新目标。导入建议见[访问说明](docs/GITHUB_GEMINI_ACCESS_CN.md)。

## 代码与数据

[当前研究源码](project/runs/alignment_error_diagnostic_20261120/code/)包括数据构造、模型、基线、训练队列、复评及汇总脚本。原始气象与功率数据、缓存、模型权重和完整逐样本预测保留在研究服务器；代码含环境相关路径，克隆并不自动恢复训练环境。本次发布不重跑训练，不改变原始实验结果。

[源文件快照](docs/PUBLICATION_SOURCE_SNAPSHOT_20261201.json)记录发布时捕获的本地文件及 SHA-256。旧日期脚本与报告是历史记录，其“当前/运行中”措辞不表示今天的状态。早期 Gemini 导出器须在对应历史提交运行，不能用旧的固定文件数检查当前目录。

## 历史路线

旧的 55 场、0–6 h 确定性功率预测与当前日前 SDE 使用不同协议，不能混合成绩。请在完整历史分支阅读 [11 月 21 日入口](https://github.com/LYingyx/wind-power-forecasting/blob/paper-evidence-20261119/docs/GEMINI_READING_INDEX_20261121_CN.md)与 [11 月 19 日证据](https://github.com/LYingyx/wind-power-forecasting/blob/paper-evidence-20261119/docs/GEMINI_REVIEW_20261119_CN.md)。保留旧文件便于追溯，不代表旧结论适用于当前设置。
