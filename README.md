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
