# Gemini 阅读指南

**新增概率基线与采样核查已完成：** 所有主表模型统一为 200 条轨迹，MAE 取集合中位数、RMSE 取集合均值。50/100/200 敏感性检查及 Transformer/TiDE 的 MC dropout（两省 × 5 seeds，固定训练 dropout p=0.1）见[完整结果](../project/runs/probability_audit_20261201/RESULTS_CN.md)或[06 独立附件](gemini_20261201/06_PROBABILITY_BASELINE_AUDIT.txt)。Dropout 的 RMSE 可更低，但区间严重不足；不得写所有点指标全面最佳，也不得把这一负结果推广到所有 dropout 概率模型。

当前编辑规则：先完善英文主稿，再直接翻译中文版。网页 Gemini 优先接收[英文全文 TXT](gemini_20261201/05_ENGLISH_MAIN.txt)；[本轮修订说明](../manuscripts/english_first_20261201/README_CN.md)解释了主表的集合指标口径。

需要 Gemini **直接修改论文**时，先给它 [SDE 论文修改任务书](GEMINI_SDE_WRITING_BRIEF_20261201_CN.md)，或上传[同内容 TXT](gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt)。其中已经给出两份 USTC 在线稿、方法故事线、结果定位、证据边界和回传编译流程，末尾有可复制的启动指令。

最新内容以 [2026-12-01 SDE 阅读入口](GEMINI_READING_INDEX_20261201_CN.md) 为准，包括中英文论文的本地修订、数据协议核查、两省实验及完整阅读附件。

请优先导入 `gemini-reading-20261201` 精简分支，或将 `gemini_20261201/` 下三份 TXT 作为附件。需要追溯历史时，再查看 `paper-evidence-20261119` 的旧入口。两条研究路线的时效、场站集合和评价划分不同，不合并指标。

本次修订已依据重新下载的网页稿核对并回传，两份论文均通过在线编译。历史 v0 仍可从旧提交追溯。具体状态与修改理由见 [论文修订说明](../manuscripts/review_20261201/README_CN.md)。
