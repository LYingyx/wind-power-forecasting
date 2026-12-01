# GitHub 与 Gemini 访问（2026-12-01）

请首先提供 [SDE 论文修改任务书](GEMINI_SDE_WRITING_BRIEF_20261201_CN.md)，或直接上传 [00 独立任务书 TXT](gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt)。任务书要求有工具能力的 Gemini 连接 USTC LaTeX，基于当前初稿改稿、回传并编译；普通聊天界面如果没有编辑工具，应返回源码或补丁，不应声称在线更新。

当前代码与证据更新到 `paper-evidence-20261119`，不是默认 `main`。完整历史分支超过 100 MB，不再沿用旧说明中的“整个仓库可直接小体积导入”的承诺。

推荐入口：<https://github.com/LYingyx/wind-power-forecasting/tree/gemini-reading-20261201>。这是单独的精简分支，仅放当前 SDE 源码、论文、汇总证据及阅读附件。若 Gemini 的导入界面支持指定分支，选择这个分支；若只接受默认分支，可下载精简分支 ZIP、解压后导入文件夹，或上传下面三份 TXT。具体支持的格式与大小以你当前的 Gemini 界面为准，本次没有实际操作 Gemini 网页。

精简 ZIP：<https://github.com/LYingyx/wind-power-forecasting/archive/refs/heads/gemini-reading-20261201.zip>

- [01 论文与证据](gemini_20261201/01_paper_and_evidence.txt)
- [02 实验源码](gemini_20261201/02_source_code.txt)
- [03 汇总结果](gemini_20261201/03_aggregate_results.txt)

只发送 GitHub 链接不能证明 Gemini 已读取仓库，建议让它先列出实际读取的文件和实验协议。完整提问模板在 [阅读入口](GEMINI_READING_INDEX_20261201_CN.md)。

旧日期导出器记录的是对应日期的冻结内容；需要复核旧导出时使用其历史提交（11-21 为 `b8fdde9`），不要把旧的文件数或哈希预期应用到本次更新。新快照用 `project/scripts/export_gemini_review_20261201.py --check-only` 验证。
