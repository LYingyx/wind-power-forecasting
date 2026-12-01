> 2026-12-01：英文主稿已修订，中文按英文逐段翻译，两版在线编译与回读核验通过（英文 8 页、中文 7 页）。[本轮修改与指标口径](english_first_20261201/README_CN.md) / [同步记录](ONLINE_SYNC_20261201.json)。

# 论文稿件

| 目录 | 内容 | 编译 |
|---|---|---|
| `wpf_powerspace_sde_en/` | 英文修订稿（IEEE 会议模板 IEEEtran），`main.tex` + `refs.bib` | pdflatex + bibtex（`latexmk -pdf main`）；`main.pdf` 为服务器上编译的版本 |
| `wpf_powerspace_sde_zh/` | 中文修订稿，内容与英文版对应，参考文献共用同一份 `refs.bib` | XeLaTeX + bibtex（`latexmk main`，见 `latexmkrc`；Overleaf 中把编译器设为 XeLaTeX） |

- 服务器副本：`/shared_data_ssd2/liying/wind_cluster_project_20261018/manuscripts/`（与本地同步）。
- 数字来源：`project/runs/alignment_error_diagnostic_20261120/RESULTS_joint_20261126_CN.md` 第 25–28 节。
- 主表为 2024 年奇数月指定评价、种子 0–4；合并种子的分析见第 28.4–28.6 节。
- 正文中红色 `[TODO]` / `[待补]` 需要补充。`refs.bib` 中标 `% VERIFY` 的条目信息不全，投稿前需核对。
- 两份 `refs.bib` 内容相同，修改时请同时改两份。

## 在线项目（latex.ustc.edu.cn）

| 版本 | 链接 | 编译器 |
|---|---|---|
| 英文 | https://latex.ustc.edu.cn/project/6b0d96edb9724a2088c89578 | pdfLaTeX |
| 中文 | https://latex.ustc.edu.cn/project/6b0d96efb9724a2088c8958f | XeLaTeX |

- 两个本地文件夹已和在线项目关联（`.olcli.json`），用 olcli 同步，olcli 安装在 `~/.local/olcli-ustc/bin/`。
  - 在文件夹内运行 `olcli pull` 拉取网页端的修改，`olcli push` 推送本地修改，`olcli pdf` 编译并下载 PDF。
  - `.olignore` 排除了 PDF、压缩包和编译中间文件。
- 修改前先 `olcli pull`，避免覆盖网页端的改动。
