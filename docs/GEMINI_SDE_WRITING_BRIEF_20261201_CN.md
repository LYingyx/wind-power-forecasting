# 给 Gemini 的 SDE 论文修改任务书

**新增概率基线与采样核查已完成：** 所有主表模型统一为 200 条轨迹，MAE 取集合中位数、RMSE 取集合均值。50/100/200 敏感性检查及 Transformer/TiDE 的 MC dropout（两省 × 5 seeds，固定训练 dropout p=0.1）见[完整结果](../project/runs/probability_audit_20261201/RESULTS_CN.md)或[06 独立附件](gemini_20261201/06_PROBABILITY_BASELINE_AUDIT.txt)。Dropout 的 RMSE 可更低，但区间严重不足；不得写所有点指标全面最佳，也不得把这一负结果推广到所有 dropout 概率模型。

日期：2026-12-01。请先阅读本文件和指定证据，再连接 **latex.ustc.edu.cn**，在现有中英文初稿上直接完成润色、结构调整和必要的事实更正，回传并编译。用户需要的是修改后的论文，不只是审稿意见。写作应围绕科学问题和方法逻辑展开，不必按代码模块的顺序介绍，但公式、实验设定和结论必须有依据。

**普通网页 Gemini 的替代流程：** 如果没有终端和在线编辑能力，使用 [网页润色任务](GEMINI_WEB_REVISION_20261201_CN.md)和[英文全文及证据单附件](gemini_20261201/04_WEB_ENGLISH_EDITING_PACKET.txt)。由 Gemini 返回可核对的段落修改，再由 Codex 核查、回传和编译。不需要反复尝试连接 USTC，也不要只根据本任务书摘要重写论文。

**后续统一按英文主稿→中文翻译执行。** 最新的[英文修订与主表口径说明](../manuscripts/english_first_20261201/README_CN.md)已加入。当前主表全部取最终集合指标，旧版中混入的原始点预测分开存档。网页 Gemini 可直接上传[英文正文单文件](gemini_20261201/05_ENGLISH_MAIN.txt)，避免仅取到旧摘要。

## 1. 从哪里开始

| 入口 | 用途 |
|---|---|
| [英文 USTC 项目](https://latex.ustc.edu.cn/project/6b0d96edb9724a2088c89578) | 论文主稿，直接修改此项目 |
| [中文 USTC 项目](https://latex.ustc.edu.cn/project/6b0d96efb9724a2088c8958f) | 与英文保持方法、数字和论断一致 |
| [当前 SDE 阅读仓库][repo] | 选分支 `gemini-reading-20261201`，不要读旧的默认 `main` |
| [英文源码][en] / [英文 PDF][enpdf] | 在线稿的 12 月 1 日快照；先通读 PDF，再改源码 |
| [中文源码][zh] / [中文 PDF][zhpdf] | 用于核对方法解释和中文术语 |
| [上一轮修订说明][review] | 已改过的逻辑链、容易误写的技术点 |
| [在线同步记录][sync] | 已拉取网页稿、回传、编译和回读核验的记录 |

截至本任务书生成，两份初稿已由 Codex 完成一轮证据审阅和改写，并已同步网页：英文 9 页、中文 8 页。**请以新拉取的网页版本为改稿起点**；如果作者又改过，合并这些改动，不用仓库快照覆盖它们。当前英文标题是 *Weather-Driven Neural SDEs for Wind Power Trajectories with Persistent Uncertainty*。标题可改善，但不要把尚未成立的机制写进标题。

快照基准提交：阅读分支 `32e21730f3ae2f631e62751562b84314fdef0239`；完整证据分支 `21671310797dde5913648bdc71d7cbdef1f7c1fd`。本任务书将在后续提交中加入；这些哈希标识它所依据的已修订初稿。原始 v0 可在完整分支的历史提交 `6d5eb36` 中追溯，**不应退回 v0 改稿**。

建议阅读顺序：本任务书 → 中英文初稿 → [实验概览][overview] → [完整结果记录][results]第 25–29 节，尤其第 28.6 节 → 下文列出的汇总 JSON → 仅针对不清楚的公式与协议查源码。结果记录按研究时间追加，前面较早的判断可能已被后面的扩种子结果修正。

## 2. 这篇论文真正要回答什么

核心问题是：**在天气预报和近期功率已知的条件下，怎样描述未来一天功率不确定性随时间持续、累积和变化，而不只给每个时刻一个区间？**

建议按以下逻辑写，而不是从“我们用了神经 SDE”开始：

1. 日前调度、储能和能量交付关心整条轨迹。两组预测可能具有相同的逐时边际区间，却分别对应短暂波动和连续数小时低出力；其决策含义不同。此处是应用动机，未做调度收益实验，不能声称已改善经济效益。
2. 小时级格点天气约束了大尺度变化，却不能确定每个 15 min 的功率。局地天气、机组响应、运行状态及模型误差都可能造成剩余不确定性。插值能对接时间分辨率，不能创造未观测到的气象信息。
3. 以观测功率为初值，在**功率空间**直接生成天气条件化的随机轨迹。新扰动通过动力学影响后续时刻，表示的是路径分布，而非只在确定性曲线上独立加噪声。
4. 在此基础上加入平滑、均值回复的功率水平偏移，容纳持续数小时的高估或低估情景。它是一个统计建模选择，不表示已经识别出某种唯一的天气或运行机制。
5. 用边际评分、区间校准、时间相关评分和日均功率评分分别验证。结果支持短时扩散的主要作用，并支持慢偏移较小、集中于时间依赖和日均不确定性的补充作用。

可以围绕这条线索压缩引言和方法。不要把天气插值、漂移拆分、CAR 形式分别包装成三个已被证明有效的机制。更稳妥的贡献结构是“条件轨迹建模框架—持续不确定性的显式补充—按尺度和种子区分证据的评价”。SDE、copula、均值回复过程本身已有文献；新意需要落在本研究的具体建模与验证上，避免未经检索的“首次”。

## 3. 方法逻辑与关键设计

### 3.1 信息怎样进入模型

输入为本站过去 24 h 功率、当时可用的未来小时级天气预报及场站身份等条件。天气编码形成连续路径 `H(t)`，功率历史形成上下文 `c`。未来天气节点是起报时已提供的**预报值**，不是未来实测，因此双向处理这些预报节点不等于使用未来观测。

主模型标识为 `J_SW_cdea_car`，部分结果键带 `_nt` 后缀。它按省共享训练，输出单场的时间轨迹分布；不是联合生成多个风场、带空间相关性的联合情景模型。

### 3.2 用三组关系解释模型

令 `w` 为内部功率状态，`u` 为输出功率状态，`τ` 为功率预测时效，`c` 为历史上下文。与当前稿一致的简写是：

```text
dw = [F(w,H,c) · dH/dt + a(w,H,c,τ,hour)] dt
     + b(w,H,c) sqrt(w(1-w)+δ) dW

dV = -lambda_V * V * dt + gamma_V * dB
dX = kappa * (V-X) * dt

u = clip(w + 2 sqrt(w(1-w)+δ) X, 0, 1)
```

其中 `δ=0.01`，`W` 和 `B` 为独立布朗运动，`w(0)` 等于归一化观测功率，`V(0)=X(0)=0`。请用规范 LaTeX 表达这些关系，并让每段解释紧随对应公式。

`lambda_V`、`gamma_V` 是参数名，LaTeX 写作 `\lambda_V`、`\gamma_V`。正确项为 `\gamma_V\,\mathrm{d}B`，**不是** `\gamma V\,\mathrm{d}B`：后者额外乘上状态 `V`，会改变随机过程；在本模型零初值下还会使慢过程始终为零。此前纯文本省略下标的写法易产生歧义，此处已改成明确的参数名。

| 设计 | 为什么这样做 | 解释边界 |
|---|---|---|
| 实测初值 | 轨迹从当前已知出力出发，再逐渐积累不确定性 | 不是所有对照都没有初值约束 |
| 连续天气路径 `H(t)` | 给随机积分提供连续条件，连接小时天气与 15 min 功率 | 不声称恢复真实的小时内天气 |
| `F · dH/dt` | 表达对天气表征变化的学习响应 | `F` 不是预先给定的物理功率曲线斜率 |
| 自主演化项 `a` | 天气表征水平给定时，仍允许功率随历史、状态和时效演化 | 未强制唯一平衡点或物理稳定性 |
| 短时扩散 `b dW` | 在每个积分步引入新随机创新，并让其影响向后传播 | 不仅作用于短时效，也影响全天能量分布 |
| 慢水平偏移 `X` | 为连续数小时的同向偏离提供额外自由度 | 加在功率水平上，不反馈到 `w` 的动力学中；不等同于已识别的物理误差源 |

连续天气路径的实现为双向循环编码、Hermite 样条与节点间门控残差；残差在节点处为零。正文交代其功能即可，网络层数等放实现细节。恒定的**编码路径**才保证 `dH=0`，恒定原始天气不一定经过循环编码后仍是常数。

慢过程是稳定 CAR(2) 形式，正参数下存在平稳极限，但因零初值而**不是从起报时就平稳**。若保留理论解释：

```text
Var_infinity(X) = gamma_V^2 * kappa / [2 * lambda_V * (lambda_V + kappa)]
```

`gamma_V/sqrt(2*lambda_V)` 是 `V` 的极限标准差，不是最终功率偏移的幅度。最终幅度还受 `κ`、功率相关乘子和截断影响。当前实现中 `δ>0`，平方根项在边界并不为零；有界数值输出由投影和截断保证。

### 3.3 为什么分两步训练

先用观测的 15 min 转移、高斯近似似然学习局部动力学，此时没有慢偏移；再模拟 24 h 轨迹，用 15 min/小时级 fair ensemble CRPS 加能量分数训练轨迹分布及慢过程。前一步帮助学习相邻时刻变化，后一步检验这些局部变化反复演化后产生的整体分布。使用 5 min 步长的投影 Euler–Maruyama，早停来自训练年份中的留出周；主模型不做事后区间膨胀。

### 3.4 必须准确交代的数据协议

| 项目 | 当前 SDE 研究的口径 |
|---|---|
| 场站 | 吉林 53 站共享训练、固定 18 站评价；福建 37 站训练与评价 |
| 年份 | 2022–2023 训练，福建从 2022 年 8 月开始；2024 偶数月开发、奇数月指定评价；月首/月末边界排除 |
| 功率起报 | 每日北京时间 23:00，即 UTC 15:00 |
| 气象初始化 | 同日 UTC 00:00，即北京时间 08:00；在功率起报时天气预报已老化 15 h |
| 天气节点 | 气象预报提前期 15–39 h，在站点由四个周边 0.25° 网格点双线性采样 |
| 预测目标 | 起报后 96 个 15 min 点，即北京时间 23:15 至次日 23:00；不是自然日 00:00–24:00 |
| 缩放 | 内部 `u=P/(1.05C)`；报告功率评分用 `P/C=1.05u` |
| ERA5 的角色 | Pangu 初值来自 ERA5；训练期 ERA5/功率还用于拟合轮毂高度风及功率曲线代理；推理代理由预报计算，不输入未来 ERA5 |
| 样本筛选 | 使用事后质量掩码，包括 ERA5 辅助停机/限电诊断；结果针对清洗样本，不代表全部业务工况 |

这是 ERA5 初值的后报研究，不是现场实时气象服务。旧研究已经查看过 2024，不能称整个 2024 是全局未见的盲测年。本轮也不是独立未来年份验证。不要把旧路线“56 站、0–6 h、三距离环、单站微调、旧的 11 月排除规则”直接移到本论文；协议以当前 `proto_data2.py`、`roll_data.py`、`data_quality2.py` 和评价代码为准。

## 4. 关键证据和结果在哪里

以下目录简称 `RUN`：

```text
project/runs/alignment_error_diagnostic_20261120/
```

目录名字较早，但这里包含当前 SDE 实验。所有下表路径均相对 `RUN`，可以在[实验目录][run]中找到。

| 想核查什么 | 首选文档/结果 | 对应源码 |
|---|---|---|
| 当前模型和全部研究脉络 | `summary_overview_CN.md`；`RESULTS_joint_20261126_CN.md` 第 25–29 节 | `code/swode_joint.py`、`code/swode2.py` |
| 输入、样本、UTC/北京时间、QC | 当前稿的数据协议及上述源码 | `code/proto_data2.py`、`code/roll_data.py`、`code/data_quality2.py` |
| 随机方程、CAR、模拟与两阶段训练 | 结果记录第 25 节 | `swode2.py` 的 `simulate`、`onestep_nll`、`ens_loss`；`swode_joint.py` 的 `make_abl_head`、`nll_phase`、`crps_phase` |
| 强基线是否同输入、是否有时间依赖 | 结果记录第 28.2、28.6 节 | `code/baselines_joint.py`、`code/det_joint.py`、`code/ts_baselines.py` |
| 主表，5 seeds、奇数月 | `output_summary/prov_summary_JL_main_ref_J_SW_cdea_car_nt_odd.json`；福建文件将 `JL` 换成 `FJ` | `code/odd_eval.py`、`code/prov_summary.py` |
| 强 copula、去短扩散、去慢偏移、OU 的 15/20 seeds 比较 | [pool20.json][pool20] | `code/pool20.py` |
| 慢偏移跨省/开发与评价期的合并分析 | [pool20c.json][pool20c]；分省分期更多指标在 `output_summary/pool20m.json` | `code/pool20c.py`、`code/pool20m.py` |
| 短扩散对各时间尺度的影响 | [pool20nb.json][pool20nb] | `code/pool20nb.py` |
| 校准、分时效、样例、图表数据 | `output_summary/cover_multi_JL_main_odd.json` 及 `FJ` 对应文件；[fig_data.json][figdata] | `code/cover_multi.py`、`code/fig_data.py`、`code/make_figs.py` |
| 当前图 | `manuscripts/wpf_powerspace_sde_en/figs/` 及中文对应目录（相对仓库根） | `fig_baselines`、`fig_seeds`、`fig_coverage`、`fig_leadtime`、`fig_examples`、`fig_ablation`、`fig_components` 的 PDF |

注意：`proto_data.py` 是旧协议，当前看 `proto_data2.py`。仓库不含原始天气/功率、权重和完整逐样本预测，不能声称下载仓库就能复现训练。源码用于理解和核查，不需要执行训练来润色。

### 4.1 已核对的关键结果

统一相对差定义为 `Δ = 100 × (对照评分 / CAR 评分 − 1)`，正值表示对照更差。不要把这个数原样改写为“相对对照降低百分之多少”，两者分母不同。区间为种子与风场重抽样的 95% bootstrap 区间，并非对未来年份不确定性的估计。

| 证据 | 数值与范围 | 可以写的结论 |
|---|---|---|
| 主模型，吉林，奇数月，seeds 0–4 | CRPS 0.0591，MAE 0.0829，RMSE 0.1224 | 当前主表的点估计 |
| 主模型，福建，同口径 | CRPS 0.0590，MAE 0.0831，RMSE 0.1204 | 不与 20 seeds 汇总值混为一表 |
| Gaussian + copula 对 CAR，吉林奇数月，20 seeds | ΔCRPS **+1.42% [0.72, 2.13]** | 该设定下有明确优势 |
| 同一比较，福建奇数月，20 seeds | **+0.36% [−0.58, 1.28]** | 差异未明确，不能写两省都显著超过最强基线 |
| 去掉短时扩散，15 seeds | 吉林偶/奇月 +1.55% / +1.10%；福建偶/奇月 +2.65% / +2.54%；四个区间均不含零 | 在已测两省两期，短时扩散有稳健增益；不推广为普适定律 |
| 去掉慢偏移，20 seeds，**两省×开发/评价合并** | VS **+0.41% [0.09, 0.75]**；日均 CRPS **+0.68% [0.07, 1.36]** | 小幅补充时间依赖和日均不确定性；必须注明合并口径 |
| 同一合并，15 min CRPS | **+0.17% [−0.10, 0.45]** | 未确立边际评分的稳定改善 |
| 去慢偏移，仅奇数月平均日均 CRPS | **+0.47% [−0.32, 1.35]** | 不能把上面的合并显著性说成纯评价期显著 |
| CAR 与 OU | 精度相近 | CAR 可按建模形式解释，不能声称显著更准 |
| 漂移拆分、复杂天气路径的独立消融 | 变化通常不足 1%，证据不稳健 | 作为组织模型的设计，不作为已验证的独立机制 |
| 相对强 copula 的时效分解，seeds 0–4 | 优势主要在 0–3 h；其后接近 | 不写成全天各时效都优越 |
| 点预测例外 | 吉林 Transformer + MC dropout 集合均值 RMSE 0.1217，CAR 0.1224；差异 −0.56%，95% CI [−1.51%,0.37%] | 不写“所有点指标全面最佳” |

JSON 快速定位：

```text
pool20.json["JL_odd"]["HET"]["all"]       # 强高斯 copula，20 seeds
pool20.json["FJ_odd"]["HET"]["all"]
pool20.json["JL_odd"]["nb"]["all"]        # 去短时扩散，15 seeds
pool20c.json["noU"]["avg4"]["VS"]         # 开发+评价合并
pool20c.json["noU"]["avg4"]["day_CRPS"]
pool20c.json["noU"]["avg_odd"]["day_CRPS"] # 仅奇数月
pool20nb.json["nb"]["avg4"]
prov_summary_JL_main_ref_J_SW_cdea_car_nt_odd.json["models"]["J_SW_cdea_car_nt"]
```

主表 5 seeds、部分图 5 或 10 seeds、关键比较 15 或 20 seeds，不能统一标成 20。当前稿已将主表统一为 `models` 节的最终集合指标；JSON 的 `deterministic` 节记录原始确定性点预测，另存对照 CSV，不再与集合 CRPS 混写。此前版本的主表混用问题已在本轮修订中纠正。

跨场迁移 `output_summary/cf_summary.json` 的快照只有 seeds `[0,1,2,4,7,8,9]`，即计划中的 7/10，不能写成已完成贡献。某些历史 JSON 含 `NaN`，不要当成零。源码注释、早期报告和新汇总冲突时，核对实际实现及最新对应数据，记录冲突，不挑更好的数字。

## 5. 希望你重点怎样改稿

| 部分 | 修改目标 |
|---|---|
| 标题与摘要 | 让读者先看懂“日前功率轨迹与持续不确定性”；摘要按问题、建模、关键结果、适用边界展开，减少模块缩写 |
| 引言 | 用相同边际、不同持续偏差的例子引出路径问题；再交代天气与功率分辨率不同；最后给出研究问题与贡献 |
| 相关工作 | 准确对比 SDE、边际分布+copula、序列生成三条路径；不要说 copula 没有时间相关性，也不要将 SDE 本身作为新发明 |
| 方法 | 按“已知信息→初始状态→天气响应→随机创新→持续偏移→如何学习”叙述；先解释变量含义，再给公式；把工程细节放实现段落 |
| 实验 | 先总模型与强对照，再校准与时效，最后回答短时扩散和慢偏移分别支持什么；将小消融移到附录亦可，但保留负结果 |
| 图表 | 检查种子数、数据划分、单位和相对差分母；时间图写预测时效或准确的北京时间，避免暗示自然日窗口；必要时补一个由真实方法导出的简洁结构图 |
| 讨论与结论 | 强调“模拟有记忆的条件不确定性”的实证价值，区分主效果与小补充；把协议限制集中讲清，不把全文写成风险审计清单 |
| 中英文一致性 | 使用统一术语和数学符号；中文帮助说明直觉，英文保持论文表达，避免逐句生硬翻译 |

几条容易重新写错的逻辑需要保留：短时扩散也改善日均不确定性，快慢作用不互斥；残差相关不等于识别了物理因果来源；单指数拟合不足不能证明所有单扩散 SDE 都不足；状态无关漂移对照还改变随机结构，不能纯归因于状态依赖；未被已有特征解释的残差不等于理论不可预测。

作者、单位、邮箱、基金仍待填写，勿猜补。`refs.bib` 中有 `% VERIFY` 等待核验记录；请核对正文使用的关键文献，不能仅凭题名补作者、卷页或 DOI。如确实无法验证，明确列入交付中的待办。需要新增实验才能支持的说法，改为讨论或后续方向，不写成已完成事实。

## 6. 连接 USTC 并实际完成修改

这部分面向有终端或等效文件编辑工具的 Gemini Agent。只在普通聊天窗口发一个链接并不会自动获得登录权限。若当前环境无法访问终端/网站，请如实说明能力限制，并交付修改后的 `.tex` 或补丁；不能声称已经回传网页。

### 6.1 使用现有登录，必要时重新认证

同一研究机器上已安装 USTC 版 `olcli`，可先执行：

```bash
export PATH="$HOME/.local/olcli-ustc/bin:$PATH"
olcli whoami
olcli list
```

本机技能说明位于 `/home/liying/.codex/skills/olcli-ustc/SKILL.md`。在另一台机器上，可从 <https://latex.ustc.edu.cn/agent/bundle.tar.gz> 获取官方工具包，阅读其中 `SKILL.md` 后安装。若没有有效登录，让用户从 <https://latex.ustc.edu.cn/agent/setup> 获取**新的**一次性 token，按官方流程认证。现有会话有效就直接继续，不重复索要。历史 token 已使用，不在本文提供；不要把 token、cookie、`.olcli.json` 或认证文件写入公开仓库。

### 6.2 拉取新副本并备份

以下命令在同一 shell 会话执行；`mktemp` 创建新的工作目录，不覆盖现有论文：

```bash
gemini_sde_work=$(mktemp -d /tmp/gemini-sde-edit-XXXXXX)
olcli pull 6b0d96edb9724a2088c89578 "$gemini_sde_work/en"
olcli pull 6b0d96efb9724a2088c8958f "$gemini_sde_work/zh"
cp -a "$gemini_sde_work/en" "$gemini_sde_work/en_before"
cp -a "$gemini_sde_work/zh" "$gemini_sde_work/zh_before"
```

先通读刚拉取的正文、文献和图，再与仓库修订稿比对。用户已经授权此项改稿，可在核对后直接修改并回传；不用停在“建议改为……”的意见清单。改正文可直接更新 `main.tex`，只有实际需要时才改文献或图。

### 6.3 检查变化、回传、编译

完成编辑后预览待上传文件，再推送。确保列表只含本次稿件修改，备份位于项目目录外：

```bash
olcli push --dry-run "$gemini_sde_work/en"
olcli push --dry-run "$gemini_sde_work/zh"
olcli push "$gemini_sde_work/en"
olcli push "$gemini_sde_work/zh"
olcli pdf 6b0d96edb9724a2088c89578 -o "$gemini_sde_work/sde_en_revised.pdf"
olcli pdf 6b0d96efb9724a2088c8958f -o "$gemini_sde_work/sde_zh_revised.pdf"
```

英文沿用 pdfLaTeX，中文沿用现有 XeLaTeX/`latexmkrc`。检查编译日志、引用与交叉引用、公式溢出、图表位置及字体。若网页在编辑期间有新修改，先合并，避免盲目覆盖。不能以本地编译成功代替线上回传成功。

最后回读正文核验实际同步内容：

```bash
olcli download main.tex 6b0d96edb9724a2088c89578 -o "$gemini_sde_work/en_remote.tex"
olcli download main.tex 6b0d96efb9724a2088c8958f -o "$gemini_sde_work/zh_remote.tex"
cmp "$gemini_sde_work/en/main.tex" "$gemini_sde_work/en_remote.tex"
cmp "$gemini_sde_work/zh/main.tex" "$gemini_sde_work/zh_remote.tex"
```

若修改了其他文件，也核对它们。保留修改前备份，输出简短修改记录和未解决事项。

## 7. 最终交付给用户什么

1. 已更新的两个 USTC 项目链接，以及编译后的中英文 PDF。
2. 简短说明现在的故事线、最关键的三至五处改动，以及主要结论是否改变。
3. 实际读取的证据文件清单；对关键数值保留来源定位，可写入单独的修改说明，不塞入论文正文。
4. 作者信息、未核验文献或必须由新实验回答的问题。如网站访问受限，交付可应用的源码/补丁并注明尚未同步。

任务完成标准是**可阅读、可编译、与证据一致的修改稿**，不是提出一套新的训练计划。

## 8. 可直接粘贴给 Gemini 的启动指令

> 请按照附件《给 Gemini 的 SDE 论文修改任务书》执行。先阅读当前中英文初稿和指定汇总证据，再连接 latex.ustc.edu.cn，拉取英文项目 6b0d96edb9724a2088c89578 和中文项目 6b0d96efb9724a2088c8958f 的最新版本，基于 Codex 已修订的初稿直接完善逻辑链、故事线和学术表达。论文围绕天气条件化的功率轨迹、随机创新及持续不确定性展开，不必逐模块照代码讲解，但不得改变已验证的公式、协议或虚构结果。完成后回传两个项目、编译并给出 PDF 和简短修改说明。关键设计及实验位置、证据强弱、CLI 操作都在任务书内。若当前环境没有网站编辑工具，请说明并交付修改后的源码，不要声称已在线更新。

如需附件而非浏览仓库，可下载[本任务书 TXT][briefraw]，再按需提供[论文与证据全文][bundle1]、[源码全文][bundle2]、[汇总结果全文][bundle3]。这些文件带原始路径及哈希；实际模型能否接收其大小取决于所用 Gemini 界面。

[repo]: https://github.com/LYingyx/wind-power-forecasting/tree/gemini-reading-20261201
[run]: https://github.com/LYingyx/wind-power-forecasting/tree/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120
[en]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/wpf_powerspace_sde_en/main.tex
[zh]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/wpf_powerspace_sde_zh/main.tex
[enpdf]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/wpf_powerspace_sde_en/main.pdf
[zhpdf]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/wpf_powerspace_sde_zh/main.pdf
[review]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/review_20261201/README_CN.md
[sync]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/manuscripts/ONLINE_SYNC_20261201.json
[overview]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/summary_overview_CN.md
[results]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/RESULTS_joint_20261126_CN.md
[pool20]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/output_summary/pool20.json
[pool20c]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/output_summary/pool20c.json
[pool20nb]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/output_summary/pool20nb.json
[figdata]: https://github.com/LYingyx/wind-power-forecasting/blob/gemini-reading-20261201/project/runs/alignment_error_diagnostic_20261120/output_summary/fig_data.json
[briefraw]: https://raw.githubusercontent.com/LYingyx/wind-power-forecasting/gemini-reading-20261201/docs/gemini_20261201/00_GEMINI_SDE_WRITING_BRIEF_CN.txt
[bundle1]: https://raw.githubusercontent.com/LYingyx/wind-power-forecasting/gemini-reading-20261201/docs/gemini_20261201/01_paper_and_evidence.txt
[bundle2]: https://raw.githubusercontent.com/LYingyx/wind-power-forecasting/gemini-reading-20261201/docs/gemini_20261201/02_source_code.txt
[bundle3]: https://raw.githubusercontent.com/LYingyx/wind-power-forecasting/gemini-reading-20261201/docs/gemini_20261201/03_aggregate_results.txt
