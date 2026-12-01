# 论文初稿 v1：动机、引言与贡献

2026-11-25。本稿基于目前已有的实验结果。标【待确认】的内容依赖正在运行的 53 风场联合训练实验（只用训练集的协议），预计 11/26 出结果。

## 0. 题目候选

1. 双时间尺度神经随机微分方程：基于连续天气路径的日前风电功率轨迹概率预测
2. Observation-anchored neural CDE-SDE with two-time-scale uncertainty for day-ahead probabilistic wind power trajectories
3. From transient fluctuations to persistent deviations: a weather-driven neural SDE for calibrated day-ahead wind power scenarios

## 1. 摘要（草稿）

日前风电调度与交易需要轨迹级的概率预报，即未来 96 个 15 分钟功率点的联合分布。现有方法存在三方面的不足：
- 参数化随机微分方程结构可解释，但参数固定、只以 NWP 点预报作为输入；
- 深度生成模型能生成场景，但不保证与最新实测功率一致，校准往往依赖后处理；
- 潜在空间神经 SDE 表达能力强，但起点与实测不一致，短时效明显退化。

我们分析了吉林 53 个风电场的日前预报误差，发现误差由两种时间尺度组成：几小时内消失的快速偏离，以及可持续到一天的持续偏差。后者主要来自格点以下的局地天气和功率映射，而不是 NWP 格点误差。单一时间尺度的随机模型在训练集上就无法表达后者，导致长时效离散度不足。

据此，我们提出一种观测功率空间中的神经 CDE-SDE：
- 小时级 Pangu 预报被连续化为潜在天气路径，驱动功率的漂移；
- 功率从实测值出发，漂移由天气强迫和状态持续两部分组成；
- 随机部分分为快速扰动和慢变偏差两个时间尺度；
- 模型用一步似然和多步正当评分规则训练，校准完全在训练中完成，不需要任何后处理；
- 53 个风场联合训练。

与分位数回归加 copula、参数分布加 copula、DeepAR 和残差扩散模型相比，本方法……【待确认：CRPS、能量得分和分时效校准的结果】。

## 2. 引言（分段草稿）

**第 1 段，背景与需求。**
- 风电渗透率提高后，日前调度、备用安排和市场报价都需要量化未来一天出力的不确定性。
- 这些决策跨越多个时段：储能充放、机组组合、分时段报价。它们需要的是功率轨迹的联合分布，即误差在不同时刻之间如何相关，而不仅是每个时刻的边际分布（Iversen et al. 2017；Møller et al. 2016）。
- 日前预报的信息来源有两个：起报时刻的实测功率，以及 NWP 对未来天气的预报。前者在前几小时最有用，后者主导之后的时段。

**第 2 段，现有方法。**
- **参数化 SDE**：
  - Møller et al. 2016 用 logistic 型 SDE 描述风电预报误差，使功率有界、误差相关；
  - Iversen et al. 2016/2017 指出只输入 NWP 会使模拟过程滞后，需要加入 NWP 的导数，并用慢变的 OU 状态描述 NWP 偏差和动态功率曲线；
  - Caballero et al. 2021 给出导数跟踪、时变回复的 SDE 及其有界性条件。
  - 这类模型可解释，但参数是常数或简单的时间函数，NWP 只以点预报的形式进入；分层的随机结构需要实测风速才能识别。
- **深度生成模型**：条件扩散模型、条件潜在扩散（Dong et al. 2024）、确定性预报加残差扩散（Chen & Gao 2025）等能生成场景，但轨迹不保证从实测功率出发，时间结构是隐式的，校准常需后处理。
- **潜在空间神经 SDE**（Li et al. 2020；Kidger et al. 2021）：用神经网络参数化漂移和扩散，表达能力强。但状态在潜在空间，起点与实测功率不一致。我们发现这会使 0–3 h 误差增加约 30%（第 3.4 节）。

**第 3 段，我们的观察。**
- 我们分析了 53 个风电场的日前预报误差，发现它包含两种时间尺度：几小时内衰减的快速偏离，以及能持续到一天的持续偏差。
- 以 ERA5 为参照的分解表明，NWP 格点天气误差的相关时间只有 2–3 小时，持续偏差主要来自格点以下的局地天气和功率映射。
- 单一扩散项的随机模型在训练集上就无法表达持续偏差，模拟轨迹的误差相关衰减过快，长时效覆盖率只有 0.67–0.70。

**第 4 段，我们的方法。**
- 把日前功率轨迹建模为"给定 NWP 连续天气路径时功率的条件随机动力学"：
  - 用 Neural CDE 的思路把小时级 Pangu 预报连续化为天气路径；
  - 功率状态从实测值出发；
  - 漂移由天气强迫项（天气变化乘以依赖当前功率的响应）和状态持续项（天气不变时功率如何演化）组成；
  - 随机部分由快速的有界扩散和慢变的 OU 偏差两部分组成。
- 训练只用训练期数据：先用一步转移似然，再用多步 CRPS 和能量得分。不做任何后处理校准。
- 53 个风场联合训练，以风场编码区分。

**第 5 段，贡献**：见第 4 节。

## 3. 支撑动机的数据现象（论文第 3 节或预备分析）

数据：吉林风电场，15 分钟功率，Pangu 业务预报（D−1 23:00 起报，提前期 1–24 h，即自 Pangu 发布起 15–38 h）。2022–2023 年为训练期，2024 年为测试期。

### 3.1 预报误差的两种时间尺度（不依赖功率曲线）

单风场 S-WODE 的预报误差（实测减集合均值，测试集，18 个风场）：

| 指标 | 1 h | 3 h | 6 h | 12 h | 18 h |
| --- | --- | --- | --- | --- | --- |
| 实际误差自相关 | 0.73 | 0.38 | 0.17 | 0.09 | 0.08 |
| 模拟成员偏离的自相关（单一扩散） | 0.63 | 0.25 | 0.06 | 0.07 | 0.02 |

- 日均误差解释了实际误差方差的约 26%，而模拟成员只有 18%。
- 解读：误差由快速成分和持续成分组成；单一扩散项的模型低估了持续成分。

### 3.2 功率相对功率曲线偏差的记忆性（对照 Iversen et al. 2017 Fig. 1）

功率相对于 ERA5 100 m 风速功率曲线的偏差，56 个场站，2022–2023 年，24 h 窗口：

| 指标 | 实测 | 若偏差逐时独立 |
| --- | --- | --- |
| 窗口内 ≥90% 的点在曲线同一侧 | 14–15% | 0% |
| 窗口均值占偏差方差的比例 | 28–32% | 4% |
| 偏差同号的平均持续时间 | 5.4 h | 2.1 h |
| 自相关 1 / 6 / 12 / 24 h | 0.79 / 0.24 / 0.16 / 0.15 | 0 |

- 整个窗口完全在曲线一侧的只占约 6%（下方约 5%，上方约 1%）。
- 另有 262 个风场（江西、福建、吉林，CLDAS 10 m 风速）的独立统计结论一致：吉林 24 h 窗口全在下方的占 9.5%，全在上方的占 1.9%。

### 3.3 误差来源：格点天气误差与格点以下误差

以 ERA5 为格点尺度的"真实"天气，2022 年拟合、2023 年评估，56 个场站：

| | 格点天气误差（Pangu 与 ERA5 之差） | 格点以下误差（局地天气 + 功率映射） |
| --- | --- | --- |
| 占功率误差方差 | 0.30 | 0.85（两者相关系数 −0.13） |
| 自相关 1 / 3 / 6 / 12 / 24 h | 0.77 / 0.33 / 0.08 / 0.01 / 0.04 | 0.77 / 0.39 / 0.20 / 0.11 / 0.11 |

Pangu 相对 ERA5 的 100 m 风速误差：
- 标准差 1.21 m/s，均值部分已不可预测（R² = −0.09）；
- 误差幅度只能弱预测（相关系数 0.18）；
- 几乎不随风速变化，季节差异约 ±15%；
- 相关时间 2–3 h。

结论：NWP 格点误差是近似同方差、数小时尺度的噪声；持续到一天尺度的偏差主要来自格点以下。所以随机结构应直接建在功率空间，并包含慢变成分。由于只观测功率时两种来源不可识别（Iversen et al. 2017），模型按时间尺度分解，而不按物理来源分解。

### 3.4 起点一致性

在潜在空间加噪声的统一 SDE 中，解码出的初始功率与实测平均差 0.081–0.087，而实测 15 分钟内平均只变化 0.027，导致 0–3 h CRPS 差 25–30%。
- 起点对齐但偏差永久保留：长时效差 4–5%；
- 起点对齐且偏差随时间衰减：与功率空间模型持平。
- 说明从实测出发、偏差随时间衰减这两点缺一不可。

### 3.5 单一扩散项无法在训练中校准

单风场 SW_e2e 不放大时的 80% 区间覆盖率：

| | 0–3 h | 3–12 h | 12–24 h |
| --- | --- | --- | --- |
| 训练集 | 0.77 | 0.70 | 0.69 |
| 测试集 | 0.79 | 0.70 | 0.67 |

训练集和测试集的 RMSE 几乎相同，说明离散度不足不是泛化问题，而是结构问题。

## 4. 建模对象、方法与贡献

### 4.1 建模对象

给定 NWP 连续天气路径时，风电场归一化功率的条件随机动力学。天气路径是确定性的驱动信号；随机部分是 NWP 信息无法解释的全部变化，按时间尺度分为快速扰动和慢变偏差，不按物理来源细分。

### 4.2 模型

```
天气路径：小时级 Pangu（+ 时效、时刻、季节、风场编码）→ 双向 LSTM 隐节点 → Hermite 样条 + 小时内残差 ODE → H(t)
历史功率：过去 24 h → LSTM → c_y

du = [ F(u, H, c_y)·dH/dt  +  a(u, H, c_y, τ) ] dt        天气强迫 + 状态持续
     + b(u, H, c_y)·√(u(1−u)+δ)·dW                       快速扰动（有界）
     + U dt,      dU = −λU dt + γ dB,   U(0) = w·c_y      慢变偏差
u(0) = 实测功率
```

- 数值求解：Euler–Maruyama，步长 5 分钟，每天 50 条轨迹。
- 训练：
  - 一步转移似然，编码器与 SDE 联合训练；
  - 多步 fair CRPS（15 分钟 + 小时）加能量得分。
  - 早停只用训练期内每 6 周留出 1 周的数据；不做离散度放大。
- 53 个风场联合训练：Pangu 特征按风场标准化，加风场 one-hot 编码。

可选的显式化（候选增强，尚未实验）：把 a(·) 写成 −κ(·)(u − u*(H, c_y))，从中读出"功率状态的记忆时间"1/κ，并与数据中误差的相关时间对照。

### 4.3 贡献（初版）

1. **现象与机理**：量化日前风电预报误差的双时间尺度结构，表明持续偏差主要来自格点以下的局地天气和功率映射，而非 NWP 格点误差，为随机结构设计提供依据（第 3 节）。
2. **方法**：提出观测功率空间中、从实测出发、由连续天气路径驱动的神经 CDE-SDE，随机项分为快速扰动与慢变偏差，无需后处理即可在各时效校准。【待确认：J_SW_cdeaU 相对 J_SW_cdea 的结果】
3. **结构分析**：
   - 潜在空间模型失败的原因是起点不一致，对齐后偏差必须衰减；
   - 显式自主项在高维潜在状态中冗余，在一维功率状态中必需（去掉后差 2.2–3.0%）；
   - 自由漂移与结构化漂移精度相当；
   - 在功率空间加噪声比在潜在空间更稳，长时效校准更好。
4. **实验**：53 风场联合训练、逐风场评估，与分位数回归加 copula、高斯分布加 copula、DeepAR、残差扩散对比，报告 CRPS、能量得分、变差得分和分时效校准。【待确认】

## 5. 当前已有结果（截至 2026-11-25）

### 5.1 53 风场联合训练，旧协议（2024 年验证集早停）

18 个评估风场，3 个种子平均：

| 联合模型 | 相对同结构单风场模型 | CRPS | 不放大时覆盖率 0–3 / 3–12 / 12–24 h |
| --- | --- | --- | --- |
| **J_SW_cdea（直接式 CDE-SDE）** | −2.64%（不放大）[−3.78, −1.46] | 0.0563 | 0.78 / 0.75 / 0.75 |
| J_SW_free | −1.81% | 0.0569 | 0.79 / 0.76 / 0.78 |
| J_U_scr_ancd（潜在空间加噪声） | −2.03% | 0.0569 | 0.81 / 0.74 / 0.66 |
| J_SW_e2e（跟踪式） | −1.43% | 0.0571 | 0.81 / 0.75 / 0.73 |

另外两组相关对比：
- J_SW_cdea 相对单风场 SW_e2e：−2.78%（不放大），14/18。
- 潜在空间与功率空间加噪声：J_U_scr_ancd 相对 J_SW_cdea 为 +0.96% [+0.07, +1.79]（不放大），长时效覆盖率 0.66 对 0.75。

### 5.2 双时间尺度（慢变 OU）在单风场跟踪式框架下

只用训练集的协议下，覆盖率提高到 0.77–0.79，但 CRPS 与 SW_e2e 持平（+0.15%，不显著）。

### 5.3 正在运行（只用训练集的协议，不放大）

- 我们的模型：J_SW_cdea、J_SW_cdeaU、J_SW_free、J_SW_e2e（种子 0–2）；J_SW_cdea、J_SW_cdeaU、J_SW_e2e 的种子 3、4。
- 基线：J_WODE_cop、J_HET、J_QR、J_DAR、J_CDIF（种子 0–2）。

## 6. 风险与备选写法

| 情况 | 写法调整 |
| --- | --- |
| J_SW_cdeaU 的 CRPS 和校准都优于 J_SW_cdea | 按第 4.3 节写，双时间尺度是核心贡献 |
| CRPS 持平，校准更好 | 贡献 2 改为"在精度不变的前提下，不需要后处理即可校准"；强调分时效覆盖率和模拟误差的相关结构更接近实测 |
| CRPS 和校准都没有改善 | 检查学到的 λ：若衰减太快，加入一天尺度的第二个慢变成分后重跑；否则把双时间尺度降为分析结论，主贡献改为观测功率空间的神经 CDE-SDE 与联合训练 |
| 残差扩散基线（J_CDIF）优于本方法 | 突出轨迹从实测出发、时间结构和可解释性；补充变差得分和误差相关结构的对比 |

另需在论文中说明的两点：
1. 只用训练集的协议比用 2024 年验证集早停的协议差 2–2.5%，后者在早停时用到了与测试集同一年的数据。论文采用只用训练集的协议。
2. 一步似然阶段用 15 分钟一个 Euler 步近似，模拟和多步训练用 5 分钟小步。

## 参考文献（初版）

- Iversen, E. B., Morales, J. M., Møller, J. K., Madsen, H. (2016). Short-term probabilistic forecasting of wind speed using stochastic differential equations. *IJF* 32(3), 981–990.
- Iversen, E. B., Morales, J. M., Møller, J. K., Trombe, P.-J., Madsen, H. (2017). Leveraging stochastic differential equations for probabilistic forecasting of wind power using a dynamic power curve. *Wind Energy* 20(1), 33–44.
- Møller, J. K., Zugno, M., Madsen, H. (2016). Probabilistic forecasts of wind power generation by stochastic differential equation models. *J. Forecasting* 35(3), 189–205.
- Caballero, R., Kebaier, A., Scavino, M., Tempone, R. (2021). Quantifying uncertainty with a derivative tracking SDE model and application to wind power forecast data. *Statistics and Computing* 31, 64.
- Xu et al. (2025). Nonparametric stochastic differential equations for ultra-short-term probabilistic forecasting of wind power generation. *IEEE TPWRS* 40(3).
- Kidger, P., Morrill, J., Foster, J., Lyons, T. (2020). Neural controlled differential equations for irregular time series. *NeurIPS*.
- Li, X., Wong, T.-K. L., Chen, R. T. Q., Duvenaud, D. (2020). Scalable gradients for stochastic differential equations. *AISTATS*.
- Kidger, P., Foster, J., Li, X., Lyons, T. (2021). Neural SDEs as infinite-dimensional GANs. *ICML*.
- Dong et al. (2024). Short-term wind power scenario generation based on conditional latent diffusion models. *IEEE TSTE* 15(2).
- Chen & Gao (2025). Learning residual distributions with diffusion models for probabilistic wind power forecasting. *Energies* 18(16), 4226.
- Salinas, D., Flunkert, V., Gasthaus, J., Januschowski, T. (2020). DeepAR: probabilistic forecasting with autoregressive recurrent networks. *IJF* 36(3).
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477).
- Marchenko et al. (2026). SDECast: probabilistic weather forecasting in continuous time with neural SDEs. arXiv:2610.03313.

参考文献中 Dong et al. 和 Chen & Gao 的作者信息根据文件和检索结果整理，Li 2020、Kidger 2021、Salinas 2020、Gneiting 2007 凭记忆列出，投稿前需逐条核对。
