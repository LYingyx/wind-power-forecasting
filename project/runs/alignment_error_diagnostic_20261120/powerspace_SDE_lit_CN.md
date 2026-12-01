# 功率空间 CDE-SDE 实验与相关文献调研

2026-11-24

## 1. 方案大意

方案要点：天气仍在潜在空间，用 WODE 的连续潜在天气路径 H(t)。确定性动力学和随机扰动都直接放在真实（归一化）功率 u 上，不再要隐功率状态 z、参考轨迹 m 和功率解码器。

```latex
du_t = F_\theta(u_t, H_t, c_y)\,\dot H_t\,dt + b_\phi(u_t, H_t, c_y)\sqrt{u_t(1-u_t)+\delta}\,dB_t, \qquad u(0) = u_{\mathrm{obs}}
```

- F 输出 1×32 的天气响应向量，随当前随机功率 u 变化。
- 方案原本不加自主项，理由是 H 已含时间信息；同时建议做一组有无自主项的对照。

对应实验（11/24 下午已排队，与 S-WODE 使用同一套训练、放大和评估流程）：

| 代号 | 变体 | 形式 |
| --- | --- | --- |
| Direct CDE-SDE（方案原式） | SW_cde | 上式；先一步 NLL，再多步 CRPS + ES，从零训练 |
| + 自主项 | SW_cdea | 漂移再加 a(u, H, c_y, τ, 小时)，初始输出为 0 |
| + 自主项，只用 CRPS | SW_cdea_c | 同 SW_cdea，不做 NLL 阶段 |
| 自由漂移对照 | SW_free | 漂移 = 2·tanh(MLP(u, H, ΔH, 时间特征)) |
| 起点对齐潜在 SDE | U_anc / U_scr_anc | x(t) = x_obs(0) + D(z_t) − D(z₀) |
| 起点对齐、偏差衰减 | U_ancd / U_scr_ancd | x(t) = D(z_t) + (x_obs(0) − D(z₀))·e^{−λt}，λ 可学 |

## 2. 种子 0 结果（18 个风场；相对 SW_roll_infl，95% CI 为按天 bootstrap）

| 模型 | 相对 CRPS | 胜/18 | 0–3h | 3–12h | 12–24h |
| --- | --- | --- | --- | --- | --- |
| SW_cde（方案原式，无自主项） | **+2.98% [+1.56, +4.40]** | 2 | +2.9% | +2.6% | +3.3% |
| SW_cdea（加自主项） | +0.17% [−0.93, +1.38] | 7 | +0.1% | −0.9% | +1.0% |
| SW_cdea_c（加自主项，只用 CRPS） | +1.11% [−0.05, +2.28] | 6/17 | +0.7% | +1.9% | +0.6% |
| SW_cdea 相对 SW_e2e | +0.34% [−0.74, +1.51] | 7 | – | – | – |
| SW_cdea 相对 SW_free | +0.18% [−0.61, +1.00] | 10 | – | – | – |
| SW_cde 相对 SW_cdea | +2.81% [+1.56, +3.96] | 3 | – | – | – |
| U_anc 相对 U_ref | +1.39% [−0.31, +3.00] | 7/17 | **−19.3%** | +4.3% | +4.8% |

起点诊断（18 个风场）：潜在 SDE 解码出的起点与实测功率平均差 0.081–0.087，实测 15 分钟内平均变化只有 0.027。

结论（种子 1、2 还在跑）：

1. **方案原式不可取。** 不加自主项的功率空间 CDE 比 S-WODE 差约 3%，而且所有时效都差。原因：天气不变时 Ḣ ≈ 0，u 不会移动，起报时刻的 NWP 误差（u₀ 与天气对应功率之差）会一直保留。
2. **自主项在标量功率 CDE 中是必需的**，带来 −2.8%。这与潜在 WODE 中的结论相反：16 维 WODE 有时间通道、BiLSTM 和残差 ODE 等隐式路径，标量 u 没有。它其实就是 S-WODE 中 κ(m−u) 的隐式版本。
3. **加了自主项后，与 S-WODE 和 SW_free 打平**（+0.2%，不显著），没有超过 SW_e2e。结构化的 F·Ḣ 与自由 MLP 漂移在 CRPS 上没有区别。
4. **潜在 SDE 的短时效问题确实来自起点不对齐。** 起点对齐后 0–3h 好 19%；但偏差被永久保留，3–24h 差 4–5%。衰减版（U_ancd）已排队，用来检验"起点对齐 + 偏差随时间消失"能否兼顾两端。

## 3. 文献调研

### 已读原文（arXiv 全文或 HTML）

| 文献 | 做了什么 | 对我们的启示 |
| --- | --- | --- |
| Caballero, Kebaier, Scavino & Tempone, *Quantifying uncertainty with a derivative tracking SDE model and application to wind power forecast data*, Stat. Comput. 2021（[arXiv 2006.15907](https://arxiv.org/abs/2006.15907)） | dX = [ṗ − θ_t(X − p)]dt + √(2αθ₀X(1−X)) dW，乌拉圭风电，日前；比较有无导数跟踪项（AIC −73700 对 −58286）；给出解有界的条件 θ_t ≥ max((αθ₀+ṗ)/(1−p), (αθ₀−ṗ)/p)；用 Lamperti 变换把扩散变成常数，再用矩匹配做近似似然 | ① S-WODE 结构的直接来源，可作为论文的主要依据；② 起点偏差按 exp(−∫κ) 衰减，可作为解释 κ 的"遗忘时间"的诊断量；③ 对我们的 √(u(1−u)+δ)，Lamperti 变换是 h(u) = arcsin((2u−1)/√(1+4δ))，可让一步 NLL 阶段更稳；④ 他们观察到 θ₀ 与 α 只能识别乘积，我们的 κ 和 b 也可能存在类似的不可识别性 |
| Dantas & Browell, *Seamless short- to mid-term probabilistic wind power forecasting*（[arXiv 2502.11960](https://arxiv.org/abs/2502.11960)） | 天气到功率的分位数 GBT 只用 NWP 分析场训练；用集合预报成员核加 beta 变换做组合；按提前期设离散参数；功率转换误差在约 48 h 内占主导 | ① 均值路径 m 可以尝试用 ERA5 / 分析场训练，让 SDE 只承担预报误差；② 扩散振幅可以随提前期变化，并加入 NWP 不确定性特征 |
| Li et al., *ExARNN*（[arXiv 2505.17488](https://arxiv.org/abs/2505.17488)） | 天气（小时）经三次样条加时间通道后作为 Neural CDE 的控制路径；NCDE 作为超网络，生成 RNN 的循环权重；解决 15 分钟功率与小时天气的分辨率不匹配 | 和 WODE 的思路相近，可作为相关工作。"NCDE 生成漂移网络参数"可作为备选结构；但论文是单次运行、没有消融，证据弱 |
| Shahid et al., *Neural CDEs as correctors for learned time series models*（[arXiv 2512.12116](https://arxiv.org/abs/2512.12116)） | 用 NCDE 学习基础预测器的残差；稳定性定理需要单边收缩条件，误差界依赖控制路径的全变差 | ① 理论上支持"必须有回复 / 收缩项"，正好解释 SW_cde 的失败；② 可用天气路径的全变差做诊断，看哪些天的预报更难 |
| Marchenko et al., *SDECast*（[arXiv 2610.03313](https://arxiv.org/abs/2610.03313)） | 在物理空间（而不是潜在空间）建神经 SDE 做天气预报；用 SDE Matching 训练；去掉扩散后性能明显变差；按提前期报告离散度-误差比（SSR） | ① 支持"在观测空间建模"的选择；② 应补充按提前期的 SSR 诊断和"推断时去掉噪声"的消融 |
| Molavipour et al., *Conditional neural SDEs for financial time-series generation*（[arXiv 2610.41405](https://arxiv.org/abs/2610.41405)） | 锚点 A_t（MLP 一步预测）加残差 SDE；损失 = 一步 NLL + λ·锚点 MSE；扩散 = σ_min + softplus(MLP)；用标准化残差做 Anderson–Darling 和 Ljung–Box 检验 | ① 和 S-WODE 的"m + 残差 SDE"同构；② SW_e2e 联合微调时可以给 m 加辅助 MSE，防止 m 去承担残差的工作（可做一个小实验）；③ 一步 NLL 阶段后可以做标准化残差检验 |
| Ansari et al., *Neural continuous-discrete state space models*（[arXiv 2301.11308](https://arxiv.org/abs/2301.11308)） | 潜在 SDE 加线性高斯辅助观测 a = Hz，在观测时刻做 Kalman 更新；固定 H 为单位选择矩阵有助于学习 | 修复潜在 SDE 起点的另一种做法：让一个潜在坐标线性对应功率，在 t=0 用实测值做 Kalman 更新，而不是像 U_anc 那样平移 |

### 无法获取原文，请帮忙下载

1. Iversen, Morales, Møller, Trombe & Madsen, *Leveraging stochastic differential equations for probabilistic forecasting of wind power using a dynamic power curve*, Wind Energy 20(1), 2017（[Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1002/we.1988)）。用风速 SDE 加动态功率曲线，提前期 1–24 h。和"天气潜在路径 + 功率空间 SDE"最接近，是最需要的一篇。
2. *Nonparametric Stochastic Differential Equations for Ultra-Short-Term Probabilistic Forecasting of Wind Power Generation*, IEEE（[IEEE Xplore 10753056](https://ieeexplore.ieee.org/document/10753056/)）。深度网络学习非参数 SDE 的漂移和扩散，用两阶段训练，与我们的 NLL + CRPS 两阶段做法相近。
3. Iversen, Morales, Møller & Madsen, *Short-term probabilistic forecasting of wind speed using stochastic differential equations*, IJF 32(3), 2016（[ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169207015000096)）。最早指出"直接输入 NWP 会滞后，需要输入 NWP 的导数"。
4. Møller, Zugno & Madsen, *Probabilistic forecasts of wind power generation by stochastic differential equation models*, J. Forecasting 35(3), 2016。
5. Chen & Gao, *Learning residual distributions with diffusion models for probabilistic wind power forecasting*, Energies 18(16):4226, 2025（MDPI 拒绝自动访问）。确定性基线加残差扩散模型，可作为生成式对照。
6. *Hybrid SDE–neural networks for wind power prediction from SCADA*, MDPI Electricity 6(3):48, 2025（[MDPI](https://www.mdpi.com/2673-4826/6/3/48)）。

## 4. 可以据此尝试的改进（尚未启动）

| 优先级 | 想法 | 来源 | 代价 |
| --- | --- | --- | --- |
| 高 | 潜在 SDE 起点对齐、偏差衰减（U_ancd，已排队） | Caballero 的偏差衰减；NCDSSM | 已在跑 |
| 中 | SW_e2e 联合微调时给 m 加 λ·MSE 锚定损失 | Molavipour 等 | 小，18 个风场 × 3 个种子 |
| 中 | 一步 NLL 阶段改在 Lamperti 变换后的空间里做 | Caballero 等 | 小，需改似然 |
| 中 | 按提前期的 SSR 诊断、推断时去掉噪声的消融 | SDECast | 只需评估，不用训练 |
| 低 | 用 ERA5 训练 m（只学天气到功率的转换），SDE 只学 NWP 误差 | Dantas & Browell | 较大，需要接入 ERA5 |
| 低 | 天气路径全变差与预报误差的关系 | Shahid 等 | 只需评估 |

## 补充结果（2026-11-25 上午，18 个风场，3 个种子平均，相对 SW_roll_infl）

| 模型 | 形式 | 相对 CRPS | 胜/18 | 0–3h | 12–24h |
| --- | --- | --- | --- | --- | --- |
| **U_scr_ancd** | 潜在 SDE，从零训练，起点对齐、偏差衰减：x(t) = D(z_t) + (x_obs(0) − D(z₀))·e^{−λt} | **−0.63% [−1.57, +0.32]** | 11 | −1.3% | −0.7% |
| U_ancd | 同上，用阶段 A 初始化 | −0.28% [−1.09, +0.51] | 8 | −0.3% | −0.3% |
| SW_e2e | 功率空间 S-WODE，端到端微调 | −0.21% [−0.42, −0.00] | 11 | −0.1% | −0.4% |
| SW_cdea | 功率空间 CDE-SDE，加自主项 | −0.18% [−1.22, +0.97] | 9 | −0.3% | 0.0% |
| SW_free | 功率空间自由漂移 | +0.04% [−0.95, +1.06] | 10 | −0.5% | −0.2% |
| U_scr_anc | 起点对齐、偏差永久保留 | +1.07% | 5 | −0.9% | +1.6% |
| SW_cdea_c | 加自主项，只用 CRPS | +1.51% | 4 | +0.7% | +1.2% |
| U_scr | 潜在 SDE，从零训练，无对齐 | +1.85% | 4 | +24.8% | −1.4% |
| SW_cde | 功率空间 CDE-SDE，无自主项（方案原式） | +2.20% [+0.94, +3.41] | 2 | +2.3% | +2.0% |
| U_ref | 潜在 SDE 参考配置 | +3.07% | 1 | +29.6% | −0.3% |
| U_anc | 起点对齐（阶段 A 初始化），偏差永久保留 | +5.55% | 1 | +6.9% | +4.9% |

配对：
- 偏差衰减相对无对齐：U_ancd 对 U_ref −3.25% [−3.92, −2.57]，18/18；U_scr_ancd 对 U_scr −2.43%，17/18。0–3h 都改善约 21–23%。
- U_scr_ancd 对 SW_e2e −0.42% [−1.25, +0.43]，9/18，不显著。

结论：
1. 潜在 SDE 在短时效上的劣势，完全来自起点没有对齐。起点对齐、偏差随时间衰减之后，潜在 SDE 与功率空间 S-WODE 持平，平均 CRPS 0.0575，是目前所有结构中最低的，但与 SW_e2e 的差异不显著。
2. 永久保留起点偏差（U_anc）会让长时效变差。偏差衰减（与 S-WODE 的 κ 回复项作用相同）是必需的。
3. 潜在 SDE 矩阵中各优胜配置在 3 个种子下：只有从零训练（−1.18%）、HET（−0.58%）、A→C（−0.42%）仍显著优于 U_ref；W1、dz32、λ 的收益在种子平均后消失。

## 53 个风场联合训练（进行中）

- 风场：56 个场站去掉 40、47、51（这三个场站 2024 年的容量水平相比 2022–2023 年大幅上升），共 53 个。
- 训练样本：53 个风场的滚动起报样本，共 160236 个（rolldata_J53.npz）。验证集和测试集与单风场协议完全相同，所以可以与单风场模型逐风场配对比较。
- 风场身份：Pangu 特征逐风场标准化，并在每个小时节点上拼接 53 维风场 one-hot。
- 变体：J_WODE_cop、J_SW、J_SW_e2e、J_SW_ft（联合模型再逐风场微调）、J_SW_free、J_SW_cdea、J_U_scr_ancd；每个都跑种子 0/1/2。
- 代码：`code/swode_joint.py`；评估：`code/eval_all.py` 第 7 节，与单风场对应模型配对比较。
