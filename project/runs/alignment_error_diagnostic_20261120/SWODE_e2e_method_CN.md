# S-WODE（SW_e2e）方法方案

2026-11-25。代码见 `code/swode2.py`（`WODE`、`SDEHead`、`simulate`、`onestep_nll`、`ens_loss`、`train_stage1`、`train_sde`、`train_joint`），评估见 `code/eval_all.py`。

## 0. 结论：SW_e2e 是目前证据最充分的最优模型

日前（D−1 23:00 起报，96 个 15 分钟点）单风场概率预测，18 个吉林风场，2024 年偶数月测试：

| 模型 | 种子数 | 相对 SW_roll_infl 的 CRPS | 95% CI（按天 bootstrap） | 胜/18 |
| --- | --- | --- | --- | --- |
| **SW_e2e**（本文方法） | 5 | **−0.30%** | **[−0.53, −0.08]** | 14 |
| U_scr_ancd（起点对齐的潜在 SDE） | 3 | −0.63% | [−1.57, +0.32] | 11 |
| SW_cdea（功率空间 CDE-SDE + 自主项） | 3 | −0.18% | [−1.22, +0.97] | 9 |
| SW_free（功率空间自由漂移） | 3 | +0.04% | [−0.95, +1.06] | 10 |

- SW_e2e 是唯一在 5 个种子上方向全部一致、置信区间不含 0 的改进。
- U_scr_ancd 的均值略低，但相对 SW_e2e 不显著（−0.42%，[−1.25, +0.43]），而且结构上有多处没有依据的工程设计。
- 所以推荐 SW_e2e 作为主方法。
- 53 个风场联合训练的结果还在跑，未计入上表。

SW_e2e 的绝对指标（5 个种子平均）：CRPS（15 分钟）0.0577，集合均值 MAE 0.0844，RMSE 0.1224，80% 区间覆盖率 0.806。

## 1. 问题设定

- **输入**
  - 起报前 24 h 的 15 分钟实测功率（96 点），已按装机容量归一化。
  - Pangu 气象预报：D−1 23:00 至 D 23:00，共 25 个小时帧，在场站位置做四点双线性插值。每帧 12 个特征：10 个 Pangu 场站特征、去耦合的 100 m 风速估计，以及该风速经等距回归功率曲线换算的功率。
- **输出**：D 日 96 个 15 分钟点的功率**轨迹集合**（50 条）。轨迹之间的时间相关性要合理，不只是逐点给出边际分布。
- **训练**：2022–2023 年滚动起报样本（每个 Pangu 发布 8 个起报时刻）。验证集为 2024 年奇数月，测试集为 2024 年偶数月，都按日前 23:00 协议。

## 2. 模型总览

两部分串联，最后整体端到端微调：

```
小时级 Pangu (25 帧) ──BiLSTM──► 隐节点 h_k ──样条 + 残差 ODE──► 连续天气路径 H(t)
                                                                    │
历史功率 ──LSTM──► c_y ─┐                                           ▼
                        ├─► z(0) ──► Neural CDE: dz/dt = F(z,H)·dH/dt ──► 均值路径 m(t) = D(z(t))
实测 u0 ────────────────┘                                                  │
                                                                           ▼
                功率空间 SDE： du = [ dm/dt + κ(·)(m − u) ] dt + b(·)·√(u(1−u)+δ)·dW,   u(0) = u0
                                                                           │
                                                                           ▼
                             50 条功率轨迹 ──► 离散度放大 λ（验证集选定）──► 输出
```

- **第一部分 WODE**（weather-driven ODE）：把逐小时、有误差的 NWP 变成连续时间上的"天气所支持的功率路径" m(t)。
- **第二部分**：功率空间的随机微分方程。实际功率 u 从实测值出发，跟着 m 的变化走，并逐渐回复到 m；同时在功率上加入有界的随机扰动。

## 3. 第一部分：WODE 均值路径

### 3.1 连续天气路径 H(t)

```
h_0..h_24 = MLP( BiLSTM( 25 个小时帧特征 ) )                       隐节点，32 维
H_base(t) = Hermite 三次样条(h_k)，节点导数用后向差分
dr/dt     = tanh( G([r, H_base, h_k, h_{k+1}, s]) ) ⊙ softplus(g)    小时内残差 ODE，s ∈ [0,1) 为小时内位置
H(t)      = H_base(t) + a_k · s²(1−s)² · r(t)                         a_k = sigmoid(gate(h_k, h_{k+1}))
```

| 设计 | 来源与原因 | 我们的证据 |
| --- | --- | --- |
| 把离散的 NWP 变成连续路径，作为后续动力学的"控制信号" | **Kidger et al. 2020（Neural CDE）**：Neural ODE 的解只由初值决定，无法在演化过程中吸收新信息；Neural CDE 用一条由观测插值得到的连续路径 X(t) 来驱动状态，是 RNN 的连续时间版本，能自然处理不规则采样和多变量输入 | NWP 是小时级、功率是 15 分钟级，分辨率不一致正是这种情况 |
| 三次 Hermite 样条，节点导数用后向差分 | **Morrill et al. 2021（Neural CDEs for online prediction tasks）**：为 Neural CDE 比较了多种插值方式，指出后向差分 Hermite 样条在保持路径光滑的同时只用到当前及过去节点的差分 | – |
| 残差 ODE 只在小时内部起作用（s²(1−s)² 在节点处为 0） | 我们自己的设计：小时内的风速变化不一定是三次多项式，允许网络学习小时内的非线性；在整点处保持与 NWP 节点一致 | 只用固定样条（SW_spline）比完整模型差 +1.15% [+0.52, +1.81]（滚动训练） |
| 输入中带提前期、小时 sin/cos | Kidger et al. 2020 建议把时间作为控制路径的一个通道。我们的机理实验表明，这些通道让 CDE 隐式具备了"天气不变时也能演化"的自主漂移 | 去掉时间通道、只用逐小时节点的严格纯 CDE 差 +2.86%；在它上面加显式自主项可以挽回 −1.57%，但仍不如原 WODE |

### 3.2 状态方程（Neural CDE）

```
c_y = LSTM(历史 96 点功率) 的摘要,   c_x = 天气摘要
p0  = u0 + 0.1·tanh( φ(c_y, c_x) )
z(0) = ψ(p0) + χ(c_y, c_x)                            z 为 16 维

dz/dt = F_θ(z, H(t)) · dH/dt                          F_θ 输出 16×32 矩阵：tanh(MLP([LN(z), LN(H)])) ⊙ softplus(f)
m(t)  = 1.05 · sigmoid( D(z(t)) )                     t = 0, 0.25, …, 24 h；RK4，步长 15 分钟
```

- **为什么是 F(z,H)·dH/dt，而不是 f(z,H)**：这是 Neural CDE 的定义形式（Kidger 2020）。功率状态的变化由天气的**变化**驱动，响应强度 F 又依赖当前状态。例如在额定功率附近，风速再增大，功率也不会再变。
- **为什么输出 1.05·sigmoid**：功率已按装机容量归一化；数据中偶有略超装机的情况，所以上界取 1.05。
- **训练**：用 MSE 训练，AdamW（学习率 2e-3，权重衰减 1e-4），批大小 256，最多 80 轮，验证集早停（耐心 10 轮），梯度裁剪 1.0。

## 4. 第二部分：功率空间 SDE

### 4.1 方程

记 u = x/1.05 ∈ [0,1] 为归一化功率，μ(t) = m(t)/1.05：

```
du = [ dμ/dt + κ(·)·(μ − u) ] dt  +  b(·)·√( u(1−u) + δ ) · dW,        u(0) = u0 / 1.05,   δ = 0.01

κ, b = softplus( MLP( u, μ, dμ/dt, P·H(t), t/24, 小时 sin/cos, 年内日 sin/cos ) )
       MLP：12 → 32 → 32 → 2（GELU）；初始化时 κ ≈ 0.3 /h，b ≈ 0.6
```

数值求解采用投影 Euler–Maruyama：每 15 分钟分 3 个子步（5 分钟），μ 和 H 在 15 分钟节点间线性插值，每步后把 u 截断到 [0, 1]。每个起报日模拟 50 条轨迹。

### 4.2 每一项的来源与理由

**(1) 导数跟踪项 dμ/dt**
- **Iversen et al. 2016（IJF，风速 SDE）原文**："the mere introduction of the NWP as an exogenous input to the SDE model is not advantageous, as it results in the simulated process systematically lagging behind the NWP. … We solve this issue by introducing the derivative of the NWP as well." 即只把 NWP 当作输入时，模拟过程会系统性地滞后于 NWP，需要同时输入 NWP 的导数。
- **Caballero et al. 2021（Stat. Comput.）Remark 1**：只有回复项 −θ₀(X − p) 时，即使起点无偏（E[X₀] = p₀），均值也会变成 E[X_t] = p_t − e^{−θ₀t}∫₀ᵗ ṗ_s e^{θ₀s} ds，也就是滞后于预报。加上导数项后漂移为 ṗ_t − θ_t(X_t − p_t)，可以证明 E[X_t] = p_t，即"模型以预报为中心"。论文称这一项能"有效消除统计推断中的偏差"，并在乌拉圭风电数据上用 AIC 比较：有导数跟踪 −73700，无导数跟踪 −58286。
- **我们的证据**：去掉这一项（SW_noderiv），CRPS 只差 +1.0%，但轨迹结构是错的：15 分钟增量的标准差比实测大 2.1–2.3 倍，偏差的 3 h 自相关只有 0.03–0.05（实测约 0.32）。

**(2) 均值回复项 κ(·)(μ − u)，κ 随状态变化**
- **Møller, Zugno & Madsen 2016（J. Forecasting）**：认为当 x 等于预报值时漂移为 0 是自然的要求（"it would be natural to require that the drift term is zero for x = p̂"），因此取漂移 −θ_t(x − p̂)；并允许 θ_t 随时间和预报功率变化。
- **Caballero et al. 2021**：使用时变的回复速度 θ_t，并证明 θ_t 满足条件 θ_t ≥ max((αθ₀ + ṗ_t)/(1 − p_t), (αθ₀ − ṗ_t)/p_t) 时，解存在、唯一且始终留在 [0,1] 内。由此也得到：在 p 接近 0 或 1 时，回复必须更强。
- **我们的做法**：把常数或时间函数 θ_t 换成神经网络 κ(·)，输入当前功率、参考路径及其斜率、天气、时效和季节，让回复速度随状态自适应。
- **作用**：u 从实测功率 u₀ 出发，而起报时刻的 NWP 误差（u₀ 与 μ(0) 之差）会以 exp(−∫κ dt) 的速度逐渐消失。短时效因此贴近实测，长时效回到天气驱动的路径。
- **我们的证据**：
  - κ = 0（SW_k0）差 +7.9%；
  - κ、b 取常数（SW_const，即文献原式）差 +1.59%（0/18）；
  - 在潜在空间建模、起点不对齐时，0–3h 差约 +30%。起点对齐但偏差不衰减时（U_anc），长时效差 4–5%。这两点都说明"从实测出发 + 偏差衰减"缺一不可。

**(3) Jacobi 型扩散 √(u(1−u) + δ)**
- **Møller et al. 2016**：功率天然位于 (0,1)，所以扩散在边界上必须为 0（σ(0) = σ(1) = 0），他们选用 logistic 型 SDE 的 √(x(1−x))。同时，由于"无论预报值是多少，总存在一些不确定性"，他们额外加了一个测量误差项。我们的 δ = 0.01 起相同作用：在 0 或 1 附近保留少量波动，也避免轨迹卡死在边界上。
- **Møller et al. 2016 的实证**：预报误差的标准差强烈依赖预报功率，在 0.55 附近最大，因为功率曲线在这里最陡；对时效的依赖较弱。√(u(1−u)) 的形状正好体现了这一点。
- **Caballero et al. 2021**：同样采用 Jacobi 型扩散 √(2αθ₀X(1−X))，即时间非齐次的 Jacobi 过程。
- **我们的证据**：扩散振幅 b 只用 u 作输入（SW_bu），与完整输入相比只差 +0.04%（3 个种子），说明扩散主要由功率水平决定，与 Møller 的发现一致。

**(4) 用 SDE 生成轨迹，而不是逐时效给分布**
- **Iversen et al. 2017（Wind Energy）**：逐时效的概率预报"缺乏不确定性随时间演化的信息，以及不同时效预报误差之间的相关性"，而这正是多时段决策问题（如储能调度、日前交易）需要的。SDE 能同时给出预测密度和轨迹。
- **Møller et al. 2016**：SDE 形式的状态空间模型"用很少的参数就能同时描述误差的相关结构，以及有界、不对称、依赖状态的预测分布"。
- **我们的证据**：SW_roll_infl 相对逐点概率基线并加 copula 生成轨迹的方法：
  - 比 WODE_cop 好 −4.50%（18/18）；
  - 比 GH_cop 好 −4.10%（18/18）；
  - 比 QR_cop 好 −3.37%（16/18）。

## 5. 训练

### 5.1 三个阶段

1. **阶段 1：WODE**，用 MSE 训练，见 3.2 节。
2. **阶段 2a：一步转移似然（NLL）**。冻结 WODE，只训练 κ、b 网络。对每个观测到的 15 分钟转移，用 Euler 一步的高斯近似：
   ```
   u_{k+1} | u_k ~ N( u_k + drift·Δ,  b²·(u_k(1−u_k)+δ)·Δ ),   Δ = 0.25 h
   ```
   - 全批量 Adam，学习率 3e-3，最多 200 轮，耐心 20。
   - 来源：Iversen 2016/2017 和 Møller 2016 都用一步预测似然估计 SDE 参数（扩展 Kalman 滤波）；Iversen 2016 指出"用一步数据估计的模型可以直接用于多步预报"。Caballero 2021 同样基于转移密度的近似似然。
3. **阶段 2b：多步评分规则微调**。仍冻结 WODE，模拟完整 24 h 轨迹（每个样本 4 条），最小化：
   ```
   L = fairCRPS(15 分钟) + fairCRPS(小时平均) + 能量得分 / √96
   ```
   - Adam，学习率 1e-3，批大小 64，最多 25 轮，耐心 5。
   - CRPS 和能量得分都是严格正当的评分规则（Gneiting & Raftery 2007），最小化它们得到的就是校准、锐利的预测分布。fair 版本对有限集合是无偏的（Ferro 2014），所以训练时每个样本只需 4 条轨迹。能量得分作用在整条 96 点轨迹上，约束轨迹的时间相关性。
   - 我们的证据：只用 NLL 训练（SW_nllonly）差 +2.11%；只用多步损失训练（SW_crpsonly）只差 +0.08%，但 3 h 自相关从 0.30 降到 0.21。所以 CRPS 的主要收益来自多步阶段，NLL 预训练则让时间结构更稳定。

### 5.2 端到端微调：SW_e2e 与 SW 的区别

以阶段 1 的 WODE 和阶段 2 的 κ/b 网络为起点，**解冻全部参数**，继续用 5.1 节阶段 2b 的多步损失联合训练：WODE 学习率 1e-4，κ/b 网络学习率 3e-4，批大小 64，最多 25 轮，验证集早停（耐心 5）。

- **为什么需要这一步**：分阶段训练时，WODE 用 MSE 训练，得到的是条件均值。可是对 SDE 最有用的参考路径不一定是 MSE 最优的那条。端到端微调让 m(t) 也朝"最终概率预报最好"的方向调整。
- **证据**：
  - 5 个种子全部改进，平均 −0.30% [−0.53, −0.08]，14/18；
  - 改进主要在 12–24h（−0.50%）；
  - 微调后 WODE 的确定性 MAE 从 0.0866 降到 0.0860，变化很小，说明这一步主要是对已有结构做细调，而不是重新学习。
- **作为对照**：用同样的端到端训练，但去掉 m 和"跟踪 + 回复"结构的自由神经漂移（SW_free），结果与 S-WODE 打平（+0.04%）。结构化形式的价值主要在可解释性和轨迹形态（κ 是误差衰减率，b 是波动强度），而不在于更低的 CRPS。

### 5.3 离散度放大（推断时）

```
x_i  ←  clip( x̄ + λ·(x_i − x̄),  0,  1.05 )
```

其中 x̄ 是集合均值。λ 在验证集上从 0.8–2.5（步长 0.05）中选取，使 CRPS(15 分钟) + CRPS(小时) 最小；每个风场、每个种子分别选择，平均约 1.14。

- **原因**：多步训练后，集合的离散度仍然偏窄，未放大时 80% 区间覆盖率只有约 0.69。
- **证据**：放大后 80% 覆盖率为 0.806，90% 覆盖率为 0.893，接近名义水平；CRPS 再降 −0.48%（18/18）。这是我们自己的后处理步骤，属于常见的集合离散度校准，没有特定文献来源。

### 5.4 滚动起报训练样本

每个 Pangu 发布（00 UTC）取 8 个起报时刻（发布后 7、9、…、21 h），每个起报时刻构造一个"未来 24 h + 过去 24 h"样本。只保留整个窗口都落在训练期、且通过数据清洗的样本。验证集和测试集仍用日前 23:00 协议，保持不变。

- **原因**：单风场每天只有 1 个日前样本，两年约 600 个，不够训练可学习的天气路径。
- **证据**：滚动训练相对逐日训练好 −1.38%（16/18）。固定样条与可学习路径的优劣也因此反转：数据少时固定样条更好，数据多时可学习路径更好。

## 6. 结构有效性的消融汇总（18 个风场，相对 SW_roll / SW_roll_infl）

| 去掉或替换 | 变体 | CRPS 变化 | 说明 |
| --- | --- | --- | --- |
| NWP 控制（漂移只看 u） | SW_auto | +54.2% | 日前预报必须由 NWP 驱动 |
| 回复项 | SW_k0 | +7.9% | 起报偏差无法消失 |
| 改在潜在空间建 SDE（起点不对齐） | U_ref | +3.1% | 0–3h 差约 30% |
| 只用 NLL 训练 | SW_nllonly | +2.11% | 多步评分规则是主要收益来源 |
| κ、b 取常数（文献原式） | SW_const | +1.59% | 神经网络参数化有收益 |
| 固定样条天气路径 | SW_spline | +1.15% | 小时内残差 ODE 有用 |
| 导数跟踪项 | SW_noderiv | +1.0% | 轨迹结构错误（增量和自相关） |
| 离散度放大 | SW_roll | +0.48% | 覆盖率从 0.69 提高到 0.81 |
| 端到端微调 | SW（相对 SW_e2e） | +0.30% | 5 个种子一致 |
| 扩散条件化、历史上下文、加宽训练集合、OU 随机趋势、显式自主项 | SW_bu、SW_buH、SW_cH、SW_M8、SW_U、SW_A* | −0.1% 到 +1.2% | 都没有收益，不纳入 |

## 7. 参考文献

- Iversen, E. B., Morales, J. M., Møller, J. K., Madsen, H. (2016). Short-term probabilistic forecasting of wind speed using stochastic differential equations. *International Journal of Forecasting*, 32(3), 981–990.
- Iversen, E. B., Morales, J. M., Møller, J. K., Trombe, P.-J., Madsen, H. (2017). Leveraging stochastic differential equations for probabilistic forecasting of wind power using a dynamic power curve. *Wind Energy*, 20(1), 33–44.
- Møller, J. K., Zugno, M., Madsen, H. (2016). Probabilistic forecasts of wind power generation by stochastic differential equation models. *Journal of Forecasting*, 35(3), 189–205.
- Caballero, R., Kebaier, A., Scavino, M., Tempone, R. (2021). Quantifying uncertainty with a derivative tracking SDE model and application to wind power forecast data. *Statistics and Computing*, 31, 64.
- Kidger, P., Morrill, J., Foster, J., Lyons, T. (2020). Neural controlled differential equations for irregular time series. *NeurIPS*.
- Morrill, J., Kidger, P., Yang, L., Lyons, T. (2021). Neural controlled differential equations for online prediction tasks. arXiv:2106.11028.
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Quarterly Journal of the Royal Meteorological Society*, 140(683), 1917–1923.

说明：
- Iversen 2016/2017、Møller 2016 和 Caballero 2021 中引用的原话和结论，已对照 `method_docs/paper/` 中的原文核对。
- Kidger 2020、Morrill 2021、Gneiting & Raftery 2007、Ferro 2014 的论点按其公开摘要和通行理解概括，写论文前需再核对原文。
