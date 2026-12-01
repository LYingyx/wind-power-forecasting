# H-FULL 实现结构与图中模块对应

本图对应 `daily_history_refinement_20261116_v7` 的 **W0 / H-FULL / E2L / neutral / R3 输入**，不是此前的 R3/R4 生成式模型，也不是 TF-H-FULL。保留原有概念示意图，本文件配套补充具体结构图。

配置来自 [W0_R3.json](../../runs/daily_history_refinement_20261116_v7/assets/selected/W0_R3.json)：宽度 64、Transformer dropout 0.05。已用实际类实例和 B=2 合成输入做 CPU 前向核对，记录在 [ARCHITECTURE_CHECK.json](ARCHITECTURE_CHECK.json)。核对只用于绘图，没有改动实验代码或运行训练。

## 1. 主计算路径

图中省略 batch 维 B；`FC a→b` 表示逐位置的 `Linear(a,b)`。除特别注明外，线性层具有 bias。星号表示该层权重及存在的 bias 均零初始化。

\[
M = \operatorname{TransformerEncoder}\bigl(\operatorname{Linear}_{2\to64}[H,\text{clock}]\bigr),
\]
\[
Z_0 = \operatorname{E2L}\bigl(\operatorname{lerp}(W)\bigr),\qquad
Z = Z_0 + \Delta Z,\qquad
w = \operatorname{align\_out}\bigl(\operatorname{align\_v}(Z)\bigr),
\]
\[
Q=w+A+C,\qquad
\hat P=P_0+\operatorname{Head}\bigl(\operatorname{TransformerDecoder}(Q,M)\bigr).
\]

| 模块 | 实际层结构 | 输入 → 输出（省略 B） |
|---|---|---|
| 历史输入 | 功率与 clock 拼接，clock 为 −23/24,…,0 | 24 → 24×2 |
| History projection | Linear 2→64 | 24×2 → 24×64 |
| History encoder | 2×标准 TransformerEncoderLayer，4 heads，d=64，FFN=128，pre-LN，ReLU，dropout=0.05 | 24×64 → 24×64 |
| 天气插值 | 对已标准化的 14 个原始天气通道做线性插值 | 8×14 → 24×14 |
| E2L | Linear 14→64 → Linear 64→64 → Linear 64→64，层间无激活 | 24×14 → 24×64 |
| H-FULL 残差加和 | Z₀ + ΔZ，先加和后对齐 | 两个 24×64 → 24×64 |
| Alignment | Linear 64→64（无 bias）→ Linear 64→64，无激活、无 attention | 24×64 → 24×64 |
| Query fusion | w + A + C，逐元素相加 | 24×64 |
| Decoder | 2×标准 TransformerDecoderLayer，4 heads，d=64，FFN=128，pre-LN，ReLU，dropout=0.05；Q 与 memory 分别输入 | Q、M 均为 24×64 → 24×64 |
| Power head | Linear 64→32 → GELU → Linear 32→1★ | 24×64 → 24×1 |
| 起点锚定 | squeeze 后加 P₀=H[-1] | 24 → 24 |

历史 24 点从 t₀−5.75 h 至 t₀，目标 24 点从 t₀+0.25 h 至 t₀+6 h。当前 W0 路径没有额外正弦位置编码模块；clock、目标时间特征与适配器位置 bias 分别承担相应输入角色。Decoder 未传入因果遮罩。锚定不等价于输出限幅，也不保证消除 NWP 初值偏差。

## 2. H-FULL 展开

代码来源：[model.py](../../runs/daily_history_refinement_20261116_v7/code/model.py)。

| 子模块 | 结构 / 内容 | 维度 |
|---|---|---|
| 轨迹三通道 | H−P₀、相邻差分 ΔH（第一项为 0）、clock | 3×24 |
| Trajectory encoder | Conv1D 3→16，k=3、padding=1 → GELU → Conv1D 16→16，k=3、padding=1 → GELU | 3×24 → 16×24 |
| 历史压缩 | Flatten → Linear 384→16 → GELU，无池化 | 16×24 → 16 |
| 状态 c | P₀；1−P₀；过去 1 h 功率变化；完整历史窗的平均斜率；7 维运行状态；6 维区域摘要 | 17 |
| 全窗口风速描述 | 10 m 与 1000 hPa 两层风速，各含 8 个相对起点变化、7 个相邻节点差分，另含 8 个节点时间偏移 | 2×8 + 2×7 + 8 = 38 |
| 全局条件拼接 | c 与历史编码、天气描述拼接 | 17 + 16 + 38 = 71 |
| 目标时间 | lead_hours/6 与 (lead_hours−offset₀) mod 1 | 24×2 |
| 按目标步构造输入 | 将 71 维条件广播到 24 步后拼接目标时间 | 24×73 |
| 系数 MLP | Linear 73→32 → GELU → Linear 32→2★ → 0.5 tanh | 24×73 → 24×2 |
| 低秩投影 | Linear 2→64，无 bias，默认随机初始化 | 24×2 → 24×64 |

H-FULL 新增 **9,666** 个可训练参数。若系数为 a∈ℝ²⁴ˣ²，投影矩阵 U∈ℝ⁶⁴ˣ²，则 ΔZ=aUᵀ，单样本修正矩阵的秩不超过 2。零初始化的是系数网络末层，不是 U；初始 ΔZ 严格为 0。

风速由物理量 u、v 的向量模计算；起点风速先插值 u、v，再求模。风速变化除以 10 m/s，节点偏移除以 6 h。这里的天气描述与 64 维 E2L 潜表示是两条不同的路径。H-FULL 不读取后者，也不采样。

状态 c 的完整历史斜率实际是 `(H[-1]−H[0])/5.75`；“近 6 h”是窗口的习惯简称。状态中的 6 维区域摘要取标准化 rings 的索引 0、2、4、6、8、10。详见 [data.py](../../runs/daily_history_refinement_20261116_v7/code/data.py)。

## 3. 保留的上下文投影与求和 C

代码来源：[parent_model.py](../../runs/daily_history_refinement_20261116_v7/code/parent_model.py) 的 decode 与 [backbone.py](../../runs/daily_history_refinement_20261116_v7/code/backbone.py)。

| 分支 | 内容 | 投影 / 输出 |
|---|---|---|
| Site | 55 站 Embedding，每站 8 维，加 4 维静态特征，组成 s∈ℝ¹² | Linear 12→64，然后广播 24 步 |
| Context | 目标时间 3 维 + s 的 12 维 + 起点季度小时 phase/3 的 1 维 | Linear 16→64 |
| SEL | density 3 + dynamics 7 + stability 5 + operating state 7，共 22 维 | Linear 22→64★，无 bias |
| Rings | 12 维区域特征 | Linear 12→64★，无 bias，然后广播 24 步 |
| NeighborReadout | 见下一节 | 24×64 |

五路投影后的输出**相加**形成 C，不做拼接。站点 s 在 site 投影和 context 投影中各使用一次，这是实际代码行为。

令 ℓ=lead_hours/6，context 中的三个时间通道为 `[ℓ, sin(2πℓ/4), cos(2πℓ/4)]`。NeighborReadout 也使用等价的 `[lead_hours/6, sin(2π lead_hours/24), cos(2π lead_hours/24)]`。

## 4. neutral 适配器 A

`condition='neutral'` 仍保留 trainable adapter；“neutral”不表示移除了它。

1. 拼接 64 维全零 summary、全零 base、全零 delta、lead_hours/6，得到每步 67 维输入。
2. Linear 67→64 → GELU → LayerNorm(64)，再加可学习的位置 bias（24×64，初始为 0）。
3. 与 aligned weather w 拼接，得到 128 维输入。
4. Linear 128→64 → GELU → Linear 64→64★，输出 A，加到 Q。

此模式不读取真实历史摘要或未来标签。该适配器保留了非线性天气处理，所以“E2L 为纯仿射”不能扩大表述为“整个天气相关计算都严格线性”。图将 A 放在原有骨干中，避免与新增 H-FULL 混淆。

## 5. NeighborReadout

这是自定义的单次缩放点积注意力，不是额外的标准多头 Transformer。

| 部分 | 结构 | 维度（省略 B） |
|---|---|---|
| 邻域功率 | 输入一条汇总后的 22 步近邻历史 p，在 8 个几何位置槽重复 | 22 → 8×22 |
| Key 特征 | p、Δp、age/6、几何(dx,dy,distance)/100 | 176×6 |
| Key 网络 | Linear 6→32 → GELU → Linear 32→32 | 176×32 |
| Value 特征及投影 | [p,Δp] → Linear 2→32，无 bias | 176×2 → 176×32 |
| Query 特征 | 本站历史 H24（广播到各目标步）+ 目标时间3 + phase/3 的1维 + 物理 u10,v10 /10 的2维 | 24×30 |
| Query 网络 | Linear 30→32 → GELU → Linear 32→32 | 24×32 |
| Null token | key 和 value 各追加一个全零向量 | 177×32 |
| Attention | softmax(mask(QKᵀ/√32))V，屏蔽无效邻居 key，null token 保留 | 24×32 |
| Output projection | Linear 32→64★，无 bias | 24×64 |

图中必须写明“pooled neighbor history”，不能画成 8 条独立的邻站历史序列。当前拓扑为 55×8×3，CPU 核对记录验证了该形状。

## 6. 图注

**中文主图图注：** H-FULL 在 W0 骨干上的实现结构。历史功率及时间坐标经线性投影与标准 Transformer 编码器生成解码记忆；小时气象通道先插值至 15 min，再经三层无激活 E2L 仿射投影。新增 H-FULL 将完整历史轨迹的卷积表示、当前运行与区域状态、全窗口风速变化及目标时间联合映射为两维有界系数，经可学习基底生成加性天气查询修正。修正后的表示经过对齐投影，与保留的上下文及适配器输出相加形成解码查询。Transformer 解码器与功率输出头预测相对于起点实测功率的未来变化。星号标记零初始化层，图中省略 batch 维。

**English caption:** Implementation of H-FULL on the W0 backbone. Power history and clock coordinates are projected and encoded into decoder memory. Hourly weather channels are first interpolated to 15-min resolution and then passed through the affine E2L projection. H-FULL jointly conditions bounded rank-two coefficients on a convolutional representation of the full power trajectory, operating and regional state, full-window wind changes, and target time. A learned basis maps these coefficients to an additive latent correction before the alignment projections. The aligned weather, retained context branches, and neutral adapter form decoder queries. A Transformer decoder and a residual power head produce forecasts anchored at the observed initial power. Stars indicate zero-initialized layers. Batch dimensions are omitted.

**模块展开图图注：** 原有 W0 上下文分支、neutral 适配器及 NeighborReadout 的具体结构。上下文的五路投影相加形成 C；适配器输出 A 与 C、对齐天气 w 共同组成 Q。邻域读取使用汇总近邻历史和位置几何构造 key/value，并加入全零 null token。

## 7. 与概念图的符号关系

概念图用 ΔQ 统称查询校准。实现图用 ΔZ 专指加在 E2L 输出、alignment 之前的残差，并用 Q 表示 decoder 收到的完整查询，从而避免把不同位置混在一起。两张图对应同一模型，但实现图展开了概念图省略的骨干细节。
