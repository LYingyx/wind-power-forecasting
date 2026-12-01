# H-FULL 框架图 v20：图注与实现对应

## 统一科学问题

在缺乏场站实测气象、预报起报 15 h 后才可用且气象与功率分辨率不同的条件下，如何以当前实测功率为预测参考，联合利用完整的 15 min 功率历史、当前及区域运行状态、全窗口 1 h 气象变化，构造面向未来 0–6 h 功率预测的解码查询？

图中将两个环节组织为同一架构：起点锚定及保留的天气基底构成参考，完整历史与全窗口气象共同生成查询校准。运行状态条件化与跨尺度信息交互在同一个 H-FULL 算子内完成，不画成两个互不相连的插件。

## 中文图注

**起点锚定的历史—气象联合查询校准框架。** 目标风场的 24 个历史功率观测以 15 min 间隔输入两条不同路径：原历史编码器提供解码所需的完整记忆，小型一维卷积编码器提取轨迹特征。H-FULL 联合轨迹特征、当前运行及区域状态、全部 8 个小时气象节点的风速变化描述和预测时间坐标，生成低秩加性查询残差。该残差在解码前与线性插值及仿射天气编码构成的基底相加；解码器结合既有状态、空间与时间上下文读取历史记忆，预测相对当前实测功率的未来变化。最终加回起点功率，得到 24 个 15 min 功率预测值。图中左侧三路输入在中央联合条件化，历史记忆走上方通道，天气基底走下方通道，起点功率标记于输出端附近。蓝、青绿、灰玫瑰与琥珀色分别表示历史、气象、校准与运行参考。曲线和天气缩略图均为概念示意，不是实测结果。

## English caption

**Origin-anchored forecasting with joint history–weather query calibration.** The target farm's 24 power observations at 15-min intervals feed two distinct paths: the backbone history encoder provides full decoding memory, while a compact temporal convolutional encoder extracts trajectory features. H-FULL jointly conditions a low-rank additive query residual on these trajectory features, current and regional operating-state descriptors, wind-change descriptors from all eight hourly forecast nodes, and forecast-time coordinates. The residual is added to the linearly interpolated and affinely encoded weather baseline before history-aware decoding. Existing operating, spatial and temporal context is retained. The decoder predicts future power changes, which are added to the current observed power to produce 24 forecasts over the next six hours. Curves and weather thumbnails are schematic; they do not depict empirical results or reconstructed sub-hourly weather.

## 实现对应

| 图中概念 | 代码中的对应 | 不能据此推断 |
| --- | --- | --- |
| Observed power | 本站历史 `h`，邻站和区域功率另经已有上下文路径使用 | 本站 Conv1D 同时编码所有邻站序列 |
| Trajectory encoder | `HistoryRefinement.history`：两层 Conv1d/GELU，随后全窗口读出；输入为相对起点轨迹、相邻差分、历史时间坐标 | 从实测功率唯一识别了局地风速或因果传播 |
| Joint trajectory–weather context | 17 维 `state_c`、16 维轨迹特征、30 维风速变化、8 维节点时间、2 维目标时间，共 73 维条件 | 非线性网络读取完整 64 维潜天气 |
| Full-window wind changes | 全 8 节点的 10 m/1000 hPa 风速相对起点变化，以及 7 段相邻差分 | 只使用单个小时片段或重建真实亚小时天气 |
| Low-rank query calibration | `0.5*tanh(network(context,time))` 的两个系数，经 `basis: 2→64` 映射；系数输出层零初始化 | 生成式随机采样、乘性兑现门控、硬功率边界 |
| Linear weather reference | `projection(b['weather'])`，保持 R0 先插值再 E2L 的数值顺序 | 以某个未来实测天气作为参考 |
| Query addition | `base + refiner(...)`，随后进入已有 query 对齐/融合 | 残差只补小时内部高频或只调整相位 |
| Operating / regional context | 图中为既有输入特征集合的概念归组；模块条件 `state_c` 与骨干 SEL/NeighborReadout/Rings/site/time 是不同投影 | 所有上下文用完全相同的向量进入两处；邻站传播机制已被证实 |
| Full historical memory | `decode()` 中独立的原历史编码器提供 memory，供 decoder 交互 | 图中的 Conv1D 替换了原历史编码器 |
| Output anchor | `h[:, -1:] + head(hidden)` | 起点锚点可严格消除 NWP 初值误差或保证容量边界 |

代码参考（相对本文件）：

- [H-FULL 模块及天气窗口描述](../../runs/daily_history_refinement_20261116_v7/code/model.py)
- [既有解码器与输出锚点](../../runs/daily_history_refinement_20261116_v7/code/parent_model.py)
- [状态及历史输入](../../runs/daily_history_refinement_20261116_v7/code/data.py)
- [该轮实验说明](../../runs/daily_history_refinement_20261116_v7/README_CN.md)

图中 `Q0 + ΔQ` 是保留天气部分的简写；实际 W0 还对其线性对齐并加入既有 site/time、SEL、区域和近邻上下文。共享的线性对齐可以吸收到图中有效残差基底 U 中。它不是实际全部查询只有两项的逐行代码表达。

24 个历史点覆盖 t0−5.75 h 至 t0；24 个未来目标为 t0+0.25 h 至 t0+6 h。图中起点圆点只是当前观测，不能当作第一个未来预测点。8 个天气节点的实际相对时间由 offset 确定，不能画成固定的 0 至 7 h 而省略起点相位。

## 文案边界

- 15 h 是预报可用延迟；约 15–45 h 是未来目标对应的预报时效范围。两者不应都称为“起报延迟”。包含历史气象窗口时，现有协议报告也会出现 9–45 h 的更宽范围。
- 当前可得的功率观测是局地天气与运行工况的代理，不能无额外观测论证就称为唯一、无混杂的代理。
- 图中的时间序列特征可称“近期演化”或“轨迹特征”；“动量”是解释性类比，不是已定义并被识别的物理动量。
- 当前预测收益支持继续研究 H-FULL；状态归因与完整强基线门槛仍应按结果分别报告。框架图不加入“全面胜出”“已证实兑现机制”等结果性标签。

## 本版阅读顺序

先读左侧 H、c、W 三路输入，再读中央 H-FULL 与查询加法，最后读右侧解码及功率输出。上方历史记忆和下方天气基底是保留的骨干路径。P0 在输出端作为已观测标量重复标记，来源仍是同一份历史的最后一点。
