# Main framework figure for the manuscript

This English figure presents the overall architecture and the two functional designs at paper-figure granularity. Layer widths and exhaustive feature definitions remain in the implementation supplement rather than inside the main figure.

## English caption

**Overview of the framework for ultra-short-term wind power forecasting.** (a) Target-farm and regional power observations are combined with hourly weather forecasts to predict future power changes, which are added to the current observed power. (b) Cross-scale representation construction preserves an interpolated affine weather representation and adds a low-rank correction conditioned on the full power trajectory, operating-state summary, window-wide wind changes, and target time. The coefficient output is zero-initialized. (c) State-conditioned power response modeling combines the corrected weather representation with projected operating, regional, and auxiliary features. A separate history encoder supplies memory to the power decoder, followed by a power prediction head. Solid arrows indicate data flow; paired dashed lines connect overview modules to their expanded designs.

## Module scope

| Paper figure label | Code / actual role |
|---|---|
| Power observations | Target-farm 24-point power history and available regional power observations. |
| Weather forecasts | Eight hourly forecast nodes, fourteen meteorological channels. |
| Interpolation; Affine encoder | Raw-channel temporal interpolation, followed by three affine Linear layers without nonlinear activations. |
| Trajectory encoder | Two Conv1D/GELU layers, flattening, and a 16-dimensional full-history readout. |
| State summary | The 17-dimensional summary used by the representation module; includes operating and selected regional descriptors. |
| Window-wide wind changes | Thirty wind-speed change descriptors across the hourly window plus eight node-time offsets. |
| Coefficient network; Learned basis | Joint condition and target time produce two bounded coefficients; a learned 2→64 projection generates the additive correction. Only the coefficient output layer is zero-initialized. |
| History encoder | Independent Transformer history encoder; it does not share parameters with the convolutional trajectory encoder. |
| Alignment | Two affine projections after the representation correction. |
| Weather adapter | Retained neutral adapter, conditioned on aligned weather and time-dependent features. |
| Operating-state context | Sum of site, time/site, operating/forecast-derived features, regional statistics, and neighbor readout projections. This is not identical to the 17-dimensional state summary in panel (b). |
| Regional readout | Overview grouping of ring-statistic projection and the pooled-history neighbor attention path. It does not imply a new spatial reconstruction operator or independent raw histories from eight neighbors. |
| Power decoder; Power head | Transformer decoder with separate query and history-memory inputs, followed by the residual power head. |

## 中文说明

本图用于论文正文总框架，采用全英文短标签，去掉中文讲解、问题陈述横幅、层宽目录和批量维度表。总体骨干及两个细节框分别展示跨尺度表示构建与场站功率响应建模。

两个设计仍按当前实际计算路径绘制：先在仿射天气基底上增加低秩修正，再进行天气对齐、适配器调整、多源上下文求和及历史记忆解码。图中的分组是论文展示层级，不新增模型组件，不把常规投影或标准Transformer单独宣称为创新。

图不声称重建真实亚小时气象，不声称分别识别格点到局地气象偏差与运行控制效应，也不表示两个设计已独立通过全部实验门槛。

Implementation details: [layer-level figure and specification](../hfull_implementation_v21_20261117/ARCHITECTURE_CN.md).
