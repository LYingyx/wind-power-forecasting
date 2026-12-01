# Suggested figure caption

**English.** Overview of the proposed history–weather query calibration framework. (a) Hourly numerical weather forecasts are linearly encoded and interpolated to form a baseline sequence of 15-minute decoder queries. A history encoder provides memory from observed power, and a history-conditioned decoder predicts power changes relative to the observed forecast-origin power. (b) The additional calibration branch jointly conditions on the complete recent power trajectory, wind-speed changes over the hourly forecast window, observed operational and regional context, and forecast-time coordinates. It produces time-varying coefficients over a small shared latent feature basis, yielding a low-rank correction to the baseline queries. The correction is initialized to zero. Training uses future power as supervision; inference uses only information available at the forecast origin. The diagram illustrates a deterministic predictive representation, rather than a reconstruction of unobserved high-frequency weather.

**中文。** 历史—气象联合查询校准框架。（a）小时级气象预报经过线性编码与时间插值，形成 15 min 解码查询基底；历史编码器提供实测功率记忆，解码器预测相对于起点实测功率的未来变化。（b）新增校准支路联合读取完整近期功率轨迹、小时预报窗口内的风速变化、运行与区域观测条件以及时效坐标，通过小规模共享潜在特征基底生成随预测时刻变化的低秩查询修正。修正零初始化。训练以未来功率为监督，推理仅使用预测起点可获得的信息。该图表达确定性预测表示校准，不宣称恢复了未观测的亚小时气象真值。

## Figure interpretation

- Blue: forecast weather and interpolation baseline.
- Teal: observed power history and the forecast-origin power anchor.
- Amber: the additional joint-conditioning and low-rank query correction branch.
- Q0 is the interpolated weather query sequence; M is historical memory; ΔQ is the additional query correction.
- A varies over forecast steps; B spans latent feature directions. The factorization is not an explicit temporal matching matrix.
- Observed context is shown as a conceptual grouping. Current power and headroom are not claimed to be members of the separate seven-dimensional plateau/variability feature block.
- The figure contains no claim that operating states have been causally identified, that hard output bounds are enforced, or that all ablations have passed.
