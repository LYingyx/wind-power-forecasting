# 当前框架图与图注

`figures/framework_v7.png` 是最新独立框架图审阅稿，还未替换论文中的旧结构图。原图由GPT Image生成，旧版保留在本地；本次仅复制现有v7，没有重新绘图。

主线必须是 **输入编码 → 条件随机过程模型 → 轨迹采样 → 多条样本轨迹**。下方面板展开“过程模型定义”，而非把SDE整体叫sampling。模型给出条件规律，采样用独立布朗路径和数值积分实现轨迹；不是先得到一个完整随机数组再从数组抽样。

dW驱动主功率状态w；dB驱动V，V经平滑动力学形成X；w和X形成u。两条噪声通路独立，X不反馈w。图中不能又把dB直接送进最终功率合成，又在详细图里送V而不解释。V是辅助均值回复强迫，X是平滑慢功率偏移，w是随机功率状态。避免“readout”用词，功率合成和trajectory sampling分开。

连续天气路径需要画以呈现完整模型，但来源在正文引用WODE，不作为新贡献。图不需要堆满公式；简洁主流程加模型展开框即可。所有示意曲线仅作结构解释，不能作为真实模型实验输出。

建议图注：

**Framework of weather-conditioned stochastic power forecasting.** Available hourly weather forecasts and recent power observations specify a conditional stochastic model. The power-state SDE is combined with an independent CAR(2) level offset, initialized at zero, to define the output power process. A separate numerical sampling stage realizes an ensemble using independent Brownian paths and projected Euler–Maruyama integration. All members start from the measured power. The expanded panels show the weather representation and the stochastic model; miniature curves are schematic.
