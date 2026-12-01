# 与神经 SDE 路线相关的文献调研（风电 / 相近能源领域）

调研日期：2026-11-25
范围：风电功率预测为主，最多放宽到光伏、辐照度等相近能源领域。约 20 轮检索，逐条核对了摘要，并排除了本地已有的文献。

## 结论

- 在风电领域，**用神经网络学 SDE 的漂移和扩散、以 NWP 驱动、做日前功率预测**的工作，目前没有检到。
- 已有工作基本分三类：
  1. **经典参数化 SDE**：DTU 的 Iversen / Møller 一系；KAUST 的 Caballero / Tempone 一系。
  2. **神经 ODE / CDE**：多数是超短期，且是确定性的。
  3. **零星的神经 SDE**：只做超短期或周尺度，不用 NWP。
- 我们的定位：NWP（Pangu）驱动的神经 CDE-SDE，在原始功率空间建模。确定性部分分为天气驱动和自主演化，随机部分分为短时扰动和长时扰动。53 个风场联合训练，做日前预测。这个组合在上述文献中没有先例。

## 一、本地尚未下载、建议下载（按相关度）

| # | 标题 | 作者 / 出处 | 内容（据摘要） | 与本工作的关系 |
|---|---|---|---|---|
| 1 | Wind Energy Production in Italy: A Forecasting Approach Based on Fractional Brownian Motion and Generative Adversarial Networks | Di Persio, Fraccarolo, Veronese, *Mathematics* 12(13):2105, 2024. doi:10.3390/math12132105 | 把风电出力建模为 SDE 的解，用 GAN 学路径分布（一种神经 SDE）。驱动噪声可换成分数布朗运动（Hurst 指数从数据估计），用来刻画长记忆。数据为意大利南部电力区 7 年，提前一周预测。 | 用长记忆噪声刻画持续偏差，可以和我们的长时扰动（OU 型慢变量）对照。 |
| 2 | Day-Ahead Probabilistic Forecast of Solar Irradiance: A Stochastic Differential Equation Approach | Badosa, Gobet, Grangereau, Kim, Springer 会议论文集 2018（FRM-RE 2017 workshop, Paris）；HAL: hal-01625651 | 以 D−1 日发布的 AROME NWP 作为 SDE 参数的输入，把确定性预报转成日前概率预报。 | 设定几乎同构：NWP 驱动的 SDE、D−1 起报、做日前预测，只是对象为辐照度。 |
| 3 | Probabilistic forecasts of solar irradiance using stochastic differential equations | Iversen, Morales, Møller, Madsen, *Environmetrics* 2014（arXiv:1310.6904） | 用 SDE 同时刻画点预测误差的时间相依和预测分布，最终模型的状态空间有界且随时间变化。 | Iversen 2017 风电那篇的前身，有界状态依赖扩散的论证更完整。 |
| 4 | A Day-Ahead Solar Irradiance Forecasting Method Based on Neural SDEs with SAGAN and Self-Attention Neural CDEs Under Weather Prediction | Guo, Duan, Qi, Sun, Forrest, SSRN 预印本 4923777 | 用神经 SDE 加自注意力 GAN（NSDE-SAGAN）生成日前辐照度；用自注意力神经 CDE 以 5 分钟间隔识别实时天气类型。 | 能源领域唯一同时用到神经 SDE 和神经 CDE 的工作。**注意**：只是预印本，摘要页拒绝抓取，内容来自检索摘录，引用前需核实。 |
| 5 | Spatio-Temporal Forecasting by Coupled Stochastic Differential Equations: Applications to Solar Power | Iversen, Juhl, Møller, Kleissl, Madsen, Morales, arXiv:1706.04394 | 先建局部 SDE，再耦合成全局动力学；对 70 个逆变器的 24 个提前期做联合时空预测。 | 相关度较低，只在讨论多场站联合建模时可以引用。 |
| 6（可选） | Inference and Sensitivity in Stochastic Wind Power Forecast Models | Elkantassi, Kalligiannaki, Tempone, UNCECOMP 2017 | 风电预测误差的参数化 SDE，用近似最大似然拟合，比较多种随时间变化的均值回复率形式（线性、指数、有理、幂）。 | Caballero 2021 的前作。只找到报告页和学位论文页，没有看到正式摘要。 |

## 二、检到且本地已有，确认相关

| 标题（简） | 本地文件 | 要点 |
|---|---|---|
| Xu et al. 2025, TPWRS, Nonparametric SDEs for Ultra-Short-Term Probabilistic WPF | `method_docs/intro/04_...`；`paper/Nonparametric_Stochastic_...pdf` | 用深度网络加改进的高斯过程回归推断漂移和扩散，做超短期预测，不用 NWP。 |
| Li et al. 2025, EPSR, bidirectional neural CDE | `intro/05_...`；`paper/sde/1-s2.0-S0378779625000720` | 神经 CDE 首次用于风电，超短期，确定性。 |
| Hybrid SDE-Neural Networks for Interpretable Wind Power Prediction Using SCADA Data, *Electricity* 2025 | `paper/sde/electricity-06-00048-v3.pdf` | 用神经网络学漂移和扩散，输入为 SCADA 数据。 |
| Attention-assisted ODE Networks for Short-term Probabilistic Wind Power Predictions, *Applied Energy* 324, 2022 | `paper/sde/1-s2.0-S0306261922010716-main.pdf` | LSTM 加注意力 ODE，可输出比数据采样更高分辨率的概率预测。 |
| Caballero et al. 2021, *Stat. Comput.*, derivative-tracking SDE | `intro/03_...` | 预测误差的 Jacobi 型 SDE，均值回复率随时间变化，带导数跟踪项。 |
| Ben Chaabane, Kebaier, Scavino, Tempone 2025, *Stat. Comput.* 35:163, constrained SDE for solar PV | `paper/s11222-025-10698-4.pdf` | 有随时间变化的上界约束的 Jacobi 型 SDE，用于光伏。 |
| Møller et al. 2016 J. Forecasting；Iversen 2016 IJF；Iversen 2017 Wind Energy | `intro/01, 02, 09` | 经典的 logistic / 动态功率曲线 SDE。 |
| Di Persio & Ghadiri 2026, Weibull-stationary SDE | `intro/10_...` | 一个月尺度，SCADA 数据，用卡尔曼滤波估计 Weibull 参数。 |

## 三、看过但排除

- **SDECast（arXiv:2610.03313）**：气象场的神经 SDE，对象不是能源。
- **Lévy 驱动的神经 SDE**：用于汇率、电价，对象不是风电。
- **ODE-EMAformer**：只在综述中出现，查不到原文。
- **Fourier Geometric Wind Power Forecasting with NWP（arXiv:2607.17095）**：FNO 架构，没有 SDE。
- **GAN、扩散类的风电场景生成**：与 SDE 路线无关；扩散基线已有 CLDM、残差扩散等。

## 链接

- Di Persio 2024: https://iris.univr.it/retrieve/b36db6de-2822-409d-8ddd-333e0e3c12be/mathematics-12-02105.pdf
- Badosa 2018: https://hal.archives-ouvertes.fr/hal-01625651/file/SolarForecastSDE-vfinal.pdf
- Iversen 2014: https://onlinelibrary.wiley.com/doi/10.1002/env.2267 ；https://arxiv.org/abs/1310.6904
- Guo (SSRN): https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4923777
- Iversen coupled SDE: https://arxiv.org/abs/1706.04394
- Elkantassi: https://cemse.kaust.edu.sa/stochnum/node/20867
- Ben Chaabane: https://arxiv.org/abs/2302.13133
- AODEN: https://scholars.cityu.edu.hk/en/publications/the-attention-assisted-ordinary-differential-equation-networks-fo/
- Xu 2025: https://ieeexplore.ieee.org/document/10753056/
- Hybrid SDE-NN: https://doi.org/10.3390/electricity6030048
- SDECast: https://arxiv.org/abs/2610.03313
