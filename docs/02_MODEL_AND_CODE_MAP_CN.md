# 模型结构、输入输出与代码地图

## 最终模型身份

主模型 `J_SW_cdea_car`，常见结果名后缀 `_nt`。当前协议采用 `JNT=1`、`JESI=1`；`JNT` 将显式时效/钟点从天气路径中移走，`JESI` 使用训练年份留出周进行早停和基线残差拟合。它按省共享参数，无主表逐场微调。

`J_SW_cdeaU` 是慢随机强迫加在漂移上的OU对照，`J_SW_cdeaU_car` 同时含U与CAR，是另一个变体；**最终模型没有U**。类名 WODE 和其返回的均值路径不等于最终模型“确定性预测 + 末端噪声”：`head_feats` 对最终模型将均值路径置零，只使用天气路径、天气变化率和历史上下文。

## 模块接口

| 模块 | 输入 | 输出 | 作用 |
|---|---|---|---|
| 天气编码 | 当时可用的25个逐小时预报节点（覆盖0–24h）、场站身份及季节条件 | 32维天气节点、天气摘要 | 双向LSTM + 映射；双向读取未来预报不等于读取未来观测 |
| 连续天气表征 | 天气节点和摘要 | H(t)，实际计算路径为97个15min节点 | Hermite基线 + 节点间门控残差ODE，继承WODE；不是实测天气重建 |
| 本站功率历史编码 | 前24h、96个15min功率值 | 32维c | LSTM，平均/末状态拼接投影 |
| 实测初值通路 | 最新功率P(t0)/C | w(0)=P(t0)/(1.05C) | 所有成员同一起点 |
| F网络 | w、规范化H、c | 32维天气响应向量 | 与天气变化率内积形成天气强迫 |
| a网络 | w、H、c、lead/24、钟点sin/cos | 标量自主漂移 | 容许固定编码天气下的演化，不强制物理平衡或回复律 |
| b网络 | w、H、c | 正标量扩散幅度 | 与边界形状相乘调节局部随机创新 |
| CAR慢偏移 | 独立布朗噪声B、正参数lambda_V/gamma_V/kappa，零初值 | V(t)与平滑后的X(t) | V提供相关强迫，X提供持续功率水平偏移；不读取区域功率 |
| 功率合成 | w、X | 有界功率过程u | 状态相关缩放 + clip；不是额外学习的解码器 |
| 轨迹采样 | 模型参数、条件/初值、独立W/B噪声路径 | M×96条目组成的样本集合 | 5min投影Euler–Maruyama；评价M=200 |

天气通道及代理特征的实际拼装见 `proto_data2.py`/`swode_joint.py`，不要套用旧缓存的“14通道、8个未来节点”。场站身份通过天气编码进入模型，不是区域邻站观测。

## 方程与变量

```text
dw = [F(w,H,c) · Hdot + a(w,H,c,tau,hour)] dt
     + b(w,H,c) sqrt(w(1-w)+delta) dW
dV = -lambda_V V dt + gamma_V dB
dX = kappa (V-X) dt
u  = clip(w + 2 sqrt(w(1-w)+delta) X, 0, 1)
w(0)=P(t0)/(1.05 C), V(0)=X(0)=0, delta=0.01
reported power P/C = 1.05 u
```

W与B独立，gamma_V是参数名，**没有额外乘V**。X没有反馈到w。w本身已是随机状态，而非确定性中心曲线。慢过程零初值后逐渐建立方差；正参数有平稳极限，不意味着从t0就平稳。Var∞(X)=gamma_V² kappa/[2 lambda_V(lambda_V+kappa)]。sqrt项在边界不为零，投影/截断保证数值有界，不能仅凭sqrt项证明有界SDE。

## 实现与概念的对应

`swode2.py::WODE.forward` 返回 m[B,97] 与 H[B,97,32]，历史上下文存在 `_cy`。主模型不使用m预测功率；`swode_joint.py::head_feats` 拼接 `[H,dHt(H),c]`，送入 `CDEHead`。`dHt` 是15min节点的前向差分，末点复用末次差分，除以0.25h。`simulate` 在5min子步对这些特征线性插值，并非每子步重新求解析H导数。

`CDEHead.F` 和a有两层64维隐藏层；b只有一层64维隐藏层。主状态经每个5min步clip到[0,1]。CAR子步先用旧V更新X，再更新V；输出端在15min时刻合成并clip，最后乘1.05。Python局部变量u承载论文w，不能只看变量名误判状态含义。

目前接口固定输出96个15min点。连续时间数学形式可扩展到其他查询网格，但未实现/验证的任意查询接口与其他分辨率精度不能作为已完成实验。

## 训练

第一阶段以观测15min转移的高斯近似NLL初始化天气编码和局部动力学，慢偏移不进入此损失。第二阶段模拟完整轨迹，优化15min fair CRPS、小时平均fair CRPS与ES/sqrt(96)。第二阶段联合更新参数，因而两阶段设计**不保证**快慢成分统计可辨识或绝不互相补偿。

fair CRPS使用M(M−1)分母；训练模拟M=4，早停评分使用另行配置的集合，评价主表M=200。这三个成员数不可混同。参数和早停细节以 `nll_phase`、`crps_phase` 及实际主模型分支为准，不执行脚本来阅读。

## 关键源文件

| 目标 | 仓库路径与定位 |
|---|---|
| 最终变体、协议开关、共享训练 | `code/sde/swode_joint.py`：ABL、make_abl_head、head_feats、nll_phase、crps_phase及文件末尾主训练分支 |
| 天气/历史编码、漂移/扩散、采样、损失 | `code/sde/swode2.py`：Herm、WODE、CDEHead、simulate、onestep_nll、ens_loss |
| UTC/BJT、数据、QC | `code/sde/proto_data2.py`、`roll_data.py`、`data_quality2.py`及其依赖 |
| 概率/确定性基线 | `code/sde/baselines_joint.py`、`det_joint.py`、`ts_baselines.py` |
| 冻结模型评价 | `code/sde/odd_eval.py` |
| 55场汇总与bootstrap | `code/sde/fig_data_pooled.py`、`pool20.py`、`pool20c.py`、`pool20nb.py` |
| 成员数与dropout检查 | `code/probability_audit/` |

代码是完整原文件，包括对照分支和共享依赖，没有为了讲故事重写。运行需要私有数据、权重和服务器路径；这是证据阅读包，不是下载即可训练的独立软件包。
