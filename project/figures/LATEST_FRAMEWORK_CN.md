# 当前 H-FULL 框架图与具体结构图

2026-11-18：论文正文当前首选为 **v27 英文总框架图（用户指定配色，梯形低秩修正，输出保持右上）**。本版以用户指定的 v23 图片为配色依据，用真实上下文与场站身份支路填充右下区域。此前版本保留供追溯。后续总图遵循[固定表达要求](FRAMEWORK_FIGURE_GUIDELINES_CN.md)。

## 英文论文总框架图（v27，当前主图）

- [英文 PNG](framework_paper_v27_20261118/framework_final.png) / [PDF](framework_paper_v27_20261118/framework_final.pdf)
- [英文图注及科学命名](framework_paper_v27_20261118/CAPTION_AND_MAPPING.md)
- [中文说明](framework_paper_v27_20261118/README_CN.md)
- [模型调用与视觉核对记录](framework_paper_v27_20261118/provenance.json)

沿用粉红、浅蓝与青绿色。左下以Condition projection、Low-dimensional features和Shared linear projection表达条件化低秩表示修正。右上保留横向的解码器、输出头和功率变化输出；右下安排Farm ID → Farm-specific embedding → Shared site / time projections，与区域和特征分支共同构建C。固定站点属性和时间直接进入共享投影，不经过身份查表。由当前配置接口的`gpt-image-2.6-sunburst`生成与修订，未用程序补画。

## 英文论文总框架图（v26，留存）

- [英文 PNG](framework_paper_v26_20261118/framework_final.png) / [PDF](framework_paper_v26_20261118/framework_final.pdf)
- [英文图注、科学命名与代码对应](framework_paper_v26_20261118/CAPTION_AND_MAPPING.md)
- [中文说明](framework_paper_v26_20261118/README_CN.md)

去掉张量形状和层宽，将条件修正支路按实际实现命名为Conditional low-rank refinement。收缩与展开梯形分别表示Condition projection和Shared linear projection，中间只称Low-dimensional features。右侧解码器、输出头和功率变化采用纵向排列，减少右下空白。由当前接口最新可用GPT Image系列中的`gpt-image-2.6-sunburst`生成与修订。

## 英文论文总框架图（v25，运算细节留存）

- [英文 PNG](framework_paper_v25_20261118/framework_final.png) / [PDF](framework_paper_v25_20261118/framework_final.pdf)
- [英文图注、低秩公式及代码对应](framework_paper_v25_20261118/CAPTION_AND_MAPPING.md)
- [中文说明](framework_paper_v25_20261118/README_CN.md)

左下角明确展示73→32→2系数网络、0.5 tanh、共享2→64无偏置基底投影，以及24×2乘2×64得到24×64修正矩阵的分解。系数输出层零初始化，基底与主干共同训练；条件化低秩残差作用于表示，不是标准LoRA权重更新。右侧保留全部共享关系和独立场站身份向量。图由`gpt-image-2.6-sunburst`生成和修订，未用程序绘图。

## 英文论文总框架图（v24，留存）

- [英文 PNG](framework_paper_v24_20261118/framework_final.png) / [PDF](framework_paper_v24_20261118/framework_final.pdf)
- [英文图注、参数共享表及代码对应](framework_paper_v24_20261118/CAPTION_AND_MAPPING.md)
- [中文说明](framework_paper_v24_20261118/README_CN.md) / [共享方式核对](framework_paper_v24_20261118/SHARING_AUDIT.json)

明确55风场联合训练、所有处理网络共享权重、每站一条8维身份向量；琥珀色标识风场专属可学习向量。固定场站属性及时间与身份向量分别输入共享投影。将Alignment改为Query projection，将上下文改为Multi-source context，避免暗示局地气象重建或独立单站网络。图由当前接口可用的`gpt-image-2.6-sunburst`生成和修订，PDF仅无损嵌入原图。

## 英文论文总框架图（v23，留存）

- [英文 PNG](framework_paper_v23_20261118/framework_final.png) / [PDF](framework_paper_v23_20261118/framework_final.pdf)
- [英文图注及模块对应](framework_paper_v23_20261118/CAPTION_AND_MAPPING.md)
- [生成与版本说明](framework_paper_v23_20261118/README_CN.md)

三面板分别为总体架构、跨尺度表示、状态条件功率响应。减少讲解文字与逐层参数，用简洁英文标签、主要运算和成对虚线组织论文总图。原画与修订由 `gpt-image-2.6-sunburst` 生成；PDF仅无损嵌入原图。

## 两个贡献点中文解释图（v22，留存）

- [最终 PNG](framework_two_contributions_v22_20261117/framework_final.png)：上方总体骨干，下方两个详细设计，每个设计以两条虚线对应其骨干模块。
- [设计解释、图注与代码对应](framework_two_contributions_v22_20261117/DESIGN_AND_CAPTION_CN.md)
- [版本与生成方式](framework_two_contributions_v22_20261117/README_CN.md)

设计①为历史—天气联合的跨尺度表示；设计②为基于运行状态代理的场站功率响应。图形、中文标签与连线均通过 `gpt-image-2.6-sunburst` 生成及编辑，没有程序绘图或文字覆盖。

## 具体实现结构图（v21，新增）

- [主结构 PNG](hfull_implementation_v21_20261117/implementation_main.png) / [PDF](hfull_implementation_v21_20261117/implementation_main.pdf)：历史编码器、E2L、H-FULL、对齐投影、解码器、输出头与实际张量维度。
- [自定义模块 PNG](hfull_implementation_v21_20261117/implementation_modules.png) / [PDF](hfull_implementation_v21_20261117/implementation_modules.pdf)：上下文投影、neutral 适配器、NeighborReadout。
- [两页合并 PDF](hfull_implementation_v21_20261117/implementation_complete.pdf)
- [层结构表、图注与代码对应](hfull_implementation_v21_20261117/ARCHITECTURE_CN.md)
- [CPU 前向结构核对](hfull_implementation_v21_20261117/ARCHITECTURE_CHECK.json)

## 概念示意图（v20，保留）

2026-11-17 v20：按实际 H-FULL 结构重新布局。v18 只提供视觉风格；左侧三路输入、中央联合校准、右侧解码预测，上方记忆通道与下方天气基底分开，P0 靠近输出端。

- [PNG](framework_hfull_layout_v20_20261117/framework_final.png)
- [论文 PDF](framework_hfull_layout_v20_20261117/framework_final.pdf)
- [图注及代码对应](framework_hfull_layout_v20_20261117/caption_and_mapping_CN.md)
- [版本说明](framework_hfull_layout_v20_20261117/README_CN.md)
