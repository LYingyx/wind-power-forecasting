# H-FULL 具体结构图（v21）

这是原有 [v20 概念示意图](../framework_hfull_layout_v20_20261117/framework_final.png) 的补充，不替换概念图。视觉沿用 v18 的细线、白底、低饱和配色，布局按当前 H-FULL 实现重新组织。

| 文件 | 内容 |
|---|---|
| [implementation_main.png](implementation_main.png) / [PDF](implementation_main.pdf) | 完整前向结构；展开 H-FULL 的轨迹编码、条件拼接、系数网络与低秩投影 |
| [implementation_modules.png](implementation_modules.png) / [PDF](implementation_modules.pdf) | 上下文五路投影、neutral 适配器、NeighborReadout 的 Q/K/V 和输出投影 |
| [implementation_complete.pdf](implementation_complete.pdf) | 两页合并 PDF，便于整体查看 |
| [ARCHITECTURE_CN.md](ARCHITECTURE_CN.md) | 完整层结构表、特征定义、中文和英文图注、代码对应 |
| [ARCHITECTURE_CHECK.json](ARCHITECTURE_CHECK.json) | 实际模型 CPU 前向的维度、激活函数、零初始化核对记录 |
| [model_modules.txt](model_modules.txt) | 实际实例的模块列表 |
| [figure.tex](figure.tex) | LaTeX 插图片段 |

图对应 `daily_history_refinement_20261116_v7` 的 W0 H-FULL，d=64，Transformer 均为 2 层、4 头、FFN=128、pre-LN、ReLU、dropout=0.05。标准 Transformer 保持模块框；自定义编码、投影和融合结构明确展开。

三个需区分的位置：E2L 输出 Z₀；加性校准 Z₀+ΔZ；经过 alignment 并叠加原有上下文及适配器后，得到真正送入 decoder 的 Q。概念图中的 ΔQ 是查询校准的统称，具体结构图用 ΔZ 明确实际加入位置。

两张图由 `codexzh-image` 技能调用图像模型生成，图中文字、连接和维度经过人工逐项核对；代码只做 CPU 结构核对及无损 PDF 封装。PDF 内嵌原始 PNG，**不是可编辑矢量图**。生成提示词、日志和来源记录保存在当前目录，没有重画或覆盖原有概念图，也没有改动模型训练代码。
