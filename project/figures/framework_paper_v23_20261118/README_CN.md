# 英文论文总框架图（v23）

本版面向论文正文的总框架展示，替代 v22 的中文讲解式图作为当前主图。

- [最终英文 PNG](framework_final.png)
- [PDF](framework_final.pdf)
- [英文图注与结构对应](CAPTION_AND_MAPPING.md)
- [完整生成提示词](prompt_v1.txt)
- [结构修订提示词](edit_v2.txt)

图由三个面板组成：

1. **Overall architecture**：展示观测与预报输入、两个主要设计、功率变化和最终预测。
2. **Cross-scale representation**：展示仿射天气基底与历史—状态—天气联合条件下的低秩修正。
3. **State-conditioned power response**：展示历史记忆、天气适配、多源状态上下文与功率解码。

两个展开框以成对虚线对应总体骨干中的模块。仅保留解释方法所需的短标签、主要运算和一个低秩公式；逐层宽度及张量维度留在 [v21实现说明](../hfull_implementation_v21_20261117/ARCHITECTURE_CN.md)。

原始画面与修订均由 `gpt-image-2.6-sunburst` 图像模型生成。v18 仅作为视觉参考，没有沿用其冻结预测器或参考轨迹结构。没有通过程序绘制、补字、连线或拼接图形。PDF仅无损嵌入原图，并验证像素一致，不是可编辑矢量图。
