# H-FULL 统一框架图 · v19

2026-11-17。按用户新的统一科学问题更新整套框架，视觉参考为 `/home/liying/codex/output/imagegen/framework_research_v18/framework_research_v18_final.png`。

## 推荐文件

- [最终 PNG](framework_final.png)：图像模型生成和编辑的完整框架。
- [论文 PDF](framework_final.pdf)：将相同 PNG 嵌入独立页面，属于栅格内容 PDF。
- [中英文图注、科学问题与代码对应](caption_and_mapping_CN.md)。
- [LaTeX 插图片段](figure.tex)。
- [生成记录与校验值](provenance.json)。

## 与 side 中上一张图的区别

上一张 `overall_framework_v18style_20261117/framework_concept_labels.png` 确实参照 v18 生成，记录中的 reference_image 指向用户给定的 v18 文件。但其完整历史两路、全窗口气象到联合条件、状态条件与解码前相加的关系不够明确。

本次保留白底、细线、序列小图、气象缩略图、中央浅玫瑰分组和上/下旁路的视觉组织，更新为：

1. 本站历史分别进入小型 Conv1D 轨迹编码器与原历史编码器，后者继续提供完整 memory。
2. 轨迹特征、全 8 节点气象变化和运行状态在同一联合条件模块中汇合。
3. 低秩残差 ΔQ 在进入解码器前显式与天气基底 Q0 相加。
4. 解码器预测功率变化，经过第二个加法节点加回当前功率 P0。
5. 当前功率锚点、天气基底、历史记忆三条旁路保持可追踪。

图表达当前架构及其研究意图；贡献是否成立仍由相应对照实验判断。尤其不能把确定性的 H-FULL 画成流匹配生成式超分辨率，或把当前功率锚点画成已消除预报初值误差的物理校准器。

## 生成方式

使用 codexzh-image 技能脚本进行图像生成/编辑，请求模型为 `gpt-image-2.6-sunburst`、quality=high。输入包括用户指定的原 v18 风格图与 side 最新尝试；后续仅对本轮输出做图像模型编辑。请求的模型名不代表对服务端内部路由的验证。

原始 prompt 和每轮输出均保留。`framework_draft.png` 未完成结构更新，不能用作论文最终图；`framework_structure.png`、`framework_refined.png` 为中间检查版本。最终推荐文件以页首链接为准。没有用代码重绘或覆盖图中文字、箭头及模块。
