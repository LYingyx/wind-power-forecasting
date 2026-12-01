# 两个贡献点展开式框架图（v22）

按最新讨论，将两个设计依次组织为：

1. **历史—天气联合的跨尺度表示**：针对小时预报对亚小时演变描述不足的问题，构建面向未来15分钟功率变化的内部表示。
2. **基于运行状态代理的场站功率响应**：针对格点天气变化与场站实际功率响应的差异，结合历史记忆与多源上下文预测未来出力变化。

上方为从左到右的总体骨干，下方为两个设计的具体结构；每个简略模块通过两条虚线连接对应展开框。实线表示实际数据流，虚线不表示计算路径。图中使用中文功能名。

- [最终框架图 PNG](framework_final.png)
- [设计解释、图注与代码对应](DESIGN_AND_CAPTION_CN.md)
- [完整绘图提示词](prompt_v1.txt)
- [连线修正提示词](edit_v2.txt)
- [局部输出箭头修正提示词](edit_v3.txt)
- [模型选择记录](MODEL_SELECTION.json)

使用 [codexzh-image 技能](/home/liying/.codex/skills/codexzh-image/SKILL.md) 调用 `gpt-image-2.6-sunburst` 生成和修订。该系列是生成时当前接口 `/models` 列表中的最新 GPT Image 系列。绘图、文字和连线均由图像模型生成，没有使用程序绘图、补字、拼图或放大重采样。实际返回的原图为1536×1024；请求的3072×2048未被接口按该尺寸返回。

保留旧版：

- [v20概念图](../framework_hfull_layout_v20_20261117/framework_final.png)
- [v21具体实现图](../hfull_implementation_v21_20261117/implementation_main.png)
- [v21自定义模块详图](../hfull_implementation_v21_20261117/implementation_modules.png)

当前 v22 侧重说明两个设计的功能边界及其在总体架构中的位置；需要逐层参数、bias、初始化和所有特征定义时，可查阅 v21 的完整结构说明。
