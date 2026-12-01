# 当前英文稿：润色前应处理的事实与论证问题

当前英文全文为 `manuscripts/en/main.tex` 的原样快照。它比先前阅读分支更晚；我们没有在本次发布中替作者改写正文。以下是代码/证据核查发现，供Gemini修改时使用，不能忽略它们而直接润色旧说法。定位用唯一短语，行号可能随编辑变化。

| 当前稿定位/说法 | 建议与依据 |
|---|---|
| “Trajectories can be evaluated at arbitrary times because the SDE is integrated on a time grid that contains every query time” | 当前simulate固定96个输出/5min子步，天气变化率来自15min节点差分；没有通用query-time接口。区分数学形式的潜在扩展与已实现/验证能力。方法数值段写明实际近似，摘要不将任意查询作为已验证贡献。 |
| “a single white-noise diffusion provides only one time scale” | 一般非线性/多维SDE不受此限制。单指数性质应限定到特定线性回复模型。CAR是显式建模选择，非由所有单扩散不足必然推出。 |
| “which prevents either of them from absorbing the variability that the other is intended to represent” | 两阶段初始化不保证成分可辨识，第二阶段会联合更新。改为提供不同训练信号/有助初始化，不写严格分解或物理归因。 |
| “the drift and diffusion networks ... two hidden layers of 64 units”及实现表 | CDEHead.F/a两层64，b一层64。修正表格，参数量及GPU耗时若无核查记录宜谨慎表述。 |
| “on the evaluation period ... best value of every score among all listed models” | 55场平均、当前列出copula等主表范围内点估计成立；不可扩展为每省、每场或包含新增dropout的所有指标最优。补充采样与dropout附录。 |
| Table scale/caption “averaged over farms and over the development and evaluation periods” | pool20c/nb的avg4实际是四个省×期相对差等权，不是55场同权合并。表注明确，不能悄悄换汇总方法却沿用数值。 |
| Fig lead/caption “averaged over all 55 farms” | fig_data_pooled的lead按有效观测计数加权。解释为跨有效观测的时效汇总，或另行一致重算后再改图。 |
| “the state-dependent shape is retained for its boundedness” | delta>0时形状因子不能保证有界；投影和输出clip才保证数值有界。内部上界还对应1.05C而非C。 |
| 高功率偏窄“because errors caused by curtailment and outages ...” | 这是解释假设，当前还有停机/限电QC，不能说已定量识别该原因。用“可能”并承认其他成因。 |
| 对copula/生成模型统一声称不能锚定初值、不随条件变化、不满足边界 | 限定到本研究采用的具体对照实现。相关方法可以有条件依赖、截断或初值约束；不要泛化整个方法类。 |
| 稿件中未保留完整MC dropout和50/100/200结果 | evidence/probability_audit/中核查已完成；不能因正文暂缺而当成未做，也不能只报告其中有利结果。 |
| 稿件称“independent period” | 正文已说明2024偶/奇交错且旧项目用过2024。摘要用指定评价月份或清楚限定，避免全局未见/未来跨年盲测暗示。 |

## 本轮核查还更新了两个旧说法

早期文档写迁移仅7/10种子；当前 `cf_summary.json.seeds` 已为0–9共10个。该补充实验按既定写作范围仍不进入主论文，但不能继续报告“未完成7/10”。

早期“所有模型均为200成员”只适用于奇数月主表及该次概率核查；开发期及合并组件实验还有50成员，不能把简写扩展到整个研究。

## 文风与交付重点

让题目/摘要先说轨迹与持续不确定性，方法逐步引入变量，不把V/X说成未定义的中间符号。正文减少审计式提醒，把协议与适用边界集中到数据/讨论，保留关键限定即可。图展示完整流程，WODE继承关系放正文引用。

参考文献 `refs.bib` 的 VERIFY/WODE待补条目必须核实，不能因为存在citation key就认定元数据正确。作者、单位、基金待作者提供。当前PDF是现有本地编译输出的快照，本次没有重新编译或与在线稿同步；若在线稿更新更晚，先合并再改。

本次只组织证据与发布，不更换模型、不重选结果、不新增训练。Gemini若发现必须新增实验才能成立的句子，应删减/降格或列为后续建议，不能编造实验补齐故事。
