# Main framework: conditional low-rank refinement

## English caption

**Framework for ultra-short-term wind power forecasting.** (a) The shared model combines target-farm and regional power observations with hourly weather forecasts to predict future power changes, which are added to the current observed power. (b) Cross-scale representation construction retains an interpolated affine weather representation and applies conditional low-rank refinement. Historical trajectory features, an operating-state summary, weather-window features, and target time are concatenated and projected into a compact feature space. A shared linear projection expands these low-dimensional features into an additive representation correction. (c) Query projection, a weather–time adapter, and multi-source context construct the queries used by a Transformer power decoder. A separate history encoder supplies memory. Network weights are shared across farms; farm-specific identity embeddings enter the shared site/time projections. Solid arrows indicate data flow, paired dashed lines link overview modules to their detailed designs, and amber denotes farm-specific identity embeddings.

## Naming and scientific scope

- **Conditional low-rank refinement / 条件化低秩表示修正** describes the actual operation: an input-conditioned residual is added to an existing predictive representation, and the compact bottleneck followed by a shared linear map constrains the residual's feature subspace.
- **Condition projection / 条件投影** is the small nonlinear network applied to concatenated history, state, weather-window, and target-time features. The narrowing trapezoid depicts its reduction to a compact feature space.
- **Low-dimensional features / 低维特征** is the intermediate representation. No additional physical meaning is assigned to its individual components.
- **Shared linear projection / 共享线性投影** maps the compact features into the residual representation. The widening trapezoid depicts this expansion. Its parameters are shared across prediction times, samples, and farms.

The two trapezoids depict the two projections already present in the implementation. They do not introduce a new encoder–decoder architecture. This is a feature residual, not a LoRA update to a pretrained weight matrix. The original affine representation enters a separate residual-addition path; it is not the input to the condition projection.

No claim is made that this module reconstructs local meteorology or recovers a uniquely identified physical operating state. Its supervision is future power, and its contribution must be established through the corresponding experiments.

## Code mapping

Source: `project/runs/daily_history_refinement_20261116_v7/code/model.py`.

| Figure component | Actual implementation |
|---|---|
| Trajectory encoder | `HistoryRefinement.history` |
| Condition projection | `HistoryRefinement.network`, followed by the bounded activation in `forward` |
| Low-dimensional features | The intermediate output passed to `self.basis(...)` |
| Shared linear projection | `HistoryRefinement.basis`, a learned bias-free linear map |
| Additive correction | `base + self.refiner(...)` in `SharedModel.modified_weather` |

The figure intentionally omits tensor shapes, layer widths, activation catalogs, and matrix-factorization details. Full implementation details remain in the [v25 technical explanation](../framework_paper_v25_20261118/CAPTION_AND_MAPPING.md), while [v24](../framework_paper_v24_20261118/CAPTION_AND_MAPPING.md) records parameter sharing and the precise decoder context paths.

## Layout changes

The main backbone and paired detail callouts are preserved. Panel (b) uses functional trapezoid projections and a visible residual path. Panel (c) uses the right-hand vertical decoder/head/output column to occupy the formerly empty lower-right region, while retaining separate memory and query inputs and the complete multi-source-context connection.
