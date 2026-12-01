# Framework with an explicit conditioned low-rank residual

## English caption

**Shared framework for ultra-short-term wind power forecasting.** (a) A model jointly trained across 55 wind farms combines power observations and hourly weather forecasts to predict future power changes. (b) Cross-scale representation construction preserves an interpolated affine weather representation and adds a conditioned low-rank feature residual. Historical trajectory features, an operating-state summary, weather-window descriptors, and target-time coordinates form a 73-dimensional input for each future step. A two-layer coefficient network produces two bounded coefficients, which a shared, bias-free basis projection maps to a 64-dimensional feature correction. Across 24 targets, the correction is factorized as \(\Delta Z=aU^\top\), with rank at most two. Zero initialization of the coefficient output layer makes the initial correction zero. (c) Query projection, a weather–time adapter, and multi-source context construct decoder queries; a separate history encoder provides memory for predicting power changes. All processing weights and the low-rank basis are shared across farms, while each farm has an eight-dimensional identity embedding. Solid arrows indicate data flow, paired dashed lines indicate detailed module views, and amber identifies the farm-specific embedding.

## What the low-rank operation actually does

This is **conditioned low-rank feature refinement**, not standard LoRA weight adaptation. It does not replace a weather-encoder weight matrix \(W\) with \(W+BA\), nor does it pass the 64-dimensional base representation through a low-rank down/up adapter. It predicts a feature correction from separate historical, state, weather-window, and time conditions.

Let \(b\) index samples and \(k\) future target times. The implementation computes

\[
x_{b,k}=[h_b;c_b;s_b;t_{b,k}]\in\mathbb R^{73},
\]

\[
a_{b,k}=0.5\tanh\!\left(W_2\operatorname{GELU}(W_1x_{b,k}+b_1)+b_2\right)\in\mathbb R^2,
\]

\[
\Delta z_{b,k}=U a_{b,k}\in\mathbb R^{64},\qquad
Z_b=Z_{0,b}+\Delta Z_b.
\]

Here \(W_1\) maps 73→32, \(W_2\) maps 32→2, and \(U\in\mathbb R^{64\times2}\) is a learned bias-free basis. The two columns of \(U\) are two shared latent directions; their mixing coefficients vary with the input sample and target time. They are not predefined physical patterns.

For one sample, stacking all future times gives

\[
\underbrace{\Delta Z_b}_{24\times64}=
\underbrace{a_b}_{24\times2}
\underbrace{U^\top}_{2\times64},\quad
\operatorname{rank}(\Delta Z_b)\le2.
\]

The rank bound applies to the additive correction. It does **not** constrain the full corrected representation \(Z_b\) to rank two. The coefficient bound is ±0.5; it is not a bound on each entry of \(\Delta Z\), because the basis is learned.

## Inputs, initialization, and training

| Operation | Actual implementation |
|---|---|
| Historical trajectory | Three channels: power relative to current output, adjacent changes, and historical time coordinate; Conv1D 3→16→16 with GELU, then flatten and Linear 384→16 with GELU. Produces \(h\in\mathbb R^{16}\). |
| State summary | \(c\in\mathbb R^{17}\), using current power, remaining capacity, recent changes, operating-state proxies, and selected regional summaries. |
| Weather window | \(s\in\mathbb R^{38}\): 30 wind-speed-change descriptors across two levels, plus eight hourly-node time offsets. |
| Target time | Two coordinates: normalized lead time and within-hour phase. |
| Concatenation | 16+17+38=71 shared window features, repeated over 24 targets and concatenated with two target-time coordinates to form 73 features per target. Inputs are concatenated, not summed. |
| Coefficient network | Linear 73→32 → GELU → Linear 32→2 → 0.5 tanh. |
| Basis projection | Linear 2→64 with `bias=False`. Shared over samples, target times, and farms. |
| Initialization | Only the final coefficient layer's weight and bias are zero-initialized. The basis uses its default nonzero random initialization. Initially \(a=0\), \(\Delta Z=0\), and \(Z=Z_0\). |
| Parameter updates | The coefficient network, basis, and backbone are jointly optimized by the prediction loss. Input-dependent coefficients change on each forward pass; this is not a per-farm or online parameter-update procedure. |

Batch shapes are \(a:[B,24,2]\), \(U:[64,2]\), and \(\Delta Z:[B,24,64]\). The figure omits the batch axis to retain paper-level readability.

## Code correspondence

Source: `project/runs/daily_history_refinement_20261116_v7/code/model.py`.

- `HistoryRefinement.__init__`: trajectory encoder, 73→32→2 coefficient network, 2→64 bias-free basis, and coefficient-output zero initialization.
- `HistoryRefinement.forward`: condition concatenation, per-target time features, 0.5 tanh coefficient bounding, and basis projection.
- `SharedModel.window_features`: wind-speed changes and node-time descriptors.
- `SharedModel.modified_weather`: affine weather base plus the generated feature residual.

Parameter sharing and the distinction between predictive/query features and local meteorology are unchanged from [v24's detailed mapping](../framework_paper_v24_20261118/CAPTION_AND_MAPPING.md). There is no explicit local-weather reconstruction space, no hard capacity clipping, and no separate farm-specific decoder.
