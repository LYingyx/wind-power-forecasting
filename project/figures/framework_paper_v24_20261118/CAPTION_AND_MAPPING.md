# Shared model with farm-specific identity conditioning

## English caption

**Framework for ultra-short-term wind power forecasting with shared network weights and farm-specific identity conditioning.** (a) A single model is jointly trained using samples from 55 wind farms. For each target farm, the model combines its power history, available regional observations, and hourly weather forecasts to predict future power changes, which are added to the current observed power. (b) Cross-scale representation construction adds a low-rank correction, conditioned on the power trajectory, operating-state summary, window-wide wind changes, and target time, to the interpolated affine weather representation. (c) The resulting predictive features are projected into the weather component of the decoder query and combined with a weather–time adapter and multi-source context. A separate history encoder supplies decoder memory. All neural processing modules share their weights across farms. An embedding table supplies an eight-dimensional learned identity vector for each farm; these vectors are optimized jointly with the shared network, without subsequent farm-specific fine-tuning. Solid arrows represent data flow, paired dashed lines link overview modules to their detailed designs, and amber identifies the farm-specific embedding.

## Parameter sharing and conditioning

For target farm i, the computation can be summarized as

\[
\widehat{\mathbf P}_i=P_{i,0}+F_\theta(\mathbf H_i,\mathbf W_i,\mathbf R_i,\mathbf s_i,\mathbf e_i).
\]

Here \(\theta\) denotes the shared network weights, \(\mathbf e_i\in\mathbb R^8\) is the learned farm-identity vector, and \(\mathbf s_i\) summarizes fixed site information and other site-specific covariates. This is an explanatory grouping, not a new implementation interface. A separate jointly trained model is obtained for each experimental random seed.

| Component | Shared or farm-specific? | Implementation |
|---|---|---|
| Affine weather encoder | Shared weights | `backbone.py`: `weather_projection` |
| Trajectory encoder, coefficient network, low-rank basis | Shared weights | `model.py`: `HistoryRefinement.history`, `.network`, `.basis` |
| History encoder | Shared weights; independent of the trajectory encoder | `backbone.py`: `history_projection`, `history_encoder` |
| Query projection | Shared weights | `parent_model.py`: `align_out(align_v(weather))` |
| Weather–time adapter | Shared weights | `backbone.py`: `condition_projection`, `condition_bias`, `transfer_adapter` |
| Site/time and other feature projections | Shared weights | `site_projection`, `context_projection`, `sel`, `regional` |
| Regional attention readout | Shared projection/attention weights | `NeighborReadout.query`, `.key`, `.value`, `.out` |
| Transformer decoder and power head | Shared weights | `decoder`, `head` |
| Farm embedding | One learned 8D row per farm in one 55×8 table | `nn.Embedding(len(static), 8)`; 440 entries in total |
| Static site attributes, elevation, neighbor geometry/masks | Farm-specific fixed data, not independent trainable networks | Registered buffers or preprocessing assets |
| Operating/derived-feature and ring normalization statistics; flat-segment threshold | Farm-specific preprocessing constants | `base_data.py`: `sm`, `ss`, `rm`, `rs`, `flat` |

The weather normalization statistics are global 14-channel arrays. The existence of farm-specific preprocessing constants does not imply fine-tuning or an independent normalization network for each farm.

## Exact identity path

The fixed four-dimensional site attributes are concatenated with the eight-dimensional learned embedding:

\[
\mathrm{site}_i=[\mathrm{static}_i;\mathbf e_i]\in\mathbb R^{12}.
\]

The same site vector enters two **shared** affine projections:

1. `site_projection(site)` maps 12→64, then broadcasts over the 24 targets.
2. `context_projection([time, site, phase])` maps 16→64 for each target.

Both outputs are summed into \(C\). The figure groups these two pathways as **Site / time projections**. The identity vector does not directly enter the low-rank representation constructor, query projection, or neutral weather–time adapter. For the W0 path shown here, it is not directly added to history-encoder memory either.

## Correct names and feature spaces

\[
Z_0=E_{\mathrm{affine}}(\operatorname{lerp}(W)),\quad Z=Z_0+\Delta Z,\quad
w=L_2(L_1(Z)),\quad Q=w+A+C.
\]

- **Predictive features \(Z\)**: learned latent features used for power prediction, already influenced by historical power and operating-state summaries through the correction. They are not reconstructed local meteorological variables.
- **Query projection** replaces **Alignment**: two shared affine maps transform predictive features into the weather component \(w\) of the decoder query. This is neither geographic alignment nor per-farm fine-tuning.
- **Weather–time adapter** replaces **Weather adapter**: in the retained neutral configuration, \(A\) depends on \(w\) and time-derived conditions, without directly reading historical/state summaries.
- **Multi-source context \(C\)** replaces **Operating-state context**: \(C\) sums site/time projections, operating and forecast-derived feature projections, ring statistics, and the neighbor readout. It includes forecast-derived information and is not identical to the 17D state summary \(c\).
- **Operating-state proxies** replaces **Local operation**: these features are inferred from available power observations and do not represent directly measured local weather or labeled operating regimes.

There is no explicit intermediate local-meteorology space or local-weather reconstruction loss. The decoder produces hidden power-prediction features, and the head predicts future power changes.

## Code evidence

All paths below are relative to `project/runs/daily_history_refinement_20261116_v7/code/`:

- `backbone.py:48`: the single embedding table, fixed site attributes, and shared site projection.
- `model.py:7`: the shared trajectory-conditioned representation constructor.
- `parent_model.py:53`: identity lookup and the two site-conditioned projection paths used in decoding.
- `parent_model.py:67`: shared query projection, query sum, decoder, and output head.
- `train.py:57`: one model and one optimizer for a training job.
- `train.py:75`: batches are sampled from the pooled farm/time sample set.
- `base_data.py:29`: all farms are used unless an explicit single-station experiment is requested; the H-FULL manifest does not request a station.

The current cohort contains 55 farms (`assets/COHORT.json`), the static-site array is 55×4, and the five H-FULL jobs use seeds 42–46. There is no second stage of per-farm parameter optimization in this training path. Site-specific observations condition predictions at inference time while the learned parameters stay fixed.
