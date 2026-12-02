# Parameter-reduction experiment results

**Five-width follow-up.** After the runtime extension, all nine deferred width-8 trials completed. The full sweep covered 45 trials and 37.14 minutes of summed timed trial wall time. At 962 parameters, the width-8 shared model had mean error 0.35259, compared with 0.36001 for the equally sized shallow model. Its error increased 1.21% relative to the width-64 shared model (95% paired interval +0.38% to +2.19%). This exploratory comparison used the same held-out cases as the initial four-width study described below. [Full figure and exact values](../output/model-size-performance.html).

All 36 training trials completed on the local Apple M5 Mac. No paid resources were used.

**[Resource amendment](parameter-reduction-amendment.md):** the original plan had 45 trials. Width 8 was deferred before fresh test access because measured GPU overhead would have exceeded the earlier approximate 30-minute preference. The completed grid is widths 64, 32, 16 and 4 (36 trials); the width-8 trials remain Planned, not failed or completed. The validation selection rule, error margin, seeds and fresh test window did not change. The original registration is retained, with the amendment exported beside it.

## Selected result

Validation selected width 32 for the primary S1×4 architecture: 9,830 trainable parameters, 72.94% fewer than its fresh width-64 control. Fresh-test conclusion: **holds**. Relative error degradation +0.70% with exploratory 95% interval [-0.00%, +1.78%].

The prespecified accuracy margin is a 2% relative increase in mean per-case relative L2. The smallest candidate for each architecture was chosen using validation only, then evaluated on fresh official test cases 200–399. Previously reported test cases 0–199 were excluded. All other test comparisons below are exploratory; a favorable test result for an unselected width is not retroactively promoted to the primary result.

## Full width sweep

| Width | Arm | Parameters | Validation L2 | Fresh-test L2 | Relative degradation vs same-arm width 64 [95% interval] | Batch-one ms |
|---:|---|---:|---:|---:|---|---:|
| 64 | U1 | 36,326 | 0.343094 | 0.351475 | -0.00% [-0.00%, -0.00%] | 0.81 |
| 64 | S1x4 | 36,326 | 0.340968 | 0.348380 | -0.00% [-0.00%, -0.00%] | 2.24 |
| 64 | U4 | 117,461 | 0.331618 | 0.340020 | -0.00% [-0.00%, -0.00%] | 2.28 |
| 32 | U1 | 9,830 | 0.342518 | 0.350782 | -0.20% [-0.55%, +0.09%] | 0.86 |
| 32 | S1x4 | 9,830 | 0.343164 | 0.350821 | +0.70% [-0.00%, +1.78%] | 2.20 |
| 32 | U4 | 31,541 | 0.339231 | 0.346644 | +1.95% [-0.01%, +4.27%] | 2.29 |
| 16 | U1 | 2,870 | 0.347535 | 0.355196 | +1.06% [+0.05%, +2.68%] | 1.39 |
| 16 | S1x4 | 2,870 | 0.344173 | 0.352003 | +1.04% [+0.15%, +2.17%] | 2.75 |
| 16 | U4 | 9,125 | 0.344017 | 0.351698 | +3.43% [+1.33%, +5.46%] | 2.74 |
| 4 | U1 | 401 | 0.355054 | 0.361390 | +2.82% [+1.52%, +4.06%] | 0.91 |
| 4 | S1x4 | 401 | 0.350468 | 0.356974 | +2.47% [+1.52%, +3.57%] | 2.22 |
| 4 | U4 | 1,301 | 0.348732 | 0.355695 | +4.61% [+3.46%, +5.82%] | 2.21 |

## Design and limits

Each width uses U1 (one untied call), S1×4 (one block applied four times), and U4 (four untied blocks). All use four heads, 32 slices, MLP ratio two and the same input/output channels. Only width changes between width configurations. The head dimension changes with width because the number of heads is fixed. The unused upstream condition embedding is retained in all parameter counts.

Each arm trains from scratch for 40 epochs / 1,920 updates on 384 training cases at 32×32, with 100 validation cases, batch eight, Adam maximum LR 0.001, the same OneCycle schedule, clipping and checkpointing, and three fresh seeds 20, 21, 22. Checkpoints are chosen at epoch one and every five epochs by validation relative L2 averaged over four fixed stochastic draws. Normalization uses training cases only. Every width uses the same cases and data order. Shared and untied models at the same width share canonical initialization; different widths share seed labels, not identically shaped weights.

Errors reverse our normalization and use archive target units, as in the earlier public-data study. Intervals use 5,000 paired hierarchical bootstrap replicates over training seeds and independent whole cases. The reported upper bound comes from a two-sided 95% interval. Three seeds limit population-level inference. Only the validation-selected S1×4 candidate is primary; the remaining width/architecture comparisons are exploratory and unadjusted for multiplicity. This study tests a fixed short-budget accuracy level on one PDE dataset, not preservation of the best achievable Darcy accuracy. A smaller model passing this rule does not establish transfer across PDEs, resolutions or longer training.

Training totaled 28.82 minutes, with 30.50 minutes of summed timed trial wall time. This excludes initial validation, held-out evaluation, setup and bootstrap analysis. No training trial was excluded. CPU/MPS peak activation memory is not measured; parameter and checkpoint size do not imply an equal runtime reduction.

## Evidence and reproduction

The [frozen protocol](parameter-reduction-protocol.md), study/config/protocol snapshots, validation selection before test access, all seed results, per-case/per-draw errors, data/source/checkpoint hashes and raw training states are under `runs/darcy32-parameters/`. Compact evidence is exported to `output/darcy32-parameters/`. Data attribution: NeuralOperator Team, [Darcy Flow Dataset v2](https://zenodo.org/records/12784353), CC BY 4.0.

```bash
# Recompute the completed four-width analysis, honoring amendment.json:
uv run --locked python -m looped_transolver.width_study finish --run runs/darcy32-parameters
uv run --locked python scripts/parameter_context.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python scripts/plot_parameters.py
```

## Full untied reference and deployment state

The primary retention comparisons above use each architecture's own width-64 baseline. The following supplemental comparison uses the full width-64 U4 control for every selected candidate. It is exploratory; passing a same-architecture comparison does not establish retention of the full untied control's accuracy.

| Validation-selected arm | Width | Relative error degradation vs full U4 [95% interval] |
|---|---:|---:|
| U1 | 32 | +3.17% [+1.11%, +5.17%] |
| S1x4 | 32 | +3.18% [+1.17%, +5.14%] |
| U4 | 64 | -0.00% [-0.00%, -0.00%] |

Trainable parameter counts exclude **4,096 fixed normalization values (16,384 bytes, 16 KiB)**: input/output per-point means and standard deviations. Those statistics are identical across widths and required for inference. Model checkpoints also have serialization overhead. Trainable-weight reduction therefore overstates the reduction in complete deployment-state bytes for very small models.

## Looping within each parameter budget

These planned secondary comparisons test S1×4 against U1 at each fixed width and identical parameter count. Positive improvement favors looping; intervals remain exploratory and unadjusted for multiplicity.

| Width | Relative error improvement from four shared applications [95% interval] |
|---:|---:|
| 64 | +0.88% [+0.03%, +1.95%] |
| 32 | -0.01% [-0.19%, +0.24%] |
| 16 | +0.90% [-0.04%, +2.54%] |
| 4 | +1.22% [-0.80%, +2.92%] |

[Parameter-count versus fresh-test error plot](../output/parameter-reduction-results.png).
