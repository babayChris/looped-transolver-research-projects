# Does loop scaling transfer across training recipes and PDEs?

**The roughly reciprocal decline in relative updates transfers to all three PDEs. Accuracy depends strongly on the training depth.** Every fixed-depth recipe reached its lowest mean error at exactly its trained depth. Models trained at random depths from 1 to 8 reached their minima at 4–7 loops. Across all 20 combinations of training recipe and test setting, no tested depth above the training maximum beat the mean error at that maximum.

![Curves of relative updates multiplied by loop count and relative prediction errors on four test settings](../../output/test-time-looping/recipe-scaling/recipes.png)

## Fixed and random training trade places

This comparison holds input reinjection and maximum training depth fixed. The numbers are mean relative L2 errors on 200 test cases. Lower is better. The last column gives the first measured depth above eight where random training had lower mean error.

| Test | Fixed 8 at 8 | Random 1–8 at 8 | Fixed 8 at 32 | Random 1–8 at 32 | First reversal |
|---|---:|---:|---:|---:|---:|
| Darcy, contrast 4 | **2.04%** | 3.83% | 34.89% | **6.16%** | 10 |
| Darcy, contrast 32 | **25.91%** | 34.80% | 56.96% | **39.46%** | 14 |
| Elasticity | **4.35%** | 10.85% | 63.16% | **27.33%** | 9 |
| Pipe flow | **1.51%** | 3.89% | 40.89% | **6.28%** | 9 |

The reversal between 8 and 32 loops held separately for each of three seeds in each setting. At eight loops the random recipe had 34–159% higher mean error. At 32 it had 31–85% lower error than fixed-eight training. Each of the eight paired bootstrap intervals for this comparison excludes a tie. Random training made the models more tolerant of extra loops. Their own accuracy still fell on every task when extended from 8 to 32. Fixed-eight inference at eight loops remained more accurate than random training evaluated at 32 throughout.

**Input reinjection had mixed effects.** For random-depth models at 32 loops, adding the embedding increased error on contrast-4 Darcy from 5.30% to 6.16% and lowered pipe error from 8.87% to 6.28%. Mean changes for contrast-32 Darcy and elasticity were smaller, with paired intervals including zero. The [full table](../../output/test-time-looping/recipe-scaling/accuracy.csv) gives all five recipes at every measured depth.

**Individual seeds can differ.** At Darcy contrast 32, the lowest measured error for LRI seed 1 occurred at loop 14 and for LF8I seed 0 at loop 9. The conclusion about the best depth staying within the training range applies to means across seeds.

**The late error curve can flatten.** Comparing the maximum training depth with either 32 or 256 loops gave higher mean error in all 20 settings, for every seed. Comparing 64 with 256 gave higher mean error in 18 of 20, with a positive lower interval bound in only 10. The fixed-four recipe with reinjection actually decreased from 73.61% to 71.49% on elasticity and from 91.52% to 89.57% on pipe. Both intervals included a tie, and both models were much more accurate at four loops (6.51% and 2.10%). There is also an exception to worsening from 8 to 32 loops for fixed-four pipe without reinjection, already far past its optimum.

## The relative update is a poor stopping signal

Write `d(k) = mean[‖h_k − h_(k−1)‖₂ / ‖h_(k−1)‖₂]`. The fitted slope in `d(k) ≈ A k^(−β)` was close to one. The table gives the range of β **across recipes**, with a separate fit to each recipe's mean trajectory. These ranges are descriptive, not confidence intervals.

| Test | β, noise off | β, one noise draw |
|---|---:|---:|
| Darcy, contrast 4 | 1.037–1.086 | 1.035–1.081 |
| Darcy, contrast 32 | 1.035–1.104 | 1.036–1.104 |
| Elasticity | 1.034–1.090 | 1.017–1.070 |
| Pipe flow | 0.942–1.136 | 0.944–1.137 |

From 64 to 256 loops with noise off, the mean pre-update state norm grew **3.83–5.09×**. The absolute update norm changed by a factor of **0.97–1.14×**. The ratio therefore shrank to 20–27% of its earlier value even though the models continued taking substantial steps. The mean cosine of the update with the preceding state at 256 ranged from 0.837 to 0.998. This is consistent with accumulation of aligned residuals, with more variation than in the original Darcy examples. The unscaled prediction `1/k` has 1.8–21.4% mean absolute percentage error over the late window, depending on the task and recipe. The results support approximate finite-range behavior, without establishing an exact law or a fixed point.

**Practical implication.** For an eight-loop deployment, fixed-eight training had the best mean accuracy of these recipes at eight in all four tests. If deployment depth must vary, random training gave more tolerance to extra loops. Select the operating depth on validation data. A small relative update alone cannot justify extra computation. Equalizing total block calls would be necessary to separate the effect of training depth distribution from compute budget.

## Experiment

We applied the [earlier Darcy scaling test](scaling.md) to five training recipes on three PDE problems. Darcy has two test contrasts with the same geometry draws and the same trained models. This gives **20 recipe–test combinations from 45 checkpoints**. We trained 33 checkpoints and reused 12 from LT1. This follow-up compares tied models. It does not evaluate the untied baseline or implement the separate LT5 benchmark protocol.

| Arm | Loop count in training | Add the input embedding each loop | Validation depth |
|---|---|---|---:|
| LF4 | 4 | No | 4 |
| LF4I | 4 | Yes | 4 |
| LF8I | 8 | Yes | 8 |
| LR | Uniformly sample 1–8 for each batch | No | 8 |
| LRI | Uniformly sample 1–8 for each batch | Yes | 8 |

**Matched comparisons.** LF8I versus LRI holds the maximum depth, input treatment and validation depth fixed. The expected number of block calls per update is 8 versus 4.5. LF4 and LF4I are closer to the random-depth arms in average cost, but change the maximum depth. Comparing LF4 with LF4I or LR with LRI holds the depth distribution fixed. With input embedding `e`, reinjection means `h ← h + block(h + e) − (h + e)`. Otherwise the update is `h ← block(h)`. Both start at `h = e`. These are the original LT1 arms, distinct from attention-only conditioning.

| Data | Prediction | Points | Train / validation / test | Updates per seed |
|---|---|---:|---:|---:|
| Darcy | Pressure given log permeability | 33 × 33 | 2,000 / 200 / 200 per contrast | 37,500 |
| Elasticity | Stress on an irregular mesh | 972 | 900 / 100 / 200 | 16,800 |
| Pipe | Horizontal velocity on a curved grid | 33 × 33 | 900 / 100 / 200 | 16,800 |

Darcy uses the original training split at contrasts 2–8 and the [fresh evaluation geometries](followup-results.md) at contrasts 4 and 32. Elasticity uses native meshes. Pipe keeps every fourth grid point along both axes of the native 129 × 129 grid, including both ends. This makes the number of points similar to Darcy and limits the conclusion to this resolution. For elasticity and pipe, inputs are the mesh coordinates. We reserved the last 100 of the standard 1,000 training cases for validation and checked for exact duplicate input meshes across splits. Normalization uses only training statistics.

**Training.** All five arms use the same shared block of width 128, eight heads, 64 slices and MLP expansion factor 2. Seeds 0, 1 and 2 pair initialization and shuffled batch order within each PDE. Training uses 300 epochs, batch size 16 with incomplete batches dropped, normalized MSE, Adam, OneCycle with peak learning rate 0.001, gradient clipping at 1 and stochastic slicing. The [LT1 trainer](../../looped_transolver/lt1.py) chooses the minimum validation error every ten epochs at the specified depth. As in LT1, validation reseeds the slicing generator and affects subsequent training draws. The number of optimizer updates is matched within each PDE. Training compute varies with loop count. The PDEs also differ in mesh, inputs, targets and sample size, so a difference across tasks cannot be attributed to the governing equation alone.

**Measurement.** For the hidden-state diagnostic, we trace the first 32 test cases for 256 loops, with slicing noise off and separately with one draw seeded at 1001. We compute the arithmetic mean of individual relative updates over seeds and cases, then fit the negative log–log slope β over steps 65 through 256. The [trace table](../../output/test-time-looping/recipe-scaling/summary.csv) includes slopes over smaller windows, state and step norms, alignment and errors for these 32 cases.

For accuracy, we average per-case relative L2 in physical units over four slicing draws (1001–1004), 200 test cases and three seeds. All depths share a trajectory within each batch and draw. The measured depths are 1 through 16, then 24, 32, 48, 64, 128 and 256. Changing the length of each trajectory changes the random stream used by later batches relative to earlier 64-step experiments. A best test depth is descriptive, never a checkpoint selection criterion.

**Uncertainty.** We resample training seeds and whole test cases independently with replacement 5,000 times. We use the same resampled indices for comparisons between depths and recipes on each task. Reported 95% intervals are percentile intervals, exploratory with three seeds and no multiplicity adjustment. Repeated loop positions and stochastic draws do not count as independent training runs. The [full accuracy results](../../output/test-time-looping/recipe-scaling/accuracy.json) include paired contrasts, per-seed results, and bootstrap intervals for β and changes in error.

## Verification and replay

The [configuration](../../configs/recipe_scaling.json) inherits [LT1](../../configs/lt1.json). The three parallel B200 jobs used the same evaluation code for all arms, including the original Darcy checkpoints. The collection step checks source, input and result hashes, training lengths, validation minima and trace identities. A separate [device comparison](../../output/test-time-looping/recipe-scaling/darcy-device-check.json) of the 12 earlier Darcy checkpoints found a maximum absolute difference below 0.0000015 in relative updates and 0.000057 in relative errors between deterministic CUDA and MPS traces over all 256 steps.

| Data | Manifest and checkpoint references |
|---|---|
| Darcy | [Manifest](../../output/test-time-looping/recipe-scaling/darcy8/manifest.json) |
| Elasticity | [Manifest](../../output/test-time-looping/recipe-scaling/elasticity/manifest.json) |
| Pipe | [Manifest](../../output/test-time-looping/recipe-scaling/pipe33/manifest.json) |

Run from the repository root. These commands use the archived arrays and require no cluster access.

```sh
.venv/bin/python scripts/analyze_recipe_scaling.py
.venv/bin/python scripts/recipe_accuracy.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python scripts/plot_recipe_scaling.py
```

The [snapshot builder](../../workloads/test-time-looping/pack_recipe.py) and [runner](../../looped_transolver/recipe_scaling.py) specify training inputs and the cluster environment. The local `runs/recipe-scaling/` directory contains the frozen snapshots and downloads. To rebuild the compact files from those downloads, run `.venv/bin/python scripts/collect_recipe_scaling.py` before the analysis commands. The older MPS control traces can be reproduced with `scripts/trace_darcy_recipes.py` with and without `--noise`.
