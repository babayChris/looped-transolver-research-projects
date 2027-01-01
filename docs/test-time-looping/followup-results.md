# Results from the three follow-up experiments

[Design and replay instructions](followups.md) · [Earlier studies](results.md) · [Darcy test manifest](../../output/test-time-looping/followups/fresh-darcy.json)

**All three studies finished on 25 December 2026.** Five fixed FNO-DEQ iterations gave the lowest CPU latency. Adaptive stopping kept the upper bound on mean error increase within 1% in 10 of 11 settings. Changing Transolver’s recurrence did not make extra test-time loops useful. On Plasticity, the same checkpoints scored 28.37% lower error on copied cases than on distinct cases.

## FNO-DEQ inference

**Five fixed steps were fastest. Adaptive stopping met the accuracy criterion on more test settings.** Both methods cut inference time substantially relative to 32 steps. Neither established that the mean error increase stays within 1% across the entire suite. Contrast 8, the top of the training range, was the only setting where adaptive stopping missed the upper-bound criterion.

All three frozen checkpoints ran on 200 new Darcy geometries at 11 contrast and grid settings. The stopping rule used the original validation threshold. All 6,600 predictions settled before the cap and matched their corresponding uninterrupted solver outputs. The accuracy comparison pairs the same seed and geometry across policies. [Detailed measurements and intervals](../../output/test-time-looping/followups/deq/summary.json)

| Contrast, grid | Five steps | Adaptive | 32 steps | Five vs 32, relative change [95% interval] | Adaptive vs 32, relative change [95% interval] |
|---|---:|---:|---:|---:|---:|
| 4, 33×33 | 0.493% | 0.494% | 0.491% | +0.30% [+0.14%, +0.48%] | +0.49% [+0.17%, +0.85%] |
| 8, 33×33 | 1.082% | 1.080% | 1.070% | +1.12% [+0.56%, +1.72%] | +0.96% [+0.48%, +1.48%] |
| 12, 33×33 | 2.174% | 2.162% | 2.154% | +0.94% [+0.20%, +1.81%] | +0.38% [-0.09%, +0.90%] |
| 16, 33×33 | 3.773% | 3.756% | 3.755% | +0.49% [-0.45%, +1.63%] | +0.05% [-0.44%, +0.60%] |
| 24, 33×33 | 7.530% | 7.520% | 7.540% | -0.13% [-1.11%, +1.11%] | -0.27% [-0.65%, +0.18%] |
| 32, 33×33 | 11.238% | 11.248% | 11.274% | -0.32% [-1.30%, +0.86%] | -0.23% [-0.51%, +0.08%] |
| 64, 33×33 | 22.704% | 22.654% | 22.667% | +0.16% [-0.36%, +0.95%] | -0.06% [-0.15%, +0.03%] |
| 256, 33×33 | 48.514% | 48.476% | 48.493% | +0.04% [-0.28%, +0.28%] | -0.04% [-0.18%, +0.01%] |
| 4, 65×65 | 2.434% | 2.434% | 2.434% | +0.03% [-0.05%, +0.10%] | +0.03% [-0.08%, +0.22%] |
| 4, 129×129 | 3.064% | 3.067% | 3.063% | +0.04% [-0.00%, +0.08%] | +0.12% [-0.01%, +0.38%] |
| 256, 129×129 | 49.940% | 49.872% | 49.873% | +0.13% [-0.03%, +0.35%] | -0.00% [-0.04%, +0.02%] |

The first three numbers on each row are mean per-case relative L2 errors. The last two columns measure how much each shorter method changed that mean, relative to 32 steps. Lower is better. The upper 95% bound was within +1% for fixed five on 7 of 11 settings and adaptive on 10 of 11. The remaining intervals spanned +1%. These settings share geometries. The counts describe coverage across settings.

At contrast 32 on the 33×33 grid, the 95th percentile of per-geometry errors averaged over seeds was 18.13% for both shorter methods and 18.11% at 32 steps. At contrast 8 it was 1.74% for fixed five, 1.72% for adaptive, and 1.68% at 32 steps. Simpler inference did not fix high-contrast extrapolation. Mean errors were still close to 50% on the hardest grid and contrast.

### Inference latency

Median milliseconds per batch, with the 95th percentile in parentheses. Each cell covers 90 warm calls on an Apple M5 CPU with two PyTorch threads. Timings used the same paired inputs, randomized policy order, and separate runs from the accuracy measurements. They include the stopping checks and readout, with inputs already in memory.

| Contrast | Batch | Five steps | Adaptive | 32 steps | Five speedup | Adaptive speedup |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 8.50 (8.69) | 8.82 (9.04) | 55.66 (56.41) | 6.55× | 6.31× |
| 4 | 16 | 146.03 (166.66) | 148.51 (168.48) | 927.63 (1100.59) | 6.35× | 6.25× |
| 32 | 1 | 8.45 (8.91) | 10.53 (11.34) | 55.36 (56.44) | 6.55× | 5.26× |
| 32 | 16 | 145.78 (161.24) | 204.99 (244.97) | 924.71 (1029.41) | 6.34× | 4.51× |

Adaptive execution stores each case’s first settled state but runs a whole batch until its final case settles. For contrast 32, that meant 6.79 iterations on average at batch 16, versus 5.52 at batch one. This helps explain why adaptive stopping cost more than fixed five. CPU timings do not establish GPU speedups. See [timed forwards](../../output/test-time-looping/followups/deq/timing.npz) and the [evaluation code](../../looped_transolver/deq_efficiency.py).

## Transolver with independently conditioned attention

**The new conditioning did not make extra loops useful.** On the fresh contrast-32 cases, every seed got worse going from 8 to 32 loops. Mean error increased by **12.05% relative** (95% interval +7.64% to +18.68%). The new model beat the old model by an estimated 8.62% at 32 loops, but that interval included zero (−1.37% to +15.79%). The two requirements for the primary claim were both unmet. At contrast 4, the new model's error increased 12.04% (+6.94% to +16.28%) from four to 16 loops.

The original model (LRI) adds the input embedding before the whole shared block. The new model (AC) feeds it separately to attention, leaving the following MLP on the unshifted residual path. Each row shows mean per-case relative L2 on the 33×33 grid. Lower is better.

| Contrast | Model | 1 loop | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | LRI | 7.94% | 5.00% | 3.92% | 3.83% | 4.28% | 6.16% | 9.90% |
| 4 | AC | 7.70% | 4.76% | 3.77% | 3.69% | 4.23% | 6.36% | 9.79% |
| 32 | LRI | 39.80% | 37.31% | 35.25% | 34.79% | 36.75% | 39.46% | 41.98% |
| 32 | AC | 37.47% | 33.77% | 31.63% | 32.18% | 33.93% | 36.05% | 38.55% |

At eight loops the redesigned model reduced contrast-32 error from 34.79% to 32.18%, a relative gain of 7.51% (95% interval +2.83% to +12.52%). This comparison was exploratory. The result suggests a benefit from conditioning at a fixed depth in this setting. It provides no evidence for adding computation beyond the trained depth.

GPU job ran all three 300-epoch training trials on an NVIDIA B200. The models matched on 137,418 parameters and the per-seed training loop schedules. Each original checkpoint reproduced its earlier eight-loop validation errors exactly. Recomputing the [summary](../../output/test-time-looping/followups/conditioning/summary.json) from [the six evaluation files](../../output/test-time-looping/followups/conditioning/evals/) reproduced every summary value. See [conditioning code](../../looped_transolver/conditioning.py) and [training records](../../output/test-time-looping/followups/conditioning/runs.json).

## LT7 Plasticity and duplicated cases

**Copied cases made the same models look more accurate.** The mean error on 80 distinct cases was 1.396 times the mean on 80 copies of training cases (paired-seed 95% interval 1.265–1.540). Expressed relative to the distinct cases, the copied set reduced measured error by **28.37%** (20.93–35.07%). All three seeds showed the same direction. The interval excludes equal performance and includes the prespecified 1.5× target. The point estimate fell below that target, so the registered decision is **inconclusive for a 1.5× effect**.

| Training rows | Evaluation rows | Seed 0 | Seed 1 | Seed 2 | Mean relative L2 |
|---|---|---:|---:|---:|---:|
| Clean 0–807 | Distinct 808–887 | 0.950% | 0.982% | 0.973% | **0.968%** |
| Clean 0–807 | Copied 907–986 | 0.657% | 0.688% | 0.736% | **0.694%** |
| Legacy 0–899 | Copied 907–986 | 0.659% | 0.688% | 0.677% | 0.675% |

The primary ratio uses the first two rows. Each seed uses the identical final checkpoint on both sets. The [split audit](../../workloads/stage-benchmarks/splits/plasticity.json) and the run verified that rows 888–986 duplicate inputs and outputs from 0–98. Thus all 80 legacy test cases duplicate training rows 19–98. The distinct and copied sets contain different geometries, so their intrinsic difficulty can also contribute to the gap. The interval resamples the two sets independently while preserving paired training seeds.

The third row is a separate legacy-split reference. This implementation predicts all 80 outputs at once and uses a fixed final checkpoint. The score is specific to this training setup and cannot quantify how much leakage affected a published model. The [LT7 protocol](protocol.md#lt7-neural-pde-surrogate-measurement-how-much-does-testing-on-copies-of-training-cases-flatter-a-surrogates-reported-error) credits the earlier public duplication reports.

GPU job completed all six 500-epoch trials on an NVIDIA B200. The [training records](../../output/test-time-looping/followups/lt7/records/), [per-case errors](../../output/test-time-looping/followups/lt7/evals/) and [ratio with bootstrap interval](../../output/test-time-looping/followups/lt7/summary.json) accompany the [runner](../../looped_transolver/lt7.py).

## Verification

All nine new checkpoints loaded successfully with finite weights, and the three summaries reproduced exactly from saved measurements. All 48 automated tests passed. The [evidence directory](../../output/test-time-looping/followups/) contains the per-case measurements, timing samples, configurations recorded by each experiment, and summaries. Checkpoints and cluster archives remain local under `runs/followups/`. This AI-assisted analysis covers three training seeds per model. Its conclusions apply to these data, controls and hardware.

## Execution and replay

The original three LRI and three DEQ checkpoints come from GPU job. LT7 job (job) and conditioning job (job) were submitted independently to the project's cluster queue on 25 December. Each requests one GPU. Each bundle includes a snapshot of its source hashes. The run manifests record the input hashes. The conditioning bundle includes only the two required fresh test levels and the LRI weights. The staged cluster files supply training and validation. No prior jobs need to be repeated.

GPU job checked the original Darcy hashes and retrieved those two splits for comparison. Local and cluster coefficient arrays, targets, contrasts and normalization statistics are identical. The unconsumed solver residuals differ by at most 1.2 × 10⁻¹⁴. See the [comparison](../../output/test-time-looping/followups/training-check.json) and [new test manifest](../../output/test-time-looping/followups/fresh-darcy.json).

Run from the repository root with the locked dependencies. The commands below generate the fresh data, reconstruct the original normalization inputs and measure the frozen DEQ models. Use fresh destinations when replaying. The actual accuracy runs used one process per seed, followed by one timing process to avoid timing under concurrent model load. The combined command uses the same evaluation and timing configuration.

```sh
.venv/bin/python -m looped_transolver.fresh_darcy --original data/lt1-replay --output data/darcy-fresh-20261225
.venv/bin/python -m looped_transolver.deq_efficiency --data data/lt1-replay \
    --fresh data/darcy-fresh-20261225 --checkpoints runs/lt1-cluster-14f85589ea/checkpoints \
    --device cpu --threads 2 --repeats 30 --output runs/followups/deq
```

To rebuild either GPU job snapshot without submitting anything, run the [packaging script](../../workloads/test-time-looping/pack_followup.py) with `conditioning` or `lt7` followed by a new directory. The [job entry point](../../workloads/test-time-looping/run_followup.sh) records the training commands. To replay only the statistics from the included measurements, copy them into a temporary directory. The summary commands write to that copy.

```sh
replay=$(mktemp -d)
cp -R output/test-time-looping/followups/. "$replay/"
.venv/bin/python -m looped_transolver.deq_efficiency --phase summarize --output "$replay/deq"
.venv/bin/python -m looped_transolver.lt7 --analysis-only --output "$replay/lt7"
.venv/bin/python - "$replay/conditioning" <<'PY'
import sys
from pathlib import Path
from looped_transolver.conditioning import analyze, load_config
print(analyze(Path(sys.argv[1]), load_config(Path("configs/conditioning.json"))))
PY
```
