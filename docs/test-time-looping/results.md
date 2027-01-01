# Looped Transolver results and next experiments

24 December 2026 · [Registered protocol](protocol.md) · [Recomputed LT1–LT4 results](../../output/test-time-looping/lt1-lt4.json) · [Per-level diagnostics](../../output/test-time-looping/diagnostics.csv)

**Stop scaling the current looped Transolver recipe.** On generated Darcy problems, the shared block worked best at or below the largest loop count seen in training. More iterations increased error even when the test problems were much harder. The earlier public Darcy32 results support shrinking a model, but a shallow control achieved essentially the same accuracy. The strongest candidate for a practical follow-up is the FNO-DEQ baseline. Its error leveled off after a handful of iterations. The next test can use the existing checkpoints to measure how much inference time a short fixed run saves, and whether adaptive stopping adds anything.

## What happened on the cluster

LT0–LT4 are complete. The [December 7 protocol](protocol.md) predates the December 9 results. The [training configuration](../../configs/lt1.json) used 2,000 generated 33×33 Darcy cases with permeability contrasts from 2 to 8, three seeds per model, and 200 test geometries reused across levels. Error below is mean per-case relative L2, expressed as a percentage. Lower is better.

**LT0 passed.** The eight-block untied Transolver (U8) achieved 1.54% error at contrast 4. Median conjugate-gradient iterations rose from 170 to 292, 498 and 786 at contrasts 4, 16, 64 and 256. U8 error rose to 12.79%, 57.11% and 81.92%, respectively. Higher contrast also shifts input values outside the training range. [LT0 measurements and design](protocol.md#lt0-neural-pde-surrogate-measurement-does-raising-permeability-contrast-make-darcy-problems-measurably-harder-and-can-an-untied-transolver-learn-the-easy-setting-well)

**LT1 and LT2 contradicted the predicted gains.** The main looped model (LRI) trained with 1–8 repetitions of one block and input re-injection. Each row below varies inference depth on the same checkpoints. [Errors by loop count](../../output/test-time-looping/lt1-lt4.json)

| Test contrast | 1 loop | 2 | 4 | 8 | 16 | 32 | 64 | U8 control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4, in range | 8.05% | 5.01% | 3.94% | **3.85%** | 4.28% | 6.07% | 9.73% | 1.54% |
| 32, four times the training maximum | 38.45% | 36.32% | 34.13% | **33.78%** | 35.57% | 38.14% | 40.66% | 35.98% |

- At contrast 4, increasing from 4 to 16 loops raised error by **8.61% relative** (paired 95% interval 6.20% to 11.78%). The wider, parameter-matched model also deteriorated. The effect persisted with [slicing noise disabled](../../output/test-time-looping/diagnostics.csv).
- At contrast 32, the prespecified 32-loop model used 3.9 times U8’s forward FLOPs. Its estimated improvement over U8 was **−5.98%** (95% interval −17.63% to +2.78%). The interval includes a tie and excludes the 10% target. The lower error at eight loops is exploratory.
- With about 9.3 billion forward FLOPs per case, FNO-DEQ reached **11.30%** error at 256 iterations and IRNO reached **13.98%** at 60, against LRI’s **38.14%**. These are the [project’s baseline adaptations](../../looped_transolver/baselines.py). FLOPs do not establish elapsed time.

**LT3 was inconclusive.** Randomizing training depth reduced the damage from extra loops. All four variants had higher mean error at 32 loops than at four. The table gives relative increases, with the last three columns showing effects in percentage points. Each main effect averages over the other factor. The interaction is the injection effect under random depth minus its effect under fixed depth. [Factorial comparisons](../../output/test-time-looping/lt1-lt4.json)

| Contrast | Fixed | Fixed + injection | Random | Random + injection | Random depth | Injection | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,766.5% | 1,519.1% | 28.9% | 54.2% | −1,601.2 | −111.1 | +272.7 |
| 32 | 170.0% | 139.1% | 15.3% | 11.8% | −141.0 | −17.2 | +27.3 |

**LT4 was inconclusive for LRI.** The correlation between steps to settle and classical solver iterations was 0.375 (95% interval 0.351–0.399), below the 0.50 target. Without injection it was 0.173. FNO-DEQ met the rule at 0.509 (0.490–0.528). Pooling difficulty levels matters. At contrast 32 on the training grid, the [within-level correlations](../../output/test-time-looping/diagnostics.csv) were 0.112 for LRI and 0.400 for FNO-DEQ.

## What the earlier studies established

- The [small pilot](../local-pilot-results.md) showed that sharing saves weights. Longer training favored four untied blocks. In the [Darcy32 depth sweep](../scaled-experiment-results.md), eight shared calls and one call gave virtually identical errors (0.35914 and 0.35908), while eight took 5.81 times as long. Each depth was trained separately.
- In the [45-trial width sweep](../parameter-reduction-results.md), narrowing the four-call model cut parameters from 36,326 to 9,830. Error rose 0.70% relative, with a 95% upper bound of 1.78%, inside the 2% margin. A single call at the same width matched its accuracy.
- U-Net was [fastest and most accurate](../latency-pareto-results.md) among 18 local Darcy32 configurations. On [600 additional cases](../../output/darcy-generalization.json), it scored 11.38% versus 16.11% for FNO and 28.73% for original Transolver. These archive results and the generated contrast study use different data and budgets.

## Where to continue

1. **Benchmark fixed versus adaptive FNO-DEQ on fresh geometries.** In a post hoc check of [saved traces](../../output/test-time-looping/diagnostics.csv), five was the first fixed count within 1% of 32-step validation error. Its worst test-level mean increase was 0.785%. Paired 95% intervals crossed +1% at contrasts 8, 12 and 16, so equivalence remains unproven. At contrast 32, fixed five scored 11.248%, adaptive stopping 11.265% at 5.62 mean steps, and fixed 32 scored 11.305%. Freeze these choices and compare batch latency, mean error and 95th-percentile case error on the same hardware. The traces estimate step counts only.
2. **If pursuing Transolver, change how the input enters each step.** In the [current update](../../looped_transolver/looping.py#L77), writing `z = h + e` gives `z_next = block(z)`, starting at `2e` and reading out from `z − e`. A small controlled experiment could feed the input embedding separately inside each update and compare against this implementation under the same training budget. Keep LT5 (five benchmarks) and LT6 (AirCraft) on hold because LT2 failed.
3. **LT7 is independent.** All 80 legacy Plasticity test cases duplicate training cases. The [clean split](../../workloads/stage-benchmarks/splits/plasticity.json) exists. The open question is how much the duplication lowers measured error when the same trained model scores both sets.

## Evidence and reproducibility

This AI-assisted summary uses project files and linked cluster artifacts. No new training ran. LT0 used job (job) (code recorded in `8cd6783`). Job (job) (`39f6108`) completed 26 tasks before a file-write race left DEQ seed 2 unfinished. Job `14f85589ea` (`9d6e3b1`) finished that seed and collected all 27. The recovered archive, checkpoints and original `summary.as-run.json` are under `runs/lt1-cluster-14f85589ea/` locally.

The [analysis](../../looped_transolver/lt_analysis.py) at `7c87d21` corrects tied ranks. Only the three LT4 correlations and their intervals changed. All decisions were unchanged. Error comparisons resample paired seeds and cases 5,000 times. LT4 resamples geometries 2,000 times with seeds averaged. Three seeds limit precision. The diagnostic CSV uses fractional errors and changes. Its five-step change is mean error at five divided by mean error at 32 minus one, with the same paired bootstrap.

To recompute the registered summary from the local evaluations without changing either saved summary, run from the repository root.

```sh
source_run=runs/lt1-cluster-14f85589ea
replay=$(mktemp -d)
cp -R "$source_run/evals" "$source_run/cg_iterations.npz" "$source_run/flops.json" "$replay/"
.venv/bin/python -m looped_transolver.lt_analysis --run "$replay" --config configs/lt1.json
```
