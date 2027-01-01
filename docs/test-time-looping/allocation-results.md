Local study · 25 December 2026

# When do extra loops help?

> **The best depth depended on the checkpoint.** Ouro led its dense comparison at four loops and deteriorated at every deeper measurement. Huginn's answer probabilities improved up to sixteen steps, yet its accuracy stayed near chance. The early growth rates of hidden states did not reliably identify which inputs deserved extra work on either checkpoint or the PDEs.

**Decision for these tasks.** Use four steps for Ouro and prefer the dense Qwen3-4B checkpoint over Huginn. For Darcy, five FNO-DEQ steps gave essentially the same error as 65. Across all three PDEs, forcing half the inputs to continue beyond eight loops hurt even with perfect foresight. An effective stopping rule needs the option to spend less than the budget.

[Analysis files](../../output/test-time-looping/allocation/) · [Reproduction guide](allocation-replay.md) · [Original protocol](compute-allocation.md) · [Earlier PDE report](recipe-scaling.html)

## How the looped language models compare

All four models answered the same 512 held-out four-choice questions. Half tested addition with two or three digits, with and without carries. Half asked the model to follow one, two, four or eight arrows in a shuffled directed cycle. Answer positions and difficulty were balanced within tasks. Each model scored single-token continuations A–D after a space. No model generated reasoning text or called tools.

![Task-specific language accuracy for recurrent models and dense Qwen3 comparators](../../output/test-time-looping/allocation/language.png)

The [comparison plan](../../output/test-time-looping/allocation/comparison-design.json) paired models by approximate parameter count before observing any language scores. The main comparison uses the configured recurrent depths and a single dense pass. A secondary test rotates the four options through every position on Qwen3 and averages the aligned probabilities.

| Frozen model | Steps or passes | Addition | Arrows | Overall | Loss in nats | GFLOPs per question¹ |
|---|---:|---:|---:|---:|---:|---:|
| [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | 4 | **90.6%** | 27.7% | **59.2%** | 0.927 | 686 |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | 1 | 32.8% | 28.5% | 30.7% | 1.410 | 193 |
| Qwen3-1.7B-Base | 4 orders | 35.5% | 27.0% | 31.3% | 1.339 | 772 |
| [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | 32 | 25.4% | 23.8% | 24.6% | 1.418 | 7,286 |
| Huginn-0125 | 8 | 23.0% | 27.0% | 25.0% | 1.476 | 1,982 |
| [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) | 1 | 61.7% | 31.6% | 46.7% | 1.144 | 498 |
| Qwen3-4B-Base | 4 orders | **71.9%** | **32.8%** | **52.3%** | 1.088 | 1,991 |

¹ Estimated forward projection work on valid input tokens. Includes attention projections, gated feed-forward layers and Huginn's recurrent adapter. Excludes attention products, embeddings, normalization, vocabulary projection and tracing. FLOPs give approximate arithmetic budgets. Training data, training cost, tokenizers and architecture differ.

**Smaller pair.** Ouro at four steps beat a single pass of Qwen3-1.7B by 28.5 percentage points [23.2, 33.6], using 3.55 times the estimated projection work. Against the four-order ensemble, Ouro led by 27.9 points [23.0, 32.6] while using about 11% less projection work. Nearly all the advantage came from addition. The gap against one dense pass on arrows was −0.8 points [−9.4, +7.4].

**Larger pair.** At 32 steps Huginn trailed one Qwen3-4B pass by 22.1 points [16.0, 27.9] at 14.6 times the estimated projection work. Even with compute nearly equal, Huginn at eight steps trailed the four-order ensemble by 27.3 points [21.7, 32.8]. The two comparisons point in opposite directions. Model selection here should depend on the task and checkpoint.

**Prompt sensitivity limits the interpretation.** Always choosing A scores 25%. Ouro selected A on 246 of 256 arrow questions at four loops. Huginn selected D on 219 of 256 at 32 loops. Qwen3-1.7B and 4B had 101 and 56 tied top scores on a single pass. The standard first-maximum rule gave 30.7% and 46.7% accuracy. Splitting credit equally across tied winners gave 30.1% and 46.2%. The pooled ordering was stable. These narrow direct-answer probes cannot establish general reasoning quality, agent performance or an industry-wide ranking.

See [scores and intervals](../../output/test-time-looping/allocation/comparison/scores.csv), [paired differences](../../output/test-time-looping/allocation/comparison/differences.csv) and [difficulty, ties and answer frequencies](../../output/test-time-looping/allocation/comparison/difficulty.csv). Intervals throughout are exploratory 95% percentile intervals with 5,000 paired resamples and no multiple-testing adjustment. Language resampling is by prompt within task, with rankings recomputed and frozen weights held fixed. The two tasks receive equal weight.

## Can early changes tell us who benefits from extra loops?

**The transfer test is inconclusive.** Across all three analyses the 95% intervals include zero against both required controls. There is no evidence here to recommend deploying the slope rule. The practical effect of depth varied sharply by checkpoint.

All inputs start with eight recurrent steps. Within each task, the policy continues half the inputs to sixteen, spending twelve loops per input on average. It ranks the last update's relative size and alignment with the prior state, plus the recent growth rates of state and update norms. The predictor was fitted on PDE traces and frozen before any language scores were collected. It has no access to labels, future states or model confidence. See the [protocol](compute-allocation.md), [coefficients](../../output/test-time-looping/allocation/pde/frozen.json) and [frozen manifest](../../output/test-time-looping/allocation/design.json).

![Mean policy loss and bootstrap intervals for three PDE families and two recurrent language models](../../output/test-time-looping/allocation/policies.png)

**Paired loss reduction from adding growth rates.** Positive values favor the growth rule. Each entry includes a 95% paired bootstrap interval. The first row uses normalized PDE loss. The language rows use negative log probability in nats, conditional on the four choices.

| Held-out evaluation | Versus random half | Versus latest update alone |
|---|---:|---:|
| Transolver, families held out | +0.0125 [−0.0140, +0.0358] | −0.0029 [−0.0141, +0.0126] |
| Ouro | +0.0001 [−0.0159, +0.0144] | +0.0076 [−0.0061, +0.0144] |
| Huginn | +0.0028 [−0.0084, +0.0150] | −0.0016 [−0.0089, +0.0088] |

The decision required both lower bounds to exceed zero in every row. Neither language model had a nonpositive upper bound, which would have contradicted the prespecified consistent advantage. The data still allow small positive or negative effects. The following pooled results separate the ranking question from whether extra work helped at all.

| Rule | Ouro loss | Ouro accuracy | Huginn loss | Huginn accuracy |
|---|---:|---:|---:|---:|
| Stop at 8 | 1.046 | 53.71% | 1.476 | 25.00% |
| Random half, expectation | 1.142 | 49.12% | 1.444 | 25.29% |
| Latest update | 1.150 | 50.00% | 1.440 | 23.83% |
| Latest update + growth rates | 1.142 | 51.17% | 1.441 | 23.83% |
| Highest option entropy | 1.140 | 49.22% | 1.465 | 24.61% |
| Fixed 12 | 1.130 | 50.00% | 1.446 | 25.59% |
| Continue all to 16 | 1.239 | 44.53% | 1.412 | 25.59% |
| Oracle half, sees the outcomes | 1.014 | 55.47% | 1.344 | 32.81% |

- **Ouro** lost 56 correct answers and fixed nine when all prompts continued. The growth rule lost 19 and fixed six. Its loss exceeded stopping at eight by 0.0966 nats [0.0756, 0.1192]. The configured four steps did better still.
- **Huginn** lost 55 answers and fixed 58 when all continued. The growth rule lost 33 and fixed 27. It improved loss over stopping at eight by 0.0351 nats [0.0179, 0.0535]. Its advantage over fixed twelve was just 0.0049 [−0.0111, 0.0222], and accuracy stayed close to chance throughout. Uniform four-option predictions give loss 1.3863 and expected accuracy 25%.
- **Entropy** beat the growth rule on loss in one of the four model–task pairs, Ouro addition. At pooled level it won in 62.8% of bootstrap resamples for Ouro and 0.86% for Huginn. Neither secondary depth decision, 4→8 or 16→32, passed both controls on either language model.

The [per-task tables](../../output/test-time-looping/allocation/language/policies.csv) include changes in correctness, loss, entropy, the single-exponent control, both state measurements and all three decision depths. The [per-prompt choices](../../output/test-time-looping/allocation/language/choices.csv) include each rule's selection.

## A shrinking update is an unreliable signal of accuracy

![Relative update trajectories over steps 17 to 32 for the two recurrent models and Transolver](../../output/test-time-looping/allocation/dynamics.png)

For each trajectory we fitted the negative log–log slope β of relative update size over steps 17–32. A value near one corresponds to reciprocal decay. These are descriptions of a short common window. The [earlier late-depth fits](recipe-scaling.md) used a different window and aggregation.

| Carried state | Median β | Middle 50% |
|---|---:|---:|
| Transolver, all deterministic traces | 1.17 | 1.01 to 1.28 |
| Ouro | −0.46 | −0.85 to 0.14 |
| Huginn | 2.21 | 2.04 to 2.36 |

Ouro's jump in the final two steps strongly affects the fit. Ending the window at 30 gives −0.04 in a post hoc check. Measuring just before final recurrent normalization changes its 17–32 median to +0.33. Huginn's rapidly shrinking updates coexist with chance-level accuracy. These observations argue against a universal exponent or a depth-independent stopping threshold.

As a sensitivity check, pre-normalization growth rates on Huginn beat the latest update by 0.0112 nats [0.0001, 0.0182]. The interval against random still crosses zero [−0.00004, 0.02305]. This secondary measure cannot rescue the primary result. No carried-state norm or update required a numerical floor during the 32-step language runs.

## PDE checkpoints against established alternatives

The main comparator is **LF8I**, a shared Transolver block trained and evaluated at eight loops with input reinjection. This is the strong fixed-depth recipe from the [earlier study](recipe-scaling.md). These tables use 200 test cases per setting and average per-case relative L2 errors. Lower is better. The later allocation test uses a smaller subset with full state traces, across five recipes.

### Darcy flow

![Mean relative error on both Darcy contrasts and estimated forward compute](../../output/test-time-looping/allocation/darcy.png)

| Checkpoint | Parameters | GFLOPs | Contrast 4 | Contrast 32 |
|---|---:|---:|---:|---:|
| Looped Transolver, 8 | 137,418 | 2.389 | 2.04% | 25.91% |
| Untied Transolver, 8 | 854,729 | 2.389 | 1.51% | 37.05% |
| Frozen FNO | 595,649 | 0.022 | 1.07% | 13.82% |
| IRNO, 6 refinements | 1,132,994 | 0.940 | 0.75% | 13.41% |
| FNO-DEQ, 5 steps | 1,065,729 | 0.195 | 0.49% | **11.24%** |
| FNO-DEQ, 65 steps | 1,065,729 | 2.377 | **0.49%** | 11.27% |

At identical estimated forward cost, sharing weights used **84% fewer parameters** than eight untied blocks. It traded lower error on contrast 32 for higher error on contrast 4. Both lost to the frozen FNO base of the iterative solver, even though that base had only its initial 150 training epochs.

The 65-step FNO-DEQ was the largest whole-step configuration within the eight-loop budget. It reduced error by **76.0%** [71.9%, 78.7%] at contrast 4 and **56.5%** [52.4%, 62.6%] at contrast 32 relative to LF8I. Five steps gave nearly the same accuracy at 8.2% of LF8I's estimated forward work. For this problem I would start with the five-step solver if arithmetic cost matters, and consider the compact looped model when parameter storage is the binding constraint.

These are local implementations. The [full Darcy table](../../output/test-time-looping/allocation/darcy-baselines/summary.csv) includes the standard settings, neighboring iteration counts and all five looped recipes. We verified the data hashes against the archive and paired every comparison by geometry and training seed. The three seeds limit precision. FLOPs are per forward draw and include analytical Fourier corrections. Four stochastic slice draws were averaged per Transolver seed. The archive and local runs used different devices, so these FLOPs cannot establish a speedup.

### Elasticity and Pipe

| Same scoring points | LF8I at 8 | Gaussian kernel regression | Published neural checkpoint |
|---|---:|---:|---:|
| Elasticity, 972 nodes | 4.35% | 3.84% | **0.50%** LinearNO |
| Pipe, 33 × 33 | 1.51% | 3.00% | **0.68%** HO-FNO |

**Same training data and inputs.** The Gaussian model used the same 900 training cases, 100 validation cases and 200 test cases as LF8I. Kernel bandwidth, regularization and output basis rank were chosen by validation alone. This baseline assumes consistent node order. On Elasticity, full-rank kernel regression led by 0.51 percentage points, with a paired interval of −0.19 to +1.10 points. On Pipe, the selected 256-mode model had 1.50 points **more** error [1.17, 1.87] than LF8I. See the [Elasticity](../../output/test-time-looping/allocation/pod/elasticity.json) and [Pipe](../../output/test-time-looping/allocation/pod/pipe33.json) fits.

**External checkpoint comparisons.** Both external models trained on 1,000 cases. Intervals condition on one external checkpoint or set of predictions and resample LF8I seeds and paired geometries. They do not account for external checkpoint selection or variation across training runs.

- We ran the [official LinearNO checkpoint](https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/README.md#checkpoint) locally on the same final 200 meshes. Its [error reduction](../../output/test-time-looping/allocation/elasticity-linearno/summary.json) was 88.5% [86.3%, 89.9%]. It has 585,217 parameters versus 137,162 for LF8I. The [released script](https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/exp_elas.py) monitors test error each epoch. Selection of the released weights is unknown.
- We rescored [OneScience's released HO-FNO predictions](https://huggingface.co/OneScience-Group/HO-FNO-Pipe-Flow/tree/379fcf4f7c5de748d52a1d4fb1a9ee67ae300ec5/results) after verifying the raw inputs and targets for cases 1000–1199. The full-grid error was 0.489%. Sampling the same output nodes as LF8I gave a [54.8% reduction](../../output/test-time-looping/allocation/pipe-ho/summary.json) [41.4%, 67.5%]. HO-FNO received 129 × 129 inputs, used about 19 times the estimated forward compute and selected epoch 494 by test error. This is a reference for achievable error with additional information and compute.

## What the PDE traces say about extra loops

Only **6.63%** [4.51%, 8.89%] of cases benefited from doubling depth from 8 to 16 under equal family weighting. The corresponding share with one stochastic slice draw was 4.27%. Even an oracle with access to true future losses increased normalized loss by 80.1% when required to continue half of each group. Allowing unused budget matters more than fine distinctions between ranking rules here.

| Deterministic state traces | Stop at 8 | Growth rule | Oracle half | All at 16 | Benefit from doubling |
|---|---:|---:|---:|---:|---:|
| Darcy, contrast 4 | 11.75% | 16.78% | 15.82% | 22.29% | 13.5% |
| Darcy, contrast 32 | 39.00% | 44.65% | 42.58% | 50.16% | 10.0% |
| Elasticity | 30.80% | 38.12% | 37.41% | 45.83% | 4.2% |
| Pipe | 25.39% | 29.89% | 29.24% | 34.82% | 4.0% |

The table averages across **all five training recipes**, including checkpoints already beyond their trained depth at step eight. The 1,920 deterministic trajectories represent only 96 distinct geometries. Entire PDE families were held out during fitting, with Darcy contrasts kept together. The pooled statistic divides each recipe and test setting's losses by its mean stopping loss, averages over recipes and contrasts, then gives each family one third of the weight. The paired bootstrap resamples geometries and training seeds within family and refits the folds.

The secondary 4→8 and 16→32 decisions also yielded intervals spanning zero against both controls. At 8→16, dropping one seed at a time moved the estimated improvement over random from −0.0028 to +0.0246 normalized loss and over the latest update from −0.0047 to +0.0013. The [PDE summary](../../output/test-time-looping/allocation/pde/summary.json) contains all folds, settings and sensitivities. [Decisions by case](../../output/test-time-looping/allocation/pde/decisions_8.npz) preserve pairings.

## Local run and checks

All new computation ran on this Apple M5 Mac with 32 GB of unified memory. The study reused the archived PDE traces and trained no new neural backbones. The 1,024 recurrent language trajectories contained 32,768 prompt-level passes. The dense models processed 4,096 prompt orderings in total, including the original 1,024. The separate agent experiment was outside this rollout.

**Readout checks.** On eight disjoint pilot prompts per checkpoint, larger bfloat16 batches failed the 0.001 absolute probability tolerance. Four-way recurrent batching changed 3 of 40 Ouro answers and 6 of 40 Huginn answers. All final runs used singleton inference. Both recurrent models matched native, unpadded forwards exactly at all five depths on every pilot prompt, with right padding to the longest prompt per task. Both dense models matched exactly without padding. All four tokenizers agreed with their native Transformers encodings for all 512 evaluation prompts. Each Huginn question used one fixed initial state across readouts.

**Collection cost.** Recurrent times include state tracing through 32 steps, the final answer and four additional readouts. Times exclude downloads, setup and pilot checks. Dense times cover one or four complete prompt orders. These totals measure data collection.

| Model | Valid tokens per order | Tokens processed per order | Forward at 32 or one dense pass | Extra readouts | State summaries | Total |
|---|---:|---:|---:|---:|---:|---:|
| Ouro | 35,584 | 37,120 | 1,018.0 s | 5.9 s | 5.7 s | 17.16 min |
| Huginn | 34,560 | 36,096 | 853.4 s | 67.1 s | 11.4 s | 15.53 min |
| Qwen3-1.7B | 35,072 | 35,072 | 38.9 s | — | — | 2.51 min for four orders |
| Qwen3-4B | 35,072 | 35,072 | 84.4 s | — | — | 5.58 min for four orders |

Given the state summaries, ranking 256 prompts on CPU took about 0.10–0.13 ms. Replaying the PDE fit reproduced the frozen coefficient file byte for byte. Tests also verified that changing targets and future measurements could not affect the policy's early predictions. The [reproduction guide](allocation-replay.md) covers the pinned local environment, scoring and rebuild commands.

**Exploratory latency without tracing.** Each timed setting ran twice over the eight disjoint pilot prompts, one question at a time, after warm-up. The [16 measurements per setting](../../output/test-time-looping/allocation/comparison/latency.json) include packing, initialization, ordinary model forward and score transfer, with option realignment for dense ensembles. Tokenization and model loading were excluded.

| Checkpoint | Setting | Mean per question | Median per question |
|---|---|---:|---:|
| Ouro | 4 loops | 222 ms | 222 ms |
| Ouro | 8 loops | 465 ms | 461 ms |
| Qwen3-1.7B | 1 pass | 67 ms | 68 ms |
| Qwen3-1.7B | 4 orders | 266 ms | 268 ms |
| Huginn | 8 loops | 423 ms | 463 ms |
| Huginn | 32 loops | 1,542 ms | 1,541 ms |
| Qwen3-4B | 1 pass | 148 ms | 145 ms |
| Qwen3-4B | 4 orders | 599 ms | 611 ms |

Ouro at four loops was faster on this small timing sample than the four-order Qwen3-1.7B ensemble. The single Qwen3-4B pass was both faster and more accurate than Huginn at eight or 32 loops. These timings describe this machine, implementation and input lengths. They are too narrow to predict serving throughput.
