# When Does Looping Help? Weight-Tied Depth in Transolver Surrogates for PDEs

**Christopher Babayan** · Results through 26 December 2026

## Abstract

A looped transformer applies one block repeatedly, so its depth can grow at inference without adding parameters. In language models this has been used to spend more compute on harder inputs. We ask whether the same holds for Transolver++, a transformer surrogate for partial differential equations (PDEs). We train 45 looped models with five recipes on Darcy flow, elasticity and pipe flow, and run each for up to 256 loops. In all 20 combinations of recipe and test setting, no depth beyond the training maximum lowers mean error. Hidden-state updates still shrink roughly as 1/k, so a small relative update does not indicate a better answer. On Darcy flow, a deep equilibrium Fourier neural operator (FNO-DEQ) run for five steps has 57 to 76% lower error than the best looped recipe, at 8% of its estimated forward compute. Sharing also costs accuracy. In the released Transolver++ code, alternating two blocks over eight calls removes 71% of the parameters and raises elasticity error from 1.69% to 2.51%. Probes and interventions on the unshared model show that its second block already encodes stress far from the hole, and that later blocks refine it. These results cover small benchmarks with three training seeds per model. They support weight sharing as a way to save parameters, and give no support for extra loops at test time.

## 1. Introduction

Neural surrogates approximate the map from a PDE's inputs, such as a mesh or a permeability field, to its solution. Classical iterative solvers spend more iterations on harder problems. A looped network could in principle do the same, because its depth is set at inference.

Prior work gives reasons for optimism. Recurrent networks trained on easy puzzles can solve harder ones with more iterations [1, 2], and recurrent-depth language models improve with test-time recurrence [3]. Among neural operators, FNO-DEQ lowers Darcy error with more fixed-point steps until it saturates [4], iterative refinement operators remain stable past their training horizon [5], and self-composed operators trade a little accuracy for fewer parameters [6]. We did not find a test of whether looping a Transolver block helps on PDE instances harder than those seen in training.

We study four questions.

1. Do extra loops at test time lower error, in or out of distribution?
2. Does the answer depend on the training recipe or the PDE?
3. How much accuracy does weight sharing cost at a fixed number of block calls?
4. What does each block contribute to the prediction?

## 2. Methods

### 2.1 Models

Transolver [7] assigns mesh points to a small set of learned slices, applies attention between slices and maps the result back to the points. Transolver++ [8] adds stochastic (Gumbel) slice assignment. Let $e$ be the embedded input, $h_k$ the hidden state after loop $k$ and $B$ one block with its residual connections. All looped models start from $h_0 = e$ and use one of two updates.

$$h_k = B(h_{k-1}) \qquad \text{or, with input re-injection,} \qquad h_k = h_{k-1} + B(h_{k-1} + e) - (h_{k-1} + e)$$

We compare five training recipes, each with the same 128-wide block.

| Recipe | Loops in training | Input re-injection |
|---|---|---|
| LF4 | 4 | No |
| LF4I | 4 | Yes |
| LF8I | 8 | Yes |
| LR | Uniform from 1 to 8, drawn per batch | No |
| LRI | Uniform from 1 to 8, drawn per batch | Yes |

Controls are untied Transolvers with four or eight blocks (U4, U8), a Fourier neural operator (FNO), our adaptations of FNO-DEQ [4] and an iterative refinement operator (IRNO) [5].

### 2.2 Data

| Problem | Input and target | Points | Train / validation / test |
|---|---|---:|---:|
| Darcy flow (generated) | Permeability to pressure | 33 × 33 | 2,000 / 200 / 200 per setting |
| Elasticity | Mesh to stress | 972 | 900 / 100 / 200 |
| Pipe flow | Mesh to horizontal velocity | 33 × 33 | 900 / 100 / 200 |

Darcy fields have two phases, and the ratio of their permeabilities (the contrast) sets the difficulty. Training uses contrasts 2 to 8. Tests go up to 256. Raising contrast from 4 to 256 increases the median conjugate-gradient iterations of a classical solver from 170 to 786. The sharing and layer studies (Sections 3.4 and 3.5) use elasticity with 1,000 training meshes. Separate early studies used the public 32 × 32 Darcy archive [9].

### 2.3 Evaluation

Error is the relative L2 norm $\lVert \hat{u} - u \rVert_2 / \lVert u \rVert_2$ per case in physical units, averaged over four slicing draws, all test cases and three training seeds. Brackets give 95% intervals from a paired bootstrap that resamples training seeds and whole test cases. Validation data chose every checkpoint in the looping studies. The sharing and plasticity studies use the final epoch. The generated-Darcy, elasticity, pipe and plasticity models were trained on NVIDIA B200 GPUs in a cluster. The early Darcy archive studies and the layer analysis ran on an Apple M5 Mac. The thresholds for the first looping study were [written down before its data existed](docs/test-time-looping/protocol.md). The recipe and layer studies are exploratory, and their intervals are not adjusted for multiple comparisons.

## 3. Results

### 3.1 Extra loops do not solve harder Darcy problems

We trained the LRI recipe on easy contrasts and varied its depth at inference. Error is lowest at eight loops, the training maximum, both in distribution and at four times the largest training contrast.

| Test contrast | 1 loop | 4 | 8 | 16 | 32 | 64 | U8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.05% | 3.94% | **3.85%** | 4.28% | 6.07% | 9.73% | 1.54% |
| 32 | 38.45% | 34.13% | **33.78%** | 35.57% | 38.14% | 40.66% | 35.98% |

The prespecified test asked for 32 loops to beat U8 by at least 10% at contrast 32. The estimate was −6.0% [−17.6, +2.8], which contradicts the claim. Feeding the input to attention alone did not change the outcome. That variant's error at contrast 32 rose by 12.1% [7.6, 18.7] from 8 to 32 loops on new geometries. ([LT1 to LT4](docs/test-time-looping/results.md), [follow-up](docs/test-time-looping/followup-results.md))

### 3.2 The result holds across recipes and PDEs

![Hidden-state change and prediction error against inference loops for five recipes on four test settings](output/test-time-looping/recipe-scaling/recipes.png)

*Figure 1. Top: relative hidden-state change multiplied by loop count, where a flat line means 1/k decay. Bottom: prediction error.*

Models trained at a fixed depth are most accurate at exactly that depth. Models trained at random depths are best at 4 to 7 loops. In all 20 settings, every tested depth past the training maximum had higher mean error than the maximum itself.

| Test setting | LF8I, 8 loops | LRI, 8 loops | LF8I, 32 loops | LRI, 32 loops |
|---|---:|---:|---:|---:|
| Darcy, contrast 4 | **2.04%** | 3.83% | 34.89% | 6.16% |
| Darcy, contrast 32 | **25.91%** | 34.80% | 56.96% | 39.46% |
| Elasticity | **4.35%** | 10.85% | 63.16% | 27.33% |
| Pipe flow | **1.51%** | 3.89% | 40.89% | 6.28% |

Random-depth training makes a model more tolerant of extra loops, at the cost of accuracy at the intended depth. ([Details](docs/test-time-looping/recipe-scaling.md))

**Small updates do not mean convergence.** The relative update $\lVert h_k - h_{k-1} \rVert / \lVert h_{k-1} \rVert$ decays as $k^{-\beta}$ with $\beta$ between 0.94 and 1.14 across recipes. Between loops 64 and 256 the absolute update barely changes (0.97 to 1.14 times), while the state norm grows 3.8 to 5.1 times. The ratio shrinks because the state grows. A stopping rule based on it would report progress while error rises.

### 3.3 Iterative baselines are stronger on Darcy flow

| Model | Parameters | GFLOPs per case | Contrast 4 | Contrast 32 |
|---|---:|---:|---:|---:|
| Looped Transolver (LF8I), 8 loops | 137,418 | 2.389 | 2.04% | 25.91% |
| Untied Transolver (U8) | 854,729 | 2.389 | 1.51% | 37.05% |
| FNO | 595,649 | 0.022 | 1.07% | 13.82% |
| IRNO, 6 refinements | 1,132,994 | 0.940 | 0.75% | 13.41% |
| FNO-DEQ, 5 steps | 1,065,729 | 0.195 | **0.49%** | **11.24%** |

The looped model uses 84% fewer parameters than U8 at the same forward cost. Every FNO-based model is more accurate than both Transolvers here. Running FNO-DEQ for five steps instead of 32 was 6.3 to 6.5 times faster on a CPU, with mean error within 1.2% of the 32-step error in all 11 test settings. ([Comparison](docs/test-time-looping/allocation-results.md), [latency](docs/test-time-looping/followup-results.md))

The earlier studies on the public Darcy archive agree. A shared model shrank from 36,326 to 9,830 parameters with 0.70% higher error [−0.00, +1.78], but a single call of the same block was equally accurate and faster. A compact U-Net was both the fastest and the most accurate of 18 configurations. ([Width](docs/parameter-reduction-results.md), [depth](docs/scaled-experiment-results.md), [latency](docs/latency-pareto-results.md))

### 3.4 Sharing blocks costs accuracy

![Unique parameters and test error for four sharing patterns](output/test-time-looping/sharing/elasticity500/sharing.png)

*Figure 2. Each letter is an independent block. Every model makes eight block calls.*

We trained the unmodified public Transolver++ code on elasticity with four sharing patterns.

| Pattern | Parameters | Test error | Change from untied |
|---|---:|---:|---:|
| ABCDEFGH | 591,305 | **1.691%** | Reference |
| ABCDABCD | 312,997 | 2.476% | +46.5% [36.9, 53.5] |
| ABABABAB | 173,843 | 2.514% | +48.7% [39.9, 59.2] |
| AAAAAAAA | 104,266 | 2.812% | +66.3% [63.3, 69.6] |

No pattern met the 2% margin. At epoch 100 the two-block model had the lower validation error, so a short run would have suggested the opposite. The published Transolver++ error on this benchmark is 0.52% [8]. Its training code for elasticity is not public, so we compare only against our own untied model. ([Details](docs/test-time-looping/direct-sharing.md))

### 3.5 Early blocks carry the geometry and later blocks refine the stress

![Linear readout of geometry and stress after each block](output/test-time-looping/sharing/layers/probes.png)

*Figure 3. Variation explained by a linear readout of the hidden state at 148 sites whose coordinates are the same in every mesh.*

Elasticity meshes differ in the shape of a central hole. At 148 sites the coordinates never change, so the input at those points says nothing about the mesh. Anything a probe recovers there must have arrived through attention.

- **Probing.** After block 2, a linear readout explains 72.0% [66.6, 78.6] of held-out stress variation at these sites, against 33.7% for an untrained network. After block 8 it explains 97.2%.
- **Patching.** Copying one mesh's hidden state after block 2 into another moves the prediction toward the donor's true stress. Squared error against the donor falls by 69.2% [62.9, 75.1].
- **Weakening.** Shrinking block 1's update by 5% raises error from 1.69% to 2.45%, the largest effect of any block. Block 5 matters least.

The model therefore uses a geometry-dependent signal early. The patch moves all 128 channels, so it does not show that any one channel encodes stress. ([Details](docs/test-time-looping/layer-results.md))

### 3.6 Duplicated test cases flatter a benchmark

All 80 test cases in the standard plasticity split copy training cases, as others had [already reported](docs/test-time-looping/literature-survey.md#1e-benchmark-hygiene-c6). The same U8 models scored 0.694% on copies and 0.968% on distinct cases, a ratio of 1.40 [1.27, 1.54]. This fell short of the prespecified 1.5, so we call the size of the effect inconclusive. ([Details](docs/test-time-looping/followup-results.md#lt7-plasticity-and-duplicated-cases))

## 4. Discussion

A looped Transolver appears to learn a computation of a given length, and not an iteration toward the solution. Fixed-depth models are sharply tuned to their training depth, and random-depth models trade accuracy for a flatter curve. FNO-DEQ is trained to reach a fixed point and behaves differently, with error that levels off after a few steps. This suggests that training for a fixed point matters more than weight sharing alone, although the two models also differ in architecture, so we have not isolated the cause.

For practice, train and run a looped Transolver at one fixed depth, and use it where parameter storage is the constraint. Where arithmetic cost or accuracy matters on regular grids, start with an FNO or FNO-DEQ.

We also tested whether early hidden-state dynamics predict which inputs deserve more loops, on these surrogates and on two looped language models. The result was [inconclusive](docs/test-time-looping/allocation-results.md).

## 5. Limitations

- Three training seeds per model limit the precision of every interval.
- The problems are small, with at most 1,089 points in training. We did not test the 85 × 85 Darcy benchmark or industrial meshes.
- The layer analysis covers one dataset and is exploratory.
- High contrast also moves inputs outside the training range, so difficulty and distribution shift are not separated.
- FNO-DEQ and IRNO are our adaptations of the published methods. FLOPs are estimates and do not establish speed on a GPU.
- Studies planned on five standard benchmarks and on aircraft meshes were conditional on a positive result in Section 3.1, and were not run. A study of which blocks to share is implemented but not run.

## 6. Reproducing the results

The code needs Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked --with pytest python -m pytest -q
```

Some tests skip unless optional packages are installed. These commands rebuild the tables in Sections 3.2 and 3.5 from the saved measurements, with no GPU, data or checkpoints.

```bash
uv run --locked python scripts/recipe_accuracy.py          # error at every depth
uv run --locked python scripts/analyze_recipe_scaling.py   # hidden-state updates
uv run --locked --with timm --with torchvision==0.29.2 python scripts/analyze_layers.py   # interventions, probes, patching
```

Each linked write-up gives the commands for training and for its other analyses. Checkpoints, training data and raw run folders are about 33 GB and are not in the repository.

```
looped_transolver/   models, data, training runners and analyses
configs/             settings for every experiment
scripts/             measurement, analysis and plotting, listed by study in scripts/README.md
tests/               unit tests
docs/                protocols and full write-ups, indexed in docs/README.md
output/              saved measurements and figures, described in output/README.md
workloads/           GPU job scripts and dataset staging
budgets/             compute estimates from the original plan
third_party/         pinned Transolver and Transolver++ model code, MIT licensed
```

Analysis and writing were AI-assisted.

## References

1. Schwarzschild et al. [Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks](https://arxiv.org/abs/2106.04537). NeurIPS 2021.
2. Bansal et al. [End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking](https://arxiv.org/abs/2202.05826). NeurIPS 2022.
3. Geiping et al. [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171). NeurIPS 2025.
4. Marwah et al. [Deep Equilibrium Based Neural Operators for Steady-State PDEs](https://arxiv.org/abs/2312.00234). NeurIPS 2023.
5. Liu et al. [Iterative Refinement Neural Operators are Learned Fixed-Point Solvers](https://arxiv.org/abs/2605.24041). 2026.
6. He, Liu and Xu. [Self-composing neural operators for high-frequency and multiscale PDE surrogates](https://arxiv.org/abs/2508.20650). 2025.
7. Wu et al. [Transolver: A Fast Transformer Solver for PDEs on General Geometries](https://proceedings.mlr.press/v235/wu24r.html). ICML 2024.
8. Luo et al. [Transolver++: An Accurate Neural Solver for PDEs on Million-Scale Geometries](https://proceedings.mlr.press/v267/luo25o.html). ICML 2025.
9. NeuralOperator Team. [Darcy Flow Dataset v2](https://zenodo.org/records/12784353). CC BY 4.0.

The [literature survey](docs/test-time-looping/literature-survey.md) covers related work in more depth.
