# When Does Looping Help? Weight-Tied Depth in Transolver Surrogates for PDEs

**Christopher Babayan** · Results through 26 December 2026 · Related work updated January 2027

A looped transformer applies the same block again and again, so you can make it deeper at inference without adding parameters. Language models have used this to spend more compute on harder inputs [8]. This project asks whether the same trick helps Transolver [5] and Transolver++ [6], transformers that predict solutions to partial differential equations (PDEs).

## Main findings

1. **Extra loops did not help.** Looped Transolvers trained with up to 8 loops never improved on average past their training depth, even on harder Darcy problems. This held for all 20 combinations of training recipe and test setting.
2. **Small updates did not mean convergence.** The relative change per loop kept shrinking while the error grew, so it is a poor signal for when to stop.
3. **Plain block sharing cost accuracy on elasticity.** Reusing two blocks four times removed 71% of the parameters and raised error from 1.69% to 2.51%. CONO [1] found the opposite on other PDEs, in a setup that feeds the input back in on each pass.
4. **Stress information appears early.** In the unshared model, block 2 already encodes stress far from the hole, and later blocks refine it.

These are small benchmarks with three training seeds per model. The findings apply to the setups below, not to looped PDE models in general.

## Results

Errors are relative L2, averaged over test cases and seeds. Brackets are 95% bootstrap intervals.

### Extra loops

![Hidden-state change and prediction error against inference loops for five recipes on four test settings](output/test-time-looping/recipe-scaling/recipes.png)

*Top: relative hidden-state change multiplied by loop count, where a flat line means 1/k decay. Bottom: prediction error.*

I trained 45 looped models with five recipes on Darcy flow, elasticity and pipe flow, then ran each for up to 256 loops. The recipes used 4 loops, 8 loops, or a random number from 1 to 8, and three of the five added the input back on each loop. The table compares two of those three.

| Test setting | Trained at 8, run at 8 | Trained at 8, run at 32 | Trained at 1–8, run at 8 | Trained at 1–8, run at 32 |
|---|---:|---:|---:|---:|
| Darcy, contrast 4 | **2.04%** | 34.89% | 3.83% | 6.16% |
| Darcy, contrast 32 | **25.91%** | 56.96% | 34.80% | 39.46% |
| Elasticity | **4.35%** | 63.16% | 10.85% | 27.33% |
| Pipe flow | **1.51%** | 40.89% | 3.89% | 6.28% |

Contrast is the ratio between the two permeabilities in a Darcy problem. Training used contrasts 2 to 8, so contrast 32 is a harder, unseen case.

- Models trained at a fixed depth were most accurate at exactly that depth.
- Random-depth training made models more tolerant of extra loops but less accurate at 8.
- Between loops 64 and 256, the size of each update barely changed while the hidden state grew 3.8 to 5.1 times. The relative update shrank only because the state grew.

Details: [recipes and PDEs](docs/test-time-looping/recipe-scaling.md), [harder Darcy problems](docs/test-time-looping/results.md)

### Comparison with other models on Darcy flow

| Model | Parameters | GFLOPs per case | Contrast 4 | Contrast 32 |
|---|---:|---:|---:|---:|
| Looped Transolver, 8 loops | 137,418 | 2.389 | 2.04% | 25.91% |
| Transolver, 8 separate blocks | 854,729 | 2.389 | 1.51% | 37.05% |
| FNO | 595,649 | 0.022 | 1.07% | 13.82% |
| IRNO, 6 refinements | 1,132,994 | 0.940 | 0.75% | 13.41% |
| FNO-DEQ, 5 steps | 1,065,729 | 0.195 | **0.49%** | **11.24%** |

On this 33 × 33 grid, every model based on a Fourier neural operator (FNO) beat both Transolvers. FNO-DEQ [3] and IRNO [7] are my adaptations of the published methods. The ranking may not carry over: CONO [1] reports Transolver ahead of both FNO and FNO-DEQ on an 85 × 85 Darcy benchmark.

Details: [comparison](docs/test-time-looping/allocation-results.md), [latency](docs/test-time-looping/followup-results.md)

### Sharing blocks

![Unique parameters and test error for four sharing patterns](output/test-time-looping/sharing/elasticity500/sharing.png)

*Each letter is a separate block. Every model makes eight block calls.*

| Pattern | Parameters | Elasticity error | Change |
|---|---:|---:|---:|
| ABCDEFGH | 591,305 | **1.69%** | Reference |
| ABCDABCD | 312,997 | 2.48% | +46.5% [36.9, 53.5] |
| ABABABAB | 173,843 | 2.51% | +48.7% [39.9, 59.2] |
| AAAAAAAA | 104,266 | 2.81% | +66.3% [63.3, 69.6] |

These models reuse blocks and change nothing else: the input is not added back, and the model is not told which pass it is on. The unshared baseline (1.69%) is also weaker than the published 0.52%, whose elasticity training code is not public.

Details: [sharing study](docs/test-time-looping/direct-sharing.md)

### What each block does

![Linear readout of geometry and stress after each block](output/test-time-looping/sharing/layers/probes.png)

*Share of variation explained by a linear readout at 148 points whose coordinates are the same in every mesh.*

Elasticity meshes differ in the shape of a central hole. At these 148 points the coordinates never change, so anything a readout recovers there must have arrived through attention.

- **Reading the hidden state.** After block 2, a linear readout explains 72% of stress variation, against 34% for an untrained network. After block 8 it explains 97%.
- **Swapping it.** Copying the block 2 hidden state from one mesh into another cuts squared error against the donor mesh's true stress by 69% [63, 75].
- **Weakening a block.** Shrinking block 1's update by 5% raises error from 1.69% to 2.45%, the largest effect of any block.

This analysis is exploratory and covers one dataset. Details: [layer study](docs/test-time-looping/layer-results.md)

### Smaller studies

- **Duplicated test data.** All 80 cases in the standard plasticity test set copy training cases, as [others had reported](https://github.com/neuraloperator/Geo-FNO/issues/17). The same models scored 0.69% on copies and 0.97% on distinct cases. ([Details](docs/test-time-looping/followup-results.md#lt7-plasticity-and-duplicated-cases))
- **Choosing loops per input.** Early hidden-state changes did not reliably show which inputs deserve more loops. ([Details](docs/test-time-looping/allocation-results.md))
- **Early Darcy studies.** Shared models saved parameters, but a compact U-Net was both faster and more accurate. ([Width](docs/parameter-reduction-results.md), [depth](docs/scaled-experiment-results.md), [latency](docs/latency-pareto-results.md))

## How this fits with other work

**Looping can help other PDE models.** RecurrSim [2] loops FNO and transformer models trained at random depths, often with many more loops than here. Its error falls with more loops and then levels off. FNO-DEQ [3], trained to reach a fixed point, also improves with more steps and then levels off. The models here were trained with at most 8 loops, and I have not tested whether longer training depths would change the result. I found no earlier test of extra loops in a looped Transolver.

**Sharing can help Transolver too.** CONO [1] also applies two blocks for four passes. Even without its correction network, its shared Transolver had lower mean error than eight separate blocks on Darcy, Poisson and Allen–Cahn. Unlike the models in my sharing study, it feeds the input back in and marks each pass. The data and training also differ, so the cause is still open.

**Geometry may be kept or lost with depth.** Xia and Aviles-Rivero [4] report that Transolver loses track of the domain shape in deeper layers. Here, a readout of the hole's geometry improves with depth, from 82% after block 2 to 92% after block 8. The two studies use different data and different probes.

The [literature survey](docs/test-time-looping/literature-survey.md), dated 7 December 2026, covers more work but predates CONO and does not include RecurrSim or [4].

## Limitations

- Three training seeds per model limit the precision of every interval.
- The problems are small, with at most 1,089 points in training.
- High contrast is both harder and outside the training range, so the two effects are not separated.
- The recipe and layer studies are exploratory, with no correction for multiple comparisons.
- FLOPs are estimates and do not establish speed on a GPU.

Most models were trained on NVIDIA B200 GPUs in a cluster. The early Darcy studies and the layer analysis ran on an Apple M5 Mac. Analysis and writing were AI-assisted.

## Reproducing the results

You need Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked --with pytest python -m pytest -q
```

Some tests skip unless optional packages are installed. These commands rebuild the loop and layer results from saved measurements, with no GPU, data or checkpoints.

```bash
uv run --locked python scripts/recipe_accuracy.py          # error at every depth
uv run --locked python scripts/analyze_recipe_scaling.py   # hidden-state updates
uv run --locked --with timm --with torchvision==0.29.2 python scripts/analyze_layers.py   # layer analysis
```

Each linked write-up gives its training commands. Checkpoints, training data and raw runs are about 33 GB and are not included.

| Folder | Contents |
|---|---|
| `looped_transolver/` | Models, data, training and analysis code |
| `configs/` | Settings for every experiment |
| `scripts/` | Measurement and plotting, [listed by study](scripts/README.md) |
| `docs/` | Protocols and full write-ups, [indexed here](docs/README.md) |
| `output/` | Saved measurements and figures, [described here](output/README.md) |
| `tests/` | Unit tests |
| `workloads/` | GPU job scripts and dataset staging |
| `budgets/` | Compute estimates from the original plan |
| `third_party/` | Transolver and Transolver++ model code, MIT licensed |

## References

1. Tang et al. [CONO: Chain of Neural Operators](https://arxiv.org/abs/2612.38825). 2026.
2. Abdul Majid, Sittoni and Tudisco. [Test-Time Accuracy-Cost Control in Neural Simulators via Recurrent-Depth](https://www.iclr.cc/virtual/2026/poster/10009265) (RecurrSim). ICLR 2026.
3. Marwah et al. [Deep Equilibrium Based Neural Operators for Steady-State PDEs](https://arxiv.org/abs/2312.00234) (FNO-DEQ). NeurIPS 2023.
4. Xia and Aviles-Rivero. [Do Neural Operators Forget Geometry? The Forgetting Hypothesis in Deep Operator Learning](https://arxiv.org/abs/2605.05862). 2026.
5. Wu et al. [Transolver: A Fast Transformer Solver for PDEs on General Geometries](https://proceedings.mlr.press/v235/wu24r.html). ICML 2024.
6. Luo et al. [Transolver++: An Accurate Neural Solver for PDEs on Million-Scale Geometries](https://proceedings.mlr.press/v267/luo25o.html). ICML 2025.
7. Liu et al. [Iterative Refinement Neural Operators are Learned Fixed-Point Solvers](https://arxiv.org/abs/2605.24041) (IRNO). ICML 2026.
8. Geiping et al. [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171). NeurIPS 2025.
9. NeuralOperator Team. [Darcy Flow Dataset v2](https://zenodo.org/records/12784353), used in the early Darcy studies. CC BY 4.0.
