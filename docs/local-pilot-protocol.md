# Local Darcy feasibility pilot

Registered locally before training on 2026-11-30. Status: Planned until the run
artifacts exist. This implements the compact study; it is a separate, smaller
feasibility test, not the published Darcy benchmark or compact C1 confirmation.

## Question and users

Does full block sharing retain useful prediction quality in a small Transolver++
while reducing stored parameters and optimizer state? Researchers deploying
parameter-constrained neural PDE surrogates can use this protocol to separate
compression from the value of additional block applications.

Prior work: the repository's [research plan](research-plan.md),
[compact pilot](compact-pilot.md), and [pinned source notes](sources.md).
There are no earlier local model runs. These are local experiment files.

## Frozen setup

`configs/local-pilot.json` is the executable specification. One job runs nine
training trials: three arms at seeds 0, 1, 2, each for 30 epochs. All arms use
width 64, four heads, 32 slices, MLP expansion two, float32, batch eight, Adam
at maximum learning rate 0.001, per-update OneCycle scheduling with exactly
240 updates, gradient clipping at norm one, and attention/MLP checkpointing.
No hyperparameter search or additional seeds is included. CPU with four
threads is the initial local-device configuration; device profiling may set
the device before launch, with the choice recorded in the frozen config.

One lever changes weight sharing: `unique_blocks` is four for U4 and one for
S1x4 at four applications. U1 has one block and one application, a separate
compute control. No depth signals, input reinjection, adapters, or distillation.
Every application recomputes slices. The head is outside the repeated blocks
for every arm. The canonical U4 initialization supplies the same embedding,
head, and first block to every matched-seed arm. Remaining U4 blocks have
independent initial weights. Arm execution order rotates by seed.

The generated data solve `-div(a grad u)=1` on the unit square, with zero
Dirichlet boundaries, harmonic face coefficients, a five-point conservative
discretization, and coefficient values 3/12 obtained by thresholding a smoothed
Gaussian field. Grid is 17×17. A fixed generator seed 20261130 creates 64
training, 16 validation, and 16 held-out test cases. Every solve must have
relative linear-system residual below 1e-10. Input coefficient and output
solution are normalized pointwise using only training cases. Coordinates are
included. This generator differs from the published Darcy data distribution.

The local job selects each checkpoint by lowest validation mean per-case
relative L2, measured in physical units. Each evaluation averages four fixed
Gumbel RNG seeds 1001–1004. RNG state is restored after evaluation; no seed
is reset inside a block. Matched-seed arms use the same per-epoch shuffle.
The held-out test split is reserved and is not evaluated in this screen.

## Predictions and decision rules, stated before training

The deterministic prediction is a reduction in total trainable parameters
from 117,461 to 36,326 (69.07%). The optimizer's active tensor storage should
also shrink. This excludes activation-memory savings, which sharing does
not guarantee.

The exploratory accuracy hypothesis is that S1x4 is no more than 2% worse
than U4 in mean validation relative L2. The refinement hypothesis is that
S1x4 improves on U1 by at least 5% in relative error. These are hypotheses,
not promised outcomes. Both depend on whether a 30-epoch local run learns.

- Supports the exploratory compression target: parameter reduction at least
  50% and the upper 95% bound on relative error degradation at most 2%.
- Contradicts that target in this pilot: the lower 95% bound on degradation
  exceeds 2%. Failure to achieve a 5% S1x4-over-U1 gain does not support the
  additional-repeat benefit; report its interval separately.
- Inconclusive: intervals cross the threshold, the untied control does not
  improve on its initial validation error, or numerical/infrastructure
  problems prevent a fair comparison. Report all runs; do not extend training
  or add seeds based on the sign of the result.

Report an exploratory paired hierarchical 95% bootstrap interval with 5,000
replicates over seed pairs and whole cases, averaging stochastic draws first.
Validation checkpoint selection and only three independent training seeds
limit inference. No confirmatory accuracy or noninferiority claim follows.

## Measurement and evidence

Record unique trainable parameters, weights-only checkpoint bytes, optimizer
tensor bytes, per-update and total training time, and batch-one inference
median/p10/p90 over 15 repetitions after three warmups. Synchronize the device
for timing. CUDA peak memory is recorded when available; CPU/MPS current
allocation is not a peak and cannot substantiate activation-memory savings.
Training time includes host-to-device copies and synchronized optimizer
updates; inference excludes transfer. FLOPs are not measured: equal four-call
depth is the architectural compute control, not an exact FLOP match.

Save split indices, dataset SHA256, exact configuration, library versions,
upstream revision, local source hashes and source snapshot, per-epoch curves,
per-draw and per-case validation errors, best weights, final training state,
and per-trial results. Exclude no completed trial. Nonfinite losses fail the
job and remain visible as failures; infrastructure errors must be explained
before any rerun. No test data is used for selection.

## Run from the repository root

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m looped_transolver generate --output data/local-darcy.npz
uv run --locked python -m looped_transolver count
uv run --locked python -m looped_transolver run --config configs/smoke.json
uv run --locked python -m looped_transolver run --config configs/local-pilot.json
uv run --locked python -m looped_transolver analyze --run runs/local-pilot
```

Generation and training refuse to overwrite existing outputs. If the dataset
already exists, skip generation. A failed job needs a new output path and a
recorded reason; completed arms are never silently replaced. `best.pt` holds
weights; `last.pt` also holds the final optimizer, scheduler and normalization.
Automatic interrupted-training resume is not implemented.

Before the nine-trial pilot, run the two-arm smoke specification from this
documentation and check both result files, finite gradients, and all eight
updates per arm. The smoke run is engineering validation, excluded from the
three-seed accuracy comparison. Unit tests independently compare outputs and
training gradients against the pinned upstream reference and verify gradient
accumulation across shared applications.

For the future published benchmark, place the standard FNO Darcy MATLAB files
`piececonst_r421_N1024_smooth1.mat` and
`piececonst_r421_N1024_smooth2.mat` in `data/darcy/` after obtaining them under
their original terms. `configs/compact-darcy.json` trains on 900 cases, reserves
100 validation cases from the first 1,000 training-pool cases, and uses stride
five (421→85). The screen never reads the test file. Full benchmark training
and test evaluation remain Planned; no test-evaluation CLI is implemented yet.
