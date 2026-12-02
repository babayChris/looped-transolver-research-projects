# Local looped Transolver++ pilot results

Completed 2026-11-30 on the owner's Apple M5 Mac, using CPU float32 with four
threads. Nine training trials ran under the [frozen local protocol](local-pilot-protocol.md).
No paid hardware or published benchmark data were used.

## What changed our view

Full block sharing achieved the expected storage reduction and similar
validation error to four untied blocks in this small setting. However, the
one-block shallow model performed at least as well on average with the same
parameter count and substantially less execution time. The local evidence
supports compression; it does not establish a benefit from repeated refinement.

## Results

The dataset consists of 64 training and 16 validation Darcy cases on a 17×17
grid, with 16 additional cases held out and never evaluated. Each arm trained
for 30 epochs at seeds 0, 1, 2. Values below average each seed's checkpoint
selected using validation error; the primary metric is mean per-case relative
L2 in physical units, averaging four fixed stochastic evaluation draws.

| Arm | Unique parameters | Block calls | Validation relative L2 | Weights checkpoint | Optimizer tensors | Mean training seconds | Median batch-one inference ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| U4, untied | 117,461 | 4 | 0.175675 | 498,495 bytes | 938,028 bytes | 7.92 | 2.53 |
| S1×4, shared | 36,326 | 4 | 0.175756 | 155,083 bytes | 288,684 bytes | 7.42 | 3.14 |
| U1, shallow | 36,326 | 1 | 0.174334 | 155,083 bytes | 288,684 bytes | 2.45 | 0.70 |

S1×4 reduced unique parameters by **69.07%**, weights-only checkpoint bytes by
**68.89%**, and active optimizer tensor bytes by **69.22%** relative to U4.
The unused upstream condition embedding has parameters but no optimizer state
for Darcy. These figures do not measure activation-memory savings.

Relative error improvement is `1 - intervention_error / control_error`:

| Comparison | Relative error improvement | Exploratory paired 95% interval |
|---|---:|---:|
| S1×4 versus U4 | −0.046% | [−1.702%, +1.749%] |
| U1 versus U4 | +0.764% | [−1.197%, +2.749%] |
| S1×4 versus U1 | −0.816% | [−1.771%, +0.237%] |

The exploratory compression target passes its predeclared screen: the
upper bound on S1×4 degradation is 1.702%, below 2%, with more than 50%
parameter reduction. The proposed 5% benefit over U1 is contradicted within
this pilot's interval. Neither result establishes a benchmark-level
noninferiority or architectural superiority claim.

All models improved over their initial validation errors. A **post-hoc**
diagnostic predicting the pointwise training-set mean solution gave validation
relative L2 **0.232246**, so the trained models beat that simple baseline.
This diagnostic was not used to select checkpoints or alter the run budget.

## Measurement limits and correctness

Intervals use 5,000 paired hierarchical bootstrap replicates over the three
training-seed pairs and whole validation cases, averaging stochastic draws
first. Three seeds, 16 validation cases, and validation-selected checkpoints
make these intervals exploratory. This is generated data, not the published
85×85 benchmark. The models share fixed training settings; shallow U1
intentionally uses less compute. Exact FLOPs were not measured.

Batch-one latency uses 15 synchronized repetitions after three warmups and
excludes input transfers. The table reports the median of per-seed medians.
These short local CPU timings are noisy and do not establish a hardware-wide
speed ranking; sharing has no demonstrated latency advantage here. CPU peak
memory was not measured. The nine trials took **53.36 seconds** of timed
training and **71.11 seconds** of timed trial wall time; this excludes setup,
initial validation, separate smoke checks and the final bootstrap analysis.

All nine trials completed: 240 optimizer updates each, 2,160 total. No failed
or excluded trials, nonfinite checkpoints, or infrastructure errors occurred.
Generated linear-system residuals were at most 1.19×10⁻¹⁴. Twelve unit tests
passed, including upstream output/gradient equivalence, checkpoint RNG
preservation, tied-gradient accumulation, normalization and split isolation,
benchmark adapter behavior, and the relative-error calculation. A separate
two-arm, one-epoch smoke run preceded the full suite and is excluded here.

## Evidence and reproduction

All raw artifacts remain in `runs/local-pilot/`: `summary.json`, `results.json`,
`diagnostics.json`, `config.json`, `data-manifest.json`, `code-identity.json`,
the exact training-source snapshot, and nine arm/seed folders with manifests,
per-epoch histories, per-case/per-draw errors, best weights and final states.
Raw training outputs and generated data are gitignored; they are local files,
not a remote experiment registry. The summary and diagnostics are also copied
to `output/local-pilot/` for a compact inspectable record.

The generated dataset SHA256 is
`a68d813c720597e5a9238d0dcb5c6e5595a245f0114291d1b046774ca95a4696`.
The frozen protocol SHA256 is
`ccad69f75c0592fe81bfa025fd470a42a7f015bdaa02a84db88bf0e2fc721cf4`.
Training source hashes and a source snapshot preserve the dirty working-tree
implementation used for every trial; no commit is claimed for these new files.

```bash
uv run --locked python -m looped_transolver analyze --run runs/local-pilot
uv run --locked python scripts/audit_pilot.py --run runs/local-pilot
```

The audit checks trial completeness, update counts, data identity, source
snapshot hashes, finite weights and evaluation draws. It reproduces the
post-hoc training-mean diagnostic without accessing test cases.

## Next decision

Keep U1 in every follow-up. The next useful study is the already scoped
published-data Darcy screen with a larger training pool and its fixed
100-epoch budget, preserving the three-arm comparison. If repeating the
block still fails to improve over U1, parameter compression alone does not
justify the repeated execution. That benchmark run remains Planned; this
pilot did not silently increase its budget or launch follow-up training.
