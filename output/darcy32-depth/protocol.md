# Scaled looped Transolver++ experiment protocol

Frozen before training, 2026-11-30. Local experiment registration; no
paid resource. User budget: about 15–30 minutes on this Mac. An
independent two-arm GPU smoke check precedes these suites. Runtime estimates
are profiled, not guaranteed; incomplete trials cannot be reported as complete.

## Research question, audience and prior evidence

Does repeated shared-block computation become useful with longer training,
more data and deeper execution? Neural-operator researchers can use the
comparison to decide whether additional applications earn their compute.
The previous nine-trial local pilot found S1×4 and U4 similar at about 0.176
validation relative L2, while U1 was slightly better at 0.174. Search covered
the existing local plan, run and results folders.

## Fixed methods and sequence

All arms retain width 64, four heads, 32 slices, MLP ratio two, float32, Adam
max LR 0.001, exact-update OneCycle scheduling, gradient clipping at one,
activation checkpointing and independent Gumbel draws per call. Four evaluation
seeds are 1001–1004. Both suites use fresh training seeds 10, 11, 12 on Apple
M5 MPS with four host threads and batch eight. Input/output normalization uses
training cases only. Test cases are not used for training or selection. Within
a suite every shared parameter, embedding and head is initialized from a
canonical untied model with the maximum unique block count (minimum four).
Arm order rotates by seed. No seed selection or result-dependent extension.

Stage L (`configs/local-long.json`) keeps the original 17×17 generated data,
64 training and 16 validation cases. U4, S1×4 and U1 train for 300 epochs:
2,400 updates each, ten times the earlier budget. This is nine new trials,
not continuation of selected old checkpoints. Validate at epoch one, every
ten epochs, and the final epoch; save final training states every 25 epochs.
Comparison with the original pilot changes training horizon, seed set,
device, validation cadence and LR horizon, so cross-study differences cannot
be attributed to epochs alone. The within-suite architecture comparison
holds those settings fixed.

Stage D (`configs/darcy32-depth.json`) uses the official NeuralOperator Team
Darcy data, Zenodo record [12784353 v2](https://zenodo.org/records/12784353),
licensed CC BY 4.0. Download only `darcy_32.tgz` (published MD5
`24c0033f0c0b75f3df546073111ae154`). Inputs are binary-encoded coefficient
fields; binary values are affinely recoded to positive 1/2 before train-only
standardization, which makes this recoding immaterial to the model input.
Those levels are not claimed as physical permeability values.

Pre-Stage-D import inspection found the official file stores binary x as
float32 (not bool), and y in archive target units whose original physical
calibration has not been independently verified. The adapter detects binary
values independently of dtype. Stage D errors are evaluated after reversing
our normalization, in **archive target units**, and must not be compared
numerically to Stage L's generated physical solutions as the same metric scale.
This clarification precedes every Stage D trial; it does not change Stage L.

Use the first 1,000 training-pool cases; a fixed NumPy seed-42 permutation
reserves 100 validation cases, then selects the first 384 remaining cases
for training. Remaining training-pool cases are unused. The separate official
test file stays unopened until all trials finish. Six arms, U1, S1×2, S1×4,
S1×8, U4, U8, train for 40 epochs (1,920 updates each). Validate at epoch one,
every five epochs, and the final epoch; save training states every ten epochs.
This is 18 trials. It has six times the original training cases, 3.54 times
the points per case and eight times the updates per trial. The change from
the generated-data pilot is a **combined design**, including data provenance
and mesh, so their individual effects are not identifiable. Within Stage D,
data and budgets are held fixed while depth and sharing are compared.

## Levers, controls and coverage

| Mechanism | Configuration | Isolated comparisons | Exclusions |
|---|---|---|---|
| Repeated computation at fixed parameters | S1×2, S1×4, S1×8 versus U1 | Stage D trains all four from scratch | No post-training loop extrapolation |
| Sharing at matched block-call depth | unique blocks one versus four/eight | S1×4 versus U4; S1×8 versus U8 | Equal calls approximate, not exact FLOPs |
| Longer training horizon | epochs 30→300 | Stage L compares all three architectures at 300 | Cross-study seeds/device/cadence also differ |
| Data/mesh scale interaction with depth | local-generated versus public-data suite | Architecture controls in both suites | Sample count, provenance and mesh not isolated |

Input reinjection, depth embeddings, wider models, two-block cycles, adaptive
stopping, optimizer sweeps, the 85×85 original benchmark and cross-PDE transfer
remain out of scope. U1 and untied matched-depth controls are mandatory.

## Predictions and decision rules, before training

Primary hypothesis: S1×8 improves mean relative L2 over U1 by at least 5% on
the public-data suite. Supports: observed improvement at least 5% and paired
95% interval lower bound above zero. Contradicts the targeted magnitude in
this setting: interval upper bound below 5%. Inconclusive: interval includes
5% without satisfying support, control fails to learn, or infrastructure or
numerical problems invalidate comparison. Report all arms and all seeds.

Secondary compression hypothesis: a shared model uses at most 50% of its
matched-depth untied control's parameters with at most 2% error degradation.
Supports the exploratory screen if the upper 95% degradation bound is at
most 2%; contradicts if the lower bound exceeds 2%; otherwise inconclusive.
S1×8-versus-S1×4 and S1×4-versus-S1×2 describe the depth trend. Comparisons
are exploratory and unadjusted for multiplicity; do not select a favorable
depth and claim confirmation on its validation score.

## Metrics, uncertainty and held-out evaluation

Primary metric is mean per-case relative L2 after reversing our normalization
(generated solution units for Stage L, archive target units for Stage D). Select checkpoints
on validation only, averaging the four declared evaluation draws. Report all
seed results and 5,000 paired hierarchical bootstrap replicates over seed pairs
and independent whole cases. Three seeds limit interval reliability. Report
parameter and checkpoint size, active optimizer storage, training time,
single-forward batch-one latency and device memory measurement limits.
No activation-memory reduction or exact compute equivalence is assumed.

After all Stage D trials finish, evaluate **all six arms and all three seeds**
once on the first 200 cases of the official test file using each trial's
validation-selected checkpoint and training-only normalization. Use the same
four stochastic evaluation seeds. Report all test comparisons, particularly
the predeclared primary S1×8-versus-U1 comparison; no retraining follows these
test results in this study. Validation findings remain exploratory even if
test error is consistent. A train-mean predictor provides a declared diagnostic.

## Evidence, error handling and budget

Save immutable protocol/config snapshots and SHA256s before each suite,
data file checksums and split identities, source snapshots and code hashes,
library/device versions, learning curves, per-draw/per-case errors, best
weights and final optimizer states. No failed or excluded trial is silently
replaced. Nonfinite loss/gradient fails the run; record the defect separately
from architectural error. Interrupted suites remain incomplete. A rerun must
have a distinct output path and documented reason. Exact FLOPs are not
measured. GPU runtime is local MPS, not rental billing.

Measured random-input S1×4 optimizer-update times were about 0.033 seconds
for batch eight at approximately 32×32 points, compared with 0.069 on CPU.
Batch 16/32 was less efficient here, so batch eight is fixed. Allow roughly
3–5 minutes for Stage L and 18–25 for Stage D, plus setup/evaluation. These
are estimates. Budget or infrastructure stops must be reported explicitly;
do not declare unrun arms finished or shorten only unfavorable arms.

## Runnable commands

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python scripts/download_darcy32.py
uv run --locked python -m looped_transolver run --config configs/scale-smoke.json
uv run --locked python -m looped_transolver run --config configs/local-long.json
uv run --locked python -m looped_transolver run --config configs/darcy32-depth.json
uv run --locked python scripts/audit_pilot.py --run runs/local-long
uv run --locked python scripts/audit_pilot.py --run runs/darcy32-depth
uv run --locked python -m looped_transolver.heldout --run runs/darcy32-depth
```

The public tensor files are safely extracted from the checksum-verified tar
archive into `data/neuraloperator/`. Training reads `darcy_train_32.pt` only.
The held-out command refuses to read test data unless all declared training
trials have completed. It refuses to replace an existing held-out evaluation.
The test protocol above is fixed before any Stage D trial launches.
