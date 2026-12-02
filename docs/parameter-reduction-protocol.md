# Parameter-reduction protocol

Registered locally before training, 2026-12-01. No paid resources. Reuse the user's preference for about 15–30 minutes on this Mac.
The previous study's training records, protocol, validation and held-out
summaries were inspected before this design.

## Question, users and prior result

How far can hidden width and unique parameter count be reduced while retaining
the observed short-budget Darcy accuracy? Researchers deploying compact PDE
surrogates can use the result to choose a parameter budget and decide whether
shared repeated applications compensate for narrower features.

The previous width-64 sweep found nearly identical held-out relative L2 for
U1 (0.359078), S1×4 (0.359107), and S1×8 (0.359144), while untied U8 reached
0.357643. The first 200 public test cases were used in that study, so they
cannot serve as an untouched confirmation set for this follow-up. The longer
generated-data study favored U4 over S1×4. These findings justify retaining
both shallow and untied controls and focusing on compression here.

## Single lever and configuration coverage

The isolated lever is `width` = 64, 32, 16, 8, 4. Fixed at every width:
four heads, 32 slices, MLP expansion two, three input channels and one output
channel. Head dimension necessarily changes from 16 to one as width falls;
the number of heads and slices do not change. No pruning, quantization,
distillation, adapters, changed routing, or removal of unused modules.

| Width | U1 / S1×4 unique parameters | U4 unique parameters |
|---:|---:|---:|
| 64 | 36,326 | 117,461 |
| 32 | 9,830 | 31,541 |
| 16 | 2,870 | 9,125 |
| 8 | 962 | 3,053 |
| 4 | 401 | 1,301 |

Counts are measured on instantiated PyTorch models, counting shared objects
once and retaining the unused upstream condition embedding. U1 applies one
block once, S1×4 applies one shared block four times, and U4 applies four
independent blocks. All widths include all three arms. Width effects are
isolated within each arm; tying is isolated by U4 versus S1×4 at each width;
extra computation at fixed parameters is tested by U1 versus S1×4. This
factorial coverage also tests the width-by-sharing interaction. Wider models,
more than four calls, cross-PDE transfer, longer training and matched-FLOP
optimization-budget sweeps are excluded from this study.

## Frozen data and training methods

Use the existing checksum-verified NeuralOperator Team Darcy32 training file
from [Zenodo record 12784353 v2](https://zenodo.org/records/12784353), licensed
CC BY 4.0. As before, eligible training-pool cases are the first 1,000; the
seed-42 NumPy permutation reserves 100 validation cases and selects 384
training cases from the remainder. All widths use the identical cases.
All normalization is fitted on these 384 training cases. Errors reverse our
normalization and use archive target units; physical calibration of those
archived targets has not been independently verified.

Fresh training seeds are 20, 21, 22, paired by label and batch order across
widths. Each arm trains from scratch for 40 epochs / 1,920 updates, batch
eight, Adam max learning rate 0.001, exact-update OneCycleLR, norm-one gradient
clipping, float32 and activation checkpointing. Use MPS on the Apple M5 with
four host threads. At each width, all arms copy matching weights from the
same canonical four-block initialization. Different widths have different
tensor shapes, so a shared seed label does not mean identical weights.
Widths execute in fixed order 64, 32, 16, 8, 4; arm order rotates by seed.

Checkpoint selection uses mean per-case validation relative L2 averaged over
four fixed Gumbel seeds 1001–1004. Validate at epoch one, every five epochs,
and the final epoch. Save final training states every ten epochs. Preserve
stochastic slicing in evaluation, use independent draws per block call, and
restore training RNG state after evaluation. Do not alter the budget based
on whether a model is doing well. Total planned training: 45 trials.

## Validation selection and hypothesis

The hypothesis is that at least one narrower shared model retains accuracy
within a **2% relative error increase** versus a fresh width-64 shared control.
The primary candidate is selected before any new test evaluation:

1. For each architecture separately, compare every narrower width with its
   width-64 baseline using paired seed-by-case validation errors.
2. Estimate relative degradation as `candidate_mean / baseline_mean - 1` and
   a two-sided 95% paired hierarchical bootstrap interval (5,000 replicates).
3. Choose the smallest width whose upper interval bound is at most 2%. If no
   smaller width passes, select width 64 and report no compression candidate.
4. Freeze `selection.json` with the selected widths, full validation evidence,
   and all checkpoint checksums before opening the fresh test window.

The selected S1×4 width is primary. Its fresh-test comparison supports accuracy
retention if the upper 95% degradation bound is at most 2%; contradicts it if
the lower bound is above 2%; otherwise it is inconclusive. A width-64 fallback
cannot count as evidence for compression. Selected U1/U4 comparisons and all
other widths are exploratory, unadjusted for multiplicity. Do not promote an
unselected width to primary because its test result looks better.

This tests retention of the current short-training-budget accuracy, not the
best achievable Darcy accuracy. A large compression factor at about 0.36
relative L2 is not evidence of equivalent compression for a highly optimized
solver. No inference of universal adequacy from a small three-seed study.

## Fresh test window and leakage controls

After all 45 trials and validation selection finish, evaluate **every** arm,
width and seed on official test-file indices **200–399**, zero-based, 200
cases total. Prior indices 0–199 are excluded. Test shape was inspected on
the meta device only to verify the window exists; no predictions or metrics
on the new cases were inspected before training. Evaluate each trial's
validation-selected checkpoint with its saved train-only normalization and
the same four stochastic seeds. Report all configurations, not just winners.

The three training seeds and whole independent cases are the bootstrap units;
do not treat mesh points or Gumbel draws as independent samples. The interval
uses paired seed and case resampling; three seeds limit population inference.
No additional training or seed extension follows new test outcomes in this
study. Additional test windows would need their own frozen follow-up.

## Resource measurements, errors and evidence

Record unique parameters, checkpoint bytes, active optimizer tensors, training
update/total time, and single-forward batch-one latency (15 timed repetitions
after three warmups, device synchronized). MPS current allocation is not a
peak; make no activation-memory saving claim. Equal calls are an architectural
compute control, not measured FLOP equality. Small-model latency may hit a
kernel-overhead floor despite lower storage.

Before launch, have an independent agent run the minimum-width U4 and S1×4
smoke configuration from these commands, and check finite weights/gradients,
correct updates, and checkpoint/RNG behavior. Engineering smoke is excluded
from the research results. Preserve data/source/config/protocol/checkpoint
hashes, all split identities, per-epoch curves, per-case/per-draw errors and
all seeds. Failed/incomplete trials remain failures; never silently replace
them or conclude a partial sweep. Numerical failures and infrastructure
defects are separate from accuracy degradation. Predicted runtime is about
15–30 minutes, depending on small-width GPU throughput; measure the actual
time and report any budget deviation. This is a fixed 45-trial study, not an
open-ended search for a passing model.

## Runnable specification

`configs/parameter-sweep.json` names the five immutable width configurations.
Only width and output path differ across those files. The study runner trains
all configurations, audits them, selects using validation, evaluates the new
test window, exports evidence, and writes the results without needing another
interactive turn. It refuses to overwrite training output.

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m looped_transolver run --config configs/parameter-smoke.json
uv run --locked python -m looped_transolver.width_study run --study configs/parameter-sweep.json
```

If training completed but analysis was interrupted, use `width_study finish
--run runs/darcy32-parameters`. Existing held-out evaluations are retained and
their source indices are checked. Partial evaluations are not overwritten.
