# Scaled looped Transolver++ results

Training completed 2026-11-30; held-out evaluation completed 2026-12-01 after the session resumed. Runs used the owner's Apple M5 Mac with local MPS, float32 and four host threads. No paid resources were used.

## Belief change

The eight-loop shared model did not reach the prespecified 5% held-out improvement target over the shallow control; the interval excludes that magnitude.
This tests whether additional applications earn their execution cost; compression and accuracy are reported separately.

## Scope and fixed protocol

The [pre-run protocol](scaled-experiment-protocol.md) specified two suites: nine longer-training trials on the original generated data, and eighteen public-data depth trials, each with three training seeds (10, 11, 12). The public-data suite used the NeuralOperator Team [Darcy Flow Dataset v2](https://zenodo.org/records/12784353), licensed CC BY 4.0, at 32×32 resolution. It used 384 training cases, 100 validation cases and the first 200 separate official test cases. Only the first 1,000 training-pool cases were eligible. Test data was opened after all eighteen trials finished; every arm/seed was evaluated.

Public-data target calibration to original physical units was not independently verified. Those errors reverse our train-only normalization and use archive target units. They cannot be compared numerically to the generated-data errors as a shared physical scale. Width remains 64; the study increases training, data, mesh size and execution depth, rather than width.

## Public-data depth sweep

Forty epochs per arm, 1,920 optimizer updates, batch eight, paired initialization from a canonical eight-block model. Checkpoints were selected only on validation (epoch one, then every five epochs). Both validation and test average four fixed Gumbel draws. Lower relative L2 is better.

| Arm | Unique parameters | Calls | Validation relative L2 | Held-out relative L2 | Median batch-one ms |
|---|---:|---:|---:|---:|---:|
| U1 | 36,326 | 1 | 0.343217 | 0.359078 | 0.72 |
| S1x2 | 36,326 | 2 | 0.343400 | 0.359023 | 1.19 |
| S1x4 | 36,326 | 4 | 0.343855 | 0.359107 | 2.13 |
| S1x8 | 36,326 | 8 | 0.343832 | 0.359144 | 4.18 |
| U4 | 117,461 | 4 | 0.343742 | 0.358987 | 2.10 |
| U8 | 225,641 | 8 | 0.342326 | 0.357643 | 4.17 |

Relative improvement is `1 - intervention_error / control_error`; positive favors the intervention. Intervals resample paired training seeds and independent cases hierarchically (5,000 replicates).

| Held-out comparison | Relative improvement [exploratory 95% interval] |
|---|---:|
| S1x2 versus U1 | +0.02% [-0.15%, +0.18%] |
| S1x4 versus U1 | -0.01% [-0.35%, +0.25%] |
| S1x8 versus U1 | -0.02% [-0.39%, +0.37%] |
| S1x4 versus U4 | -0.03% [-0.43%, +0.48%] |
| S1x8 versus U8 | -0.42% [-1.24%, +0.22%] |
| S1x8 versus S1x4 | -0.01% [-0.53%, +0.46%] |

Primary decision: **target magnitude contradicted in this setting**. S1×8 versus U1: -0.02% [-0.39%, +0.37%]. The support rule required an observed improvement of at least 5% and a lower 95% bound above zero; an upper bound below 5% contradicts the target magnitude in this setting.

The training-mean solution predictor's test relative L2 was 0.488956. S1×8 used 5.81 times U1's measured median batch-one inference time. It reduced unique parameters by 83.90% against U8, but U1 has the same parameter count as S1×8. This demonstrates compression against a deep untied control; the additional shared applications have no demonstrated accuracy benefit over the shallow control here.

## Longer training on the original task

Three arms trained from scratch for 300 epochs (2,400 updates), ten times the original epoch budget, using the same 64/16 generated train/validation cases on a 17×17 grid. Test cases stayed reserved.

| Arm | Mean validation relative L2 | Per-seed values |
|---|---:|---|
| U1 | 0.171726 | 0.175001, 0.172495, 0.167680 |
| S1x4 | 0.174655 | 0.176466, 0.172495, 0.175004 |
| U4 | 0.162144 | 0.174929, 0.157941, 0.153561 |

S1×4 versus U1: -1.71% [-4.84%, +1.54%]. S1×4 versus U4: -7.72% [-15.81%, -1.10%].

The earlier pilot used other seeds, CPU execution, a different validation cadence and a shorter learning-rate horizon. Cross-study differences therefore do not isolate epoch count. Architecture comparisons within each new suite hold these settings fixed.

## Reliability, resource cost and limitations

All 27 declared training trials completed; no trial was excluded. Long-suite training totaled 5.71 minutes; public-depth training totaled 20.15 minutes. Summed timed trial wall time was 27.19 minutes, excluding initial evaluations, setup, held-out evaluation and bootstrap analysis.

Three seeds limit uncertainty estimates. Secondary depth comparisons are exploratory and unadjusted for multiplicity. Changing data provenance, case count and resolution is a combined scale change, so their separate effects cannot be identified. Equal block-call depth is an approximate architectural compute control; exact FLOPs and peak MPS activation memory were not measured. Short latency measurements are hardware-specific and noisy. No cross-PDE or 85×85 original-benchmark generality is established.

## Evidence and next decision

Raw local artifacts are under `runs/local-long/` and `runs/darcy32-depth/`, including immutable protocol/config snapshots, source hashes, data checksums, split identities, all learning curves, per-draw/per-case errors and checkpoints. Compact inspectable evidence is copied to `output/local-long/` and `output/darcy32-depth/`. Run `uv run --locked python scripts/audit_pilot.py --run <run>` to audit trial completeness, data identity, source snapshots and checkpoints. The held-out evaluation records each selected checkpoint's checksum and refuses to replace previous test output.

Keep the shallow and untied controls in any follow-up. A positive result warrants a separately budgeted larger or cross-task confirmation; a null or negative result calls for a bounded optimization/routing investigation before additional scale. No follow-up training was launched after seeing test results.
