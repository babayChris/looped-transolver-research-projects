Test-time looping · Native Elasticity · Controlled experiment

# Can Transolver++ share blocks without losing accuracy?

**The two-block model removed 70.6% of the parameters and missed the accuracy target.** Alternating two blocks over eight calls raised mean test error from 1.691% to 2.514%, an increase of 0.824 percentage points. The relative increase was **48.7%** with a paired 95% interval of **39.9% to 59.2%**. The allowed increase was 2%, equivalent to an error of 1.724% at this baseline.

This comparison uses the [released Transolver++ AirCraft trainer](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/train_airplane.py) unchanged on native Elasticity. The original Elasticity training code was unavailable. The baseline below is the untied model trained alongside the shared models. The paper's [0.52% result](https://arxiv.org/html/2502.02414v2#A1.T5) used a different implementation.

| Eight calls | Unique parameters | Removed | Test relative L₂ ↓ | Change vs untied | Paired 95% interval |
|:---|---:|---:|---:|---:|---:|
| ABCDEFGH | 591,305 | 0% | **1.691%** | Reference | — |
| ABCDABCD | 312,997 | 47.1% | 2.476% | +46.5% | +36.9% to +53.5% |
| **ABABABAB** | **173,843** | **70.6%** | **2.514%** | **+48.7%** | **+39.9% to +59.2%** |
| AAAAAAAA | 104,266 | 82.4% | 2.812% | +66.3% | +63.3% to +69.6% |

Each letter denotes an independent set of block weights. Repeated letters reuse the same tensors. The [experiment plan](../../configs/direct_sharing.json) designated two versus eight unique blocks as the primary comparison. Only the two-block model falls inside the requested 50–75% reduction range.

![Parameter counts and held-out error for each of the four sharing patterns](../../output/test-time-looping/sharing/elasticity500/sharing.png)

## How consistent was the loss?

Every shared model had higher mean error in all three training seeds. After averaging over training seeds and routing draws for each geometry, the untied model also had lower error on **all 200 test meshes** than each of the three shared alternatives.

| Training seed | Eight blocks | Four blocks | Two blocks | One block | Two vs eight |
|---|---:|---:|---:|---:|---:|
| 0 | 1.621% | 2.215% | 2.591% | 2.722% | +59.8% |
| 1 | 1.699% | 2.611% | 2.512% | 2.828% | +47.9% |
| 2 | 1.752% | 2.603% | 2.439% | 2.885% | +39.3% |

**Two versus four blocks is a closer choice.** Two blocks used 44.5% fewer parameters than four. Their mean error was only 1.5% higher relative to four blocks, and they won on two of the three seeds. This exploratory contrast has a wide paired interval from −6.1% to +16.8%. The data do not establish equal accuracy between those two compressed models.

For this recipe, keep eight independent blocks if accuracy is the priority. Under a 200,000-parameter limit, two blocks had lower error than one in every seed. The results cover cyclic whole-block sharing on one PDE. Selective sharing within a block or using a different training recipe remains untested here.

[Per-seed results and intervals](../../output/test-time-looping/sharing/elasticity500/summary.csv) · [Per-mesh errors](../../output/test-time-looping/sharing/elasticity500/errors.npz) · [Analysis record](../../output/test-time-looping/sharing/elasticity500/summary.json)

## An early lead reversed during training

At zero-based epoch 100, the two-block network had lower mean validation error, 13.91% versus 18.40%. By epoch 200 the untied network led, 4.64% versus 5.57%. At the end these values were 1.90% and 2.76%, respectively. A short run could have pointed to the opposite conclusion. The untied model also finished with lower training loss, so the difference was already visible on the training data.

![Training loss and validation relative error over 500 epochs](../../output/test-time-looping/sharing/elasticity500/curves.png)

The [learning curves](../../output/test-time-looping/sharing/elasticity500/curves.csv) use the public trainer's batch averages and zero-based epoch numbers. The final test scores above use a mean over individual test meshes. The shaded bands show the range across seeds.

## What was held constant


The expanded model has 591,305 parameter positions in every arm. Each independent block adds 69,577 scalars to a common 34,689 outside the repeated layers. This includes 512 flight-condition embedding parameters that receive no gradients on Elasticity. The experiment fixes all tensor shapes, all eight block evaluations and the readout. Matching unique counts as well would require changing another architectural feature. Sharing reduces the number of weights and optimizer states. The same forward computation is still required.

### What matches the release

All four models call the unchanged [Transolver++ model](../../third_party/Transolver_plus/Transolver_plus.py) and [train_airplane.main](../../third_party/Transolver_plus/train_airplane.py) from [THUML's public release](https://github.com/thuml/Transolver_plus/tree/d5a23bc734a0ebac56384cf72049a26af9673452). The [adapter](../../looped_transolver/direct_sharing.py) verifies their SHA-256 digests before use. The source revision is `d5a23bc734a0ebac56384cf72049a26af9673452`.

The [standard Elasticity release](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/README.md#checkpoints) provides a checkpoint. Its benchmark-specific training pipeline was unavailable. [That checkpoint](https://drive.google.com/file/d/1VqFxAEM-C83h5GEHEMw7Z7AnCWFrm-2F/view) stores 722,889 scalars and uses two input projections per attention layer. The public AirCraft implementation uses one. We match the [500-epoch budget](https://arxiv.org/html/2502.02414v2#A2.T7) and test the effect of sharing within the public implementation. The [published 0.52% Elasticity error](https://arxiv.org/html/2502.02414v2#A1.T5) is context only. The untied model trained here is the control.

### Fixed across the four arms

- **Data.** The [original Elasticity arrays](https://huggingface.co/datasets/asatheesh/PICore/tree/main/original_data) contain 972 points per mesh. Using zero-based row indices, 0–999 train, 1000–1099 validate and 1800–1999 test. SHA-256 checks pin both arrays. The loader checks for duplicate geometries across splits. Inputs are the raw two-dimensional coordinates. The target is scalar stress at each node. We supply no flight conditions or auxiliary positional grid.
- **Network.** Width 128, eight heads, 64 slices, MLP ratio 1 and zero dropout. The input encoder, residuals, activation checkpointing, stochastic Gumbel routing and output head run as released. Every arm initializes the same eight blocks for a given seed. After device placement, each repeated block points to the first occurrence's parameters for both layer norms, attention and the MLP. Only the eighth call applies the final normalization and scalar readout. There are no extra loop embeddings or repeated input additions.
- **Optimization.** The trainer minimizes MSE on stress normalized using a single training-set mean and standard deviation. It uses Adam, peak learning rate 0.001, gradient norm clipping at 1 and OneCycleLR. The optimizer sees each independent tensor once, with gradients summed over all its uses. Batch size eight gives 125 updates per epoch, or **62,500 updates per fit**. The loader reports the example count for the upstream schedule formula `(len(loader) // batch_size + 1) × epochs`. This sets 63,000 scheduled steps for all arms. Validation runs after epochs 1, 11, …, 491 and 500. All comparisons use epoch 500.
- **Pairing.** Seeds 0, 1 and 2 each run all four arms. Within a seed the model initialization and the independent shuffle generator both start from that seed. Routing starts from 10,000 plus the seed. Each arm runs in a separate process with one NCCL rank. The collector replays the shuffled mesh order, checks the update counts, parameter identities in the reconstructed models, tensor keys, shapes, checksums and final random-generator states. A [CPU test](../../tests/test_direct_sharing.py) compares tied forward passes and summed gradients with an untied network containing copies of the same weights.

### Scoring and uncertainty

The [driver](../../scripts/train_direct_sharing.py) reloads the final weights, predicts stress in original units and divides the L2 norm of the residual by that of the target for each held-out mesh. Routing remains stochastic in evaluation. The metric averages per-mesh errors across four common random draws (1001–1004), then over 200 meshes and three training seeds. The plots of validation history use the upstream batch-wise metric. They are separate from the final test estimates.

The [analysis](../../scripts/analyze_direct_sharing.py) averages routing draws before resampling. It independently resamples training seeds and test meshes with replacement, takes their Cartesian product and uses the same indices across all arms. The 95% intervals are the 2.5th and 97.5th percentiles of 5,000 paired replicates. With only three training seeds, these intervals give a limited measure of run-to-run variation.

The [earlier project protocol](../parameter-reduction-protocol.md) defines the retention margin as **2% relative increase in error**. We compute the ratio of the shared and untied means minus one for each replicate. An upper bound at or below 2% supports retention. A lower bound above 2% indicates a loss beyond the margin. An interval spanning 2% leaves the question unresolved. This margin applies to relative change in error, so a 1.00% baseline would allow up to 1.02% error.

## Run record and replay

A [two-epoch Mac validation](../../output/test-time-looping/sharing/validation/design.json) exercised the four arms on 64 training, 16 validation and 32 scoring meshes. The local scoring rows 1100–1131 are disjoint from the full test set. MPS uses an identity for the sum over a single point shard. A separate four-process CPU check exercised the packaged code with the original one-rank Gloo collectives. Only the full CUDA runs enter the comparison.

The three cluster jobs completed in parallel in about 58 minutes from first submission to final output. Each used one B200 on `cluster`, partition `gpu`, with a four-hour limit. The four training processes within a seed share its GPU. The three jobs use the same [source manifest](../../output/test-time-looping/sharing/elasticity500/source_manifest.json). cluster IDs in seed order are (job), (job) and (job). The cluster GPU profiles span about 56 minutes apiece, or approximately 2.8 B200-hours total. Individual fit times overlap. The [merged design](../../output/test-time-looping/sharing/elasticity500/design.json) records the source and data hashes, plan, devices and worker checksums.

The untouched embedding weights were bitwise identical within each RunPod seed across all four arms. Reinitializing the same seed on the Mac CPU gave different full-model hashes from the Linux workers. Differences in the untouched embedding were at most 1.5 × 10⁻⁸ per scalar across machines. The comparison pairs models within the RunPod jobs. It does not assume bitwise reproducibility across hardware.

From the project root, put the two original files `Random_UnitCell_XY_10.npy` and `Random_UnitCell_sigma_10.npy` under `data/allocation/elasticity/Meshes/`. For a clean local run use

```sh
uv venv runs/sharing/env --python 3.12
py=runs/sharing/env/bin/python
uv pip install --python "$py" -r workloads/test-time-looping/sharing-requirements.txt
"$py" -m pytest -q tests/*sharing*.py
"$py" scripts/train_direct_sharing.py --device mps --config configs/direct_sharing_validation.json
```

To retrieve the original completed jobs with cluster and rebuild the analysis in a new output directory, run

```sh
"$py" workloads/direct-sharing/fetch.py (job) (job) (job)
"$py" scripts/merge_sharing.py --inputs runs/sharing/remote/seed{0,1,2} \
  --output runs/sharing/reanalysis
"$py" scripts/sharing_curves.py --inputs runs/sharing/remote/seed{0,1,2} \
  --output runs/sharing/reanalysis
```

To reproduce the per-geometry comparison and the exploratory two-versus-four interval from the merged test data, run

```sh
"$py" - <<'PYTHON'
import numpy as np
from scripts.analyze_direct_sharing import paired_draws, limits
with np.load("runs/sharing/reanalysis/errors.npz") as data:
    assert data["blocks"].tolist() == [8, 4, 2, 1]
    errors = data["errors"].astype(float)
means = errors.mean(axis=(1, 2))
print((means[1:] > means[0]).sum(axis=1))
paired = paired_draws(errors, 5000, 20261225)
print(limits(paired[:, 2] / paired[:, 1] - 1))
PYTHON
```

The [collector](../../scripts/merge_sharing.py) refuses to overwrite prior results. Downloaded weights, archived logs and cluster profiles remain under `runs/sharing/remote/seed{0,1,2}/`. To load a compact checkpoint, recreate the sharing pattern and copy the named tensors as in `score()` in the driver. The [packager](../../workloads/direct-sharing/pack.py) includes only the source, environment lock and plan. The [job script](../../workloads/direct-sharing/run.sh) expects the raw files already staged on the cluster. It reuses completed fits under a directory keyed by the source manifest.

For a new cluster deployment with that data path, use a fresh bundle directory and run

```sh
"$py" workloads/direct-sharing/pack.py --output runs/sharing/new-bundle
(
  cd runs/sharing/new-bundle
  for seed in 0 1 2; do
  done
)
```

## Separate checkpoint diagnostic

The [checkpoint inspection](../../scripts/check_pretrained_sharing.py) asks whether an existing untied checkpoint can be compressed simply by copying or averaging its blocks after training. We selected a reconstructed forward pass using only the first 32 training meshes. It gave 0.566% mean relative L2 on the 200 test cases. Both replacement rules worsened every test case, with mean errors between 64.03% and 177.99% across the six replacements. This finding concerns immediate replacement without retraining. Models that learn with shared parameters can behave differently.

The original benchmark forward is uncertain. Adding the public model's stochastic routing to the reconstructed two-projection network yielded 30.94% error even with the original weights. The [diagnostic record](../../output/test-time-looping/sharing/pretrained/summary.json) details the reconstruction, alternatives, controls and uncertainty. To repeat it, place the linked checkpoint in `runs/sharing/elasticity.pt`, use the Elasticity cache from the [allocation replay](allocation-replay.md) and run `"$py" scripts/check_pretrained_sharing.py`.
