Transolver++ · Native Elasticity · Frozen checkpoints

# Which blocks matter, and what do they learn?

**Block 1 matters most for accuracy. Block 2 already carries information about stress far from the hole.** The untied network continues to refine that information through block 8. The strongest evidence for a physical signal comes from points whose coordinates never move. When the central hole changes shape, stress at those points changes, and so do the network’s activations.

We ran three tests on the [500-epoch Elasticity checkpoints](direct-sharing.html). Weakening a block measured the effect on inference accuracy. A linear readout measured what we could recover from its hidden state. Moving the hidden signal between meshes tested whether changing that signal also changed the final prediction.

## Which blocks help inference accuracy most?

**The first call was the most sensitive in all 12 checkpoints** across four weight-sharing patterns and three seeds. We measured this by reducing one block’s total residual update by 5%, keeping the other seven calls and the prediction head intact. The size of each original update can differ. We also tried removing that entire update. Both tests used the same routing noise as the intact run.

The table shows the model with eight independent blocks. Its intact mean relative L₂ error was **1.689%** in this local replay.

| Untied block | Error with 5% weaker update | Increase in percentage points | Error if skipped |
|---:|---:|---:|---:|
| 1 | **2.449%** | **+0.760** | 76.01% |
| 2 | 2.123% | +0.434 | 46.36% |
| 3 | 1.964% | +0.275 | 36.52% |
| 4 | 1.953% | +0.265 | 36.64% |
| 5 | **1.784%** | **+0.095** | 17.50% |
| 6 | 1.834% | +0.146 | 24.37% |
| 7 | 1.917% | +0.228 | 26.60% |
| 8 | 2.297% | +0.608 | 42.84% |

Block 1 was the most sensitive and block 5 the least sensitive under both interventions in each of three seeds. Weakening block 1 increased error by 0.760 percentage points, with a paired 95% interval of 0.697–0.818. For block 5 the increase was 0.095 points (0.063–0.118). Even skipping the least sensitive block produced more than ten times the intact error.

![Sensitivity of full-field stress predictions to weakening or omitting a single residual update](../../output/test-time-looping/sharing/layers/sensitivity.png)

In the **two-block loop**, the same A weights appear at positions 1, 3, 5 and 7. Weakening them at position 1 increased error by 0.840 percentage points. Applying the same intervention at position 7 cost only 0.114 points. The stage of the calculation matters even when the parameters are identical. The final call was also less sensitive in this loop (+0.138 points) than in the untied model (+0.608).

The **fully shared loop** shows why the smaller intervention is useful. Skipping any one call leaves seven applications of the same block. Test error was 12.57% whichever call we skipped, up from 2.81% intact. Weakening one call instead keeps all eight evaluations and reveals a large difference between the first call (+0.949 points) and the sixth (+0.040).

**The ranking depends on the physical quantity of interest.** For the untied network, decreasing blocks 1 and 2 by 5% increased the error in maximum stress magnitude by 0.451 and 0.458 percentage points, respectively. Block 8 was especially important away from the highest-stress points. Weakening it increased error by 0.773 points on the lower 90% of sites and 0.285 on the highest 10%. These are descriptive comparisons. A large skip can push the later layers far outside the states they encountered during training.

### Compare calls and shared weights

Choose the sharing pattern, intervention and measurement. In a looped model the same learned weights can be important on one pass and less important on a later one. Each test changes one call while leaving the others untouched.

<!--EXPLORER-->

[All interventions, seed values and intervals](../../output/test-time-looping/sharing/layers/ablation.csv)

## Can we identify physical information inside a block?

In the [Elasticity problem](https://www.jmlr.org/papers/volume24/23-0064/23-0064.pdf#page=12), a square specimen has a central void whose shape varies across examples. The bottom edge is clamped and the top is under tension. The [benchmark](https://arxiv.org/pdf/2402.02366#page=15) supplies one scalar stress per sampled point. Its files here contain no independent strain, displacement, material-parameter or stress-tensor labels.

We found **148 sites with identical coordinates across all 2,000 meshes**. We subtracted each site’s average training stress, then trained a linear readout of its hidden channels to predict the remaining stress variation. A predictor that only knows the site’s coordinates has no way to distinguish one mesh from another at those sites.

A second readout predicted the radial distance from each fixed site to the innermost ring of sampled points. This measures geometry. A third predicted stress departures at the 72 sites on that ring, where the maximum stress occurred on all 200 test meshes. These sites follow the hole’s shape, so their coordinates alone already contain information.

| Hidden state | Geometry at fixed sites | Stress at fixed sites | Stress on inner ring |
|---|---:|---:|---:|
| Encoder | 0.0% | 0.0% | 28.7% |
| After block 1 | 54.3% | 52.0% | 52.9% |
| After block 2 | **81.9%** | **72.0%** | **76.6%** |
| After block 5 | 90.9% | 86.8% | 88.6% |
| After block 8 | 92.3% | **97.2%** | 97.4% |
| Untrained network after block 8 | 41.7% | 33.8% | 41.2% |

Each percentage is the reduction in held-out squared error relative to predicting each site’s training mean. Higher is better. The table describes the eight-independent-block model. The matched untrained control also uses fitted readouts. Its performance shows that the architecture itself makes some information accessible before the model learns to solve the task.

![Readouts for the radial distance to the hole and local stress changes at fixed positions](../../output/test-time-looping/sharing/layers/probes.png)

By block 2 the trained network explained 72.0% of fixed-site stress variation (95% interval 66.6–78.6%), compared with 33.7% for an untrained network at the same depth. From block 5 to block 8, the geometry readout gained only 1.4 percentage points while the stress readout gained 10.4 points. This supports early integration of information about the whole mesh and later refinement of stress. There is no evidence that a single block uniquely represents a physical law.

![Stress deviations for the first held-out mesh recovered from three different block depths](../../output/test-time-looping/sharing/layers/mesh.png)

The example uses the first test mesh, row 1800. The two site groups have separately fitted readouts. Colors encode departures from each site’s mean across the training set, with one nonlinear color scale for all panels.

[Readout results for every state and individual update](../../output/test-time-looping/sharing/layers/probes.csv)

## Does the model use the signal?

We paired different test meshes. At the 148 matching sites, we copied the donor mesh’s hidden state into the recipient and continued inference. We also copied only the change made by one block, keeping the recipient’s incoming state. We asked how much closer the recipient’s predictions came to the **donor’s true stress**. This deliberate intervention can reduce accuracy on the recipient.

- **After block 2**, moving the full hidden state reduced squared error relative to the donor’s stress by 69.2% (62.9–75.1%) in the untied model.
- **Block 2’s update alone** reduced that error by 52.6% (31.5–73.5%), the largest mean among individual updates. Its advantage over block 8 varied by seed. The paired interval for their difference included zero.
- **The final state** transfers the donor prediction exactly because the remaining readout operates point by point. This serves as a check on the experiment. Single-block effects interact and cannot be added together.

![Comparison of whole-state swaps with swapping an individual residual update](../../output/test-time-looping/sharing/layers/transfer.png)

In the two-block model, replacing B’s updates (calls 2, 4, 6 and 8) reduced donor error by an average of **35.5%**, compared with **17.6%** for A. The paired difference was 18.0 percentage points (10.8–23.8) and had the same sign in all three seeds. The corresponding even–odd difference was 3.6 points (−12.7 to 15.8) in the untied model. This comparison was chosen after inspecting the transfer curves. A and B always appear in the same order, so the design cannot distinguish a learned division of labor from an effect of call position.

The transfer moves all 128 channels. It demonstrates that the model uses a geometry-dependent signal at those sites. It leaves open whether a particular channel encodes stress, distance or another correlated quantity. Depth here describes computational steps, and the data contain no physical time sequence.

[Transfer measurements](../../output/test-time-looping/sharing/layers/transfer.csv) · [Exploratory paired contrasts](../../output/test-time-looping/sharing/layers/exploratory_contrasts.csv)

## Implication for weight sharing

A direct next test would keep blocks 1, 2 and 8 independent, and share one set of weights across blocks 3–7. That schedule, **ABCCCCCD**, would have the same 312,997 parameters as the existing ABCDABCD model. The comparison would isolate where to reuse weights at the same parameter budget. It would need training from scratch. These inference tests cannot predict the accuracy of the retrained network.

## Methods and replay

- **Inputs.** The [controlled training experiment](direct-sharing.md) used the unchanged public Transolver++ AirCraft trainer on native Elasticity. All 12 final checkpoints are frozen. The Mac GPU inference runs verified the weight digests and kept the original final LayerNorm and scalar prediction head. The earlier untied CUDA mean was 1.691%. We use the local intact predictions as the paired baseline because different backends can draw different routing noise.
- **Interventions.** All four sharing patterns, three training seeds, 200 test meshes and four common Gumbel routing draws per mesh. For incoming state *h* and outgoing state *z*, the perturbed state is *h* + α(*z* − *h*), with α equal to 0 or 0.95. Each downstream suffix runs with its original random state. Replaying without perturbation at every position on the first batch of every draw reproduced the original predictions exactly. Full-field error is the per-mesh relative L₂ averaged over draws, cases and seeds. The high-stress subset contains the 98 largest reference values in each mesh.
- **Readouts.** The untied and two-block models, three seeds each, and six randomly initialized counterparts. For each layer and site group, fit a linear ridge regression with standardized channels, an intercept and penalty 0.0001 on the mean squared loss. Subtract the training mean at each site from inputs and targets. Fit on meshes 0–999 and score on 1800–1999. One routing draw per mesh uses seeds 2001 for training features and 1001 for testing. The geometry proxy uses the 72 sites with lowest mean training radius about the square’s center. Interpolate this ring’s radius as a periodic function of angle and subtract it from each fixed site’s radius. The ring approximates the inner sampling envelope. It is offset from the actual void surface.
- **Transfer.** The same two trained architectures and seeds. Pair test meshes 1800–1899 with 1900–1999 in order and evaluate both directions with matched routing noise. Each transfer changes the 148 fixed sites only. The score is one minus the ratio of pooled squared error after transfer to pooled squared error before transfer, both against the donor’s reference stress. The experiment uses one routing draw per mesh, seeded at 1001.
- **Uncertainty.** The analysis uses 5,000 paired bootstrap replicates over three seeds and whole test meshes. Transfer resamples 100 pairs, keeping both directions together. The intervals are pointwise 95% percentiles. They exclude uncertainty from refitting probes on other training datasets and do not adjust for comparing many layers. These are exploratory results for this PDE and training recipe.

The [analysis manifest](../../output/test-time-looping/sharing/layers/analysis.json) records hashes, seeds and settings. From the repository root, with the [original files and downloaded checkpoints](direct-sharing.md) in place, run

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=runs/sharing/env/bin/python
"$py" -m pytest -q tests/test_layer_*.py tests/test_elasticity_interpretation.py
"$py" scripts/layer_ablation.py
"$py" scripts/probe_elasticity.py
"$py" scripts/patch_elasticity.py
"$py" scripts/analyze_layers.py
"$py" scripts/plot_layers.py
"$py" scripts/plot_layer_mesh.py
"$py" scripts/render_layers.py
```

The inference scripts reuse completed measurements. The last command requires Pandoc and rebuilds the offline interactive report.
