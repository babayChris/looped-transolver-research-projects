# Research plan

**Date:** 2026-11-28. **Status:** Planned. **Audience:** researchers building compact neural PDE surrogates, particularly for CFD. **Hardware:** owner's existing GPUs; inventory pending.

**Implementation update (2026-11-30):** a single-device model, Darcy adapter,
training/evaluation CLI, and correctness checks are implemented. The separate
[local feasibility pilot](local-pilot-protocol.md) uses generated 17×17 data on
the owner's Mac. All benchmark stages in this document remain Planned.

Cost-saving entry point: the [compact pilot](compact-pilot.md) is now the recommended first experiment. It retains matched compact controls and separately budgets a three-seed exploratory follow-up. The larger protocol below remains available for stronger confirmation and cross-task validation.

## Question and hypothesis

Can a Transolver++ model with shared blocks reduce **total trainable parameters by at least 50%** and achieve **at least 5% lower relative field error** than an untied baseline at comparable training and inference computation?

Those thresholds are proposed practical targets. They are not literature results. We will separately report compression with equivalent accuracy, improvement obtained with extra computation, and results specific to one dataset.

The mechanism hypothesis is that reusing an update block will encourage useful repeated feature refinement and regularize a data-limited surrogate. The competing hypothesis is that different depths require specialized routing or transformations, so sharing reduces capacity and harms prediction. Repetition is not an enforced physical correction or convergence guarantee; the model receives supervised solution targets and operates in hidden feature space.

## Evidence and its limits

Transolver++ is a published ICML 2025 neural solver. Its adaptive physical-state aggregation is the architectural starting point. The paper uses different depths for standard benchmarks and industrial tasks; therefore the baseline must be specified per dataset. [Luo et al.](https://proceedings.mlr.press/v267/luo25o.html)

Self-composing neural operators provide direct precedent for repeatedly applying a shared neural-operator backbone. In the reported Darcy rough comparison, MgNO-self uses 0.17M parameters versus 0.57M, while relative L2 error rises from 0.339 to 0.371 in the table's scaled units. Shared versions also trail their untied counterparts in the supplementary car-surface comparison. This is evidence for parameter efficiency, with mixed support for accuracy gains; the backbone is not Transolver++. [He et al., Tables 1 and 4](https://arxiv.org/html/2508.20650v2)

A Transolver ablation preprint reports that repeated slicing/deslicing and a persistent pointwise stream matter substantially more than token self-attention in its tested CFD settings. It does not test depth-shared Transolver++ blocks. Our design inference is to retain full point-to-slice-to-point communication on every iteration. [Wen and Mishra, Sections 2–3](https://arxiv.org/html/2609.32525v1)

We have not established novelty. In particular, the ablation paper's “tied” slice/deslice projections are different from sharing a full block across depth. The search was a targeted feasibility scan, not an exhaustive literature review; [source notes](sources.md) record the scope.

## Proposed model

```text
geometry / input field / operating conditions
                    ↓
              input embedding
                    ↓
          shared block cycle, repeated
                    ↓
               output head
                    ↓
             predicted PDE field
```

Let `B_i` contain the normalization, adaptive physics-attention, pointwise MLP, and residual paths. With `m` unique blocks and `K` block evaluations:

```text
h_0 = Embed(inputs)
h_(t+1) = B_(t mod m)(h_t),  t = 0, ..., K-1
prediction = Head(h_K)
```

Slice assignments are recomputed from the current features at each call. Share the temperature network and normalizations in the first experiment. Preserve the baseline's stochastic slicing, dropout, residuals, numerical precision, and checkpointing policy. Input reinjection, depth embeddings, adapters, distillation, curriculum training, and attention removal are separate interventions for later experiments.

The upstream final block also contains the output projection. Factor that projection into a final head for **every** arm, and verify numerical equivalence of the untied refactor before comparing architectures. Otherwise, repeating the final block would change feature dimensions. The code also checkpoints attention and MLP calls during training and samples Gumbel noise during evaluation; neither behavior should be silently changed in only one arm. [Pinned model code](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/models/Transolver_plus.py)

## Baselines and experiment sequence

Every row below is **Planned**. Pin the implementation revision, dependencies, dataset checksums, split, and exact configuration before training. The source code is pinned to `thuml/Transolver_plus@d5a23bc734a0ebac56384cf72049a26af9673452`; the single-device implementation now lives in `looped_transolver/`, with source hashes and snapshots saved by each run.

| Stage | Control and intervention | Runs and budget | Decision |
|---|---|---|---|
| P0 | Verify the untied refactor; profile control and both shared candidates | 2–4 reference GPU-hours before contingency | Proceed only after output/gradient checks, finite losses, memory fit, and measured update times |
| P1 | Darcy: U8, S1×8, S2×4, U2 | Four configurations, one seed each, 100 epochs | Select the shared candidate on validation; short runs screen for feasibility, not a final verdict |
| P2 | Darcy: U8, selected shared model, matching shallow untied model | Three configurations, five fresh seeds each, 500 epochs | Evaluate compression, accuracy, and uncertainty on held-out cases |
| P3 | Aircraft: U4, transferred shared pattern, matching shallow untied model | Three configurations, five seeds each, 200 epochs | Test a second task if access and P2 results justify it |
| P4 | Million-point volumetric control and two selected alternatives | Three configurations, three seeds, 200 epochs; four point-sharded GPUs per run assumed | Separate scalability extension; re-profile before scheduling |

`U8` has eight unique blocks evaluated once. `S1×8` repeats one block eight times. `S2×4` repeats the two-block cycle AB four times. `U2` has two unique blocks evaluated once. S2×4 and U2 have matching unique block count but different computation. If S1×8 wins the screen, use U1 as its parameter-matched shallow control in P2. The budgeting envelope charges all screen and confirmation arms as full-depth runs, conservatively overestimating the shallow controls.

For aircraft, transfer the selected **sharing pattern**, not trained weights: compare U4 with S1×4 or S2×2 and the corresponding U1/U2. All arms train from scratch on that task. The two-block aircraft variant may fall short of a 50% reduction in total parameters because the embedding and head remain; measure the actual fraction. The one-block variant remains available if the compression threshold is essential.

The standard-benchmark starting configuration is eight evaluations, width 128, eight heads, 64 slices, batch four, and 500 epochs on Darcy. The industrial starting configuration uses four evaluations, width 256, eight heads, and 32 slices, batch one, and 200 epochs. These are source-informed starting points, not throughput measurements. [Paper Appendix B](https://arxiv.org/html/2502.02414v2#A2)

## Data, budgets, and controls

For Darcy, plan to reserve 100 validation cases from the 1,000 published training cases and keep the 200 published test cases untouched. This creates an adapted study split; comparisons to paper numbers are contextual, not an exact reproduction claim. Budget calculations conservatively retain 1,000 training cases. Use an input-independent, fixed split and compute normalization from training cases only.

For aircraft, obtain the full dataset and verify case and geometry identities first. Reserve validation geometries from the training pool, grouping operating conditions from each geometry together. Do not call a test geometry “unseen” if another condition of that geometry appears in training. The 140-case training figure is only a budget envelope. The released split file is a one-case-per-split example, so it cannot serve as a full experiment manifest. [Pinned split file](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/airplane_dataset.json)

Within each dataset, use the same cases, normalization, optimizer, learning-rate schedule, precision, effective batch size, epoch count, checkpoint selection rule, and evaluation procedure. Pair seed labels and sample order across arms. Record actual FLOPs or a declared estimator and measured elapsed GPU time; equal block evaluations are only approximately equal total computation. The shallow control intentionally tests a different compute point.

P2 is 15 new full training runs, even though P1 already produced screening checkpoints. Start all confirmation runs under a frozen protocol. Five seeds are a budget choice; no power analysis supports a guarantee that they resolve a 5% effect. A systematic failure across shared arms triggers a debug and optimization-budget review before interpreting it as an architectural limit.

## Metrics and interpretation

Primary accuracy metric: mean per-case relative L2 field error, computed after undoing normalization. Report variables separately for multi-output CFD, then a prespecified aggregate that does not let high-scale channels dominate. Engineering coefficients are secondary and require appropriate surface integration and available labels.

Measure unique trainable parameters, serialized checkpoint bytes, peak allocated and reserved VRAM, training update time, total training GPU-hours, and inference latency. Count shared parameters once. Benchmark latency at the same batch and mesh size, with warmup, CUDA synchronization, and repeated measurements. Do not substitute parameter count for memory or speed.

The released slicing remains stochastic in evaluation. Prespecify four fixed evaluation RNG seeds for all arms, report per-draw spread, and average the resulting error estimates. Report single-forward-pass latency separately from the cost of this four-draw statistical evaluation. Use independent draws per block call; resetting the same seed inside the loop would change the model.

For P2/P3, report all five training-seed results and a paired 95% interval on the relative error improvement. A hierarchical paired bootstrap can resample seed pairs and independent cases or geometry groups, never individual correlated mesh points. With five seeds, interval stability is limited and must be reported. P1's single seed cannot establish accuracy superiority.

Proposed decision rules, frozen before confirmation:

- **Supports smaller and more accurate:** total parameters ≤50% of U8/U4; mean relative error improves ≥5%; the paired 95% interval excludes zero improvement; measured training and inference computation are within a declared 10% tolerance of the full baseline. Report results separately by dataset.
- **Supports compression with similar accuracy:** total parameters ≤50%; the upper one-sided 95% bound on relative error degradation is ≤2%. This is a separate noninferiority outcome.
- **Contradicts the targeted accuracy gain in this setting:** the upper 95% bound on improvement is below 5%, or a reproducible degradation excludes equivalence. This does not disprove all possible recurrent architectures.
- **Inconclusive:** intervals cross the relevant threshold, optimization remains unresolved, or a resource mismatch prevents a fair comparison. Report the bound and use a new, explicitly budgeted follow-up; do not silently add seeds until significance appears.

## Boundaries and implementation work

P0–P2 test one steady-state operator-learning task. P3 adds a CFD task; it does not establish generality across all PDE families, time-dependent rollouts, unseen mesh resolutions, or out-of-distribution operating regimes. Additional test-time repetitions are not assumed to improve accuracy. A future depth sweep must train and evaluate its own depth protocol and account for additional compute.

Before P0: implement the model refactor and shared cycles, a Darcy data adapter, source-faithful training and evaluation, a reliable CLI, and logging. Audit the released evaluation default, scheduler step accounting, single-case split example, and batch-one custom loader. Rough staffing allowance: 2–4 focused engineering days for a first working small-benchmark prototype, subject to environment and data access; this is a planning judgment and is excluded from GPU-hours.

The original deliverable was the plan and calculator. The 2026-11-30 implementation adds a separately tracked local feasibility pilot; it does not complete any benchmark stage in this table. AI-assisted source inspection, drafting, implementation, and checks were used; claims remain bounded by their evidence.
