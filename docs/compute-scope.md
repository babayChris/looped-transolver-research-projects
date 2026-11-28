# Compute scope

**Estimate date:** 2026-11-28. **Execution preference:** existing GPUs. **Status:** no benchmark or training has run. Actual GPU inventory is pending. All timing envelopes below are analyst assumptions for an A100 80GB reference, not published Transolver++ timings and not a measurement of the owner's GPUs.

## Resource recommendation

For a cheaper first experiment, see the [compact pilot](compact-pilot.md) and [its budget](../budgets/compact-baseten.json). It changes model width, depth, and scope and uses its own A10G timing assumptions. The roughly $20–$100 pilot estimate cannot be substituted for the full study below.

Use one GPU for each small-benchmark training run and run independent seeds in parallel if multiple GPUs are available. Start with roughly 5–15 reference GPU-hours for P0/P1. A useful multi-seed result on the small task requires roughly 45–170 reference GPU-hours cumulatively. Adding aircraft confirmation increases the total to roughly 130–520 reference GPU-hours.

For an owned machine, rental cash spend can be zero while electricity, opportunity cost, and machine occupancy remain. No remote access or hardware availability has been inferred, and no jobs have been scheduled.

The exact type of GPU matters: 100 A100-hours is not interchangeable with 100 hours on a different GPU. Memory bandwidth, kernel support, CPU data loading, precision, checkpointing, mesh size, and interconnect can dominate differences in advertised FLOPs.

## Assumptions and arithmetic

For a training stage:

```text
updates_per_run = ceil(training_cases_budget / global_batch_size) × epochs
raw_GPU_hours = configurations × seeds × updates_per_run
                × measured_wall_seconds_per_update × GPUs_per_run / 3600
planned_GPU_hours = raw_GPU_hours × 1.25 × 1.20
```

The 25% runtime overhead covers validation, checkpoint writing, startup, and short pauses beyond the timed training updates. The additional 20% contingency covers bounded retries and imperfect estimates. Profiling P0 has a fixed allocation and receives only the 20% contingency. Download time and environment/debugging labor are excluded; if they occupy an allocated GPU, that occupancy must be added.

An update time includes the full forward pass, loss, backward pass, optimizer step, source-equivalent activation recomputation, and data transfer/loading wait. CUDA operations must be synchronized when timed. If using accumulation, measure the full optimizer update including all microbatches and use the effective global batch. For point sharding, several GPUs cooperate on one case: four devices do not imply a batch of four.

| Stage | Configs × seeds | Epochs | Cases budget / batch | Updates per run | Assumed seconds/update | GPUs/run |
|---|---:|---:|---:|---:|---:|---:|
| P0 profiling | Fixed allocation | — | — | — | — | — |
| P1 Darcy screen | 4 × 1 | 100 | 1,000 / 4 | 25,000 | 0.05–0.20 | 1 |
| P2 Darcy confirmation | 3 × 5 | 500 | 1,000 / 4 | 125,000 | 0.05–0.20 | 1 |
| P3 aircraft confirmation | 3 × 5 | 200 | 140 / 1 | 28,000 | 0.50–2.00 | 1 |
| P4 optional volume extension | 3 × 3 | 200 | 190 / 1 | 38,000 | 1.00–4.00 | 4 |

The data, epoch, and architecture starting points come from the paper; all seconds/update ranges are unmeasured. In particular, P4 assumes wall seconds **for an entire four-GPU update**, not one GPU's share. Its estimate is a sensitivity exercise and could be exceeded. Training-case budgets retain the source-sized training pool even though this study reserves validation cases from it, making update counts conservative. [Transolver++ Appendix B](https://arxiv.org/html/2502.02414v2#A2)

| Stage | Additional reference GPU-hours | Cumulative reference GPU-hours | Optional rental equivalent, additional |
|---|---:|---:|---:|
| P0 | 2.4–4.8 | 2.4–4.8 | $5–$11 |
| P1 | 2.1–8.3 | 4.5–13.1 | $5–$18 |
| P2 | 39.1–156.2 | 43.5–169.4 | $86–$342 |
| P3 | 87.5–350.0 | 131.0–519.4 | $192–$766 |
| P4 | 570–2,280 | 701–2,799 | $1,248–$4,993 |

The calculator keeps full precision; table values are rounded. P2 and P3 each include 15 fresh full runs. The fast shallow control is conservatively charged the full-depth timing envelope. P1 checkpoints are not subtracted from P2, so screening is not mistaken for independent confirmation.

The optional rental column uses **$2.19 per A100 SXM 80GB GPU-hour**, displayed on the provider's pricing page when checked. The same page displayed H100 SXM at $4.39/hour and standard network storage below 1TB at $0.07/GB/month. These are illustrative posted prices, not quotes or guarantees of availability; tax and other charges are excluded. For owned GPUs, local storage can replace that rental storage cost. [Runpod pricing, checked 2026-11-28](https://www.runpod.io/pricing)

## What the first profiling session must resolve

1. Record GPU model, device VRAM, device count, driver/CUDA/PyTorch versions, usable host RAM, and available runtime per day. For multi-GPU work record interconnect and whether point sharding is supported.
2. Build the untied refactor and shared variants, validate their shapes and gradient flow, and preserve source-equivalent stochastic slicing/checkpointing. A one-GPU process group is needed for the released collective operations.
3. On the real data shape, warm up at least 20 updates, then time at least 200 complete updates with synchronization. Measure representative small and large meshes, not only the mean-sized case. Run a short epoch-level check to include file loading and evaluation costs.
4. Record median and upper-tail update time, peak allocated/reserved memory, validation seconds, checkpoint size, and examples processed. Repeat measurement enough to expose loading stalls and thermal or shared-machine contention.
5. Replace JSON timing ranges separately for each task. If an arm differs by more than 10% in time, maintain per-arm measurements rather than assuming the same envelope. Revise the model if OOM, numerical instability, or poor utilization occurs.

Timing windows measure throughput, not convergence. A 100-epoch screen can miss a model that learns slowly; preserve learning curves and mark that uncertainty rather than interpreting an early gap as a universal failure.

The initial operating target is to stay below 80% of device VRAM in the largest representative sample. This is a proposed scheduling margin, not a theoretical bound. Do not reserve a full study using the current broad envelopes alone.

## Memory and why sharing helps size more than compute

For `K` block evaluations and `m` unique blocks:

```text
untied_parameters = embedding_and_head + K × block_parameters
shared_parameters = embedding_and_head + m × block_parameters
```

At the standard eight-evaluation depth, one unique block removes 87.5% of block parameters and two remove 75%. At industrial depth four, the corresponding block savings are 75% and 50%. Total-model savings are smaller and must be measured after the head refactor.

Weight sharing reduces weight, gradient, and optimizer-state storage, but executes all `K` calls. Hidden activations, slice weights, attention temporaries, and checkpoint recomputation remain. Backpropagation memory can still grow with depth; sharing does not make it constant.

As a shape calculation, a single float32 slice-weight tensor uses `batch × heads × points × slices × 4` bytes. For Darcy at batch 4, 7,225 points, eight heads, and 64 slices, that tensor is about 56 MiB. At aircraft batch 1, 300,000 points, eight heads, and 32 slices, it is about 293 MiB. This is one tensor and excludes every other live tensor, gradients, and allocator reserve; it is not a peak-memory prediction. The upstream model materializes such weights and checkpoints sublayers. [Pinned model implementation](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/models/Transolver_plus.py)

Hardware planning choices:

- A 24GB CUDA GPU is a candidate for initial Darcy profiling. Fit and throughput are unverified; batch size, checkpointing, and precision must be consistent across compared arms.
- A 40–80GB CUDA GPU provides more headroom for full aircraft cases. This is an allocation preference, not a minimum-memory claim.
- Multiple small GPUs can run separate seeds, but their VRAM does not automatically combine for one model. Large-mesh point sharding requires a working implementation and communication profiling.
- Apple GPU or other non-CUDA execution would require a separate port: the released path uses CUDA/NCCL and distributed collectives. Its time cannot be inferred from the A100 envelope. [Pinned launcher implementation](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/main_airplane.py)

## Elapsed time on existing hardware

At the reference throughput, P0–P2 uses about 44–170 GPU-hours: **1.8–7.1 days on one continuously available GPU**. With four independent, similarly fast GPUs, idealized scheduling gives 11–43 hours, but the final incomplete wave of seeds, profiling, shared CPU/storage contention, and coordination add time.

At eight usable hours/day, one reference-speed GPU needs about 5.5–21.2 working days for P0–P2. All of P0–P3 uses roughly 131–520 GPU-hours, or 5.5–21.6 continuously running single-GPU days. This is machine occupancy; implementing the study and reviewing results add calendar time.

For the owner's GPU, approximate a task's scale factor using:

```text
time_scale = measured_update_seconds_on_owned_GPU / assumed_reference_midpoint
```

Use it only as an initial task-specific adjustment. The better estimate substitutes the measured seconds directly into the update-count formula. Dividing by GPU count is valid only for independent parallel runs with available resources; it is not an assumption of linear distributed speedup.

## Exclusions and stop conditions

The current budget excludes architecture/learning-rate grids, adapter experiments, distillation, more test-time loops, extensive out-of-distribution or resolution sweeps, and generating new CFD labels. An eight-evaluation model should not be credited with a gain obtained only after sixteen calls without a separately budgeted compute comparison.

Proceed stage by stage. Stop and revise if the source-faithful control cannot be reproduced, the dataset cannot be obtained, the evaluation split is invalid, or measured resource use exceeds the available machine. A result with similar accuracy can justify compression research, while leaving the original “more accurate” hypothesis unresolved.

The largest uncertainty is actual optimizer-update time on the owner's hardware. The 20% contingency cannot compensate for an envelope that is wrong by several times. P0 is therefore required before treating these numbers as a schedule or resource commitment.
