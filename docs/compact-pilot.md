# Compact pilot: lower parameter count and a smaller training bill

**Status:** Planned, 2026-11-28. This is the recommended first experiment when minimizing cost. The original larger study remains separately budgeted. No model, Baseten resource, or paid job has been launched.

**Implementation update (2026-11-30):** model and training code now exist, and
the parameter counts below have been verified by instantiating the models.
The [local feasibility protocol](local-pilot-protocol.md) runs a separate,
generated-data 17×17 test on the owner's Mac. The 85×85 benchmark stages and
Baseten budget in this document remain Planned; no paid resource was launched.

## Proposed starting model

Use Darcy at the same 85×85 resolution and the same fixed train/validation/test protocol in the [research plan](research-plan.md). Keep the full available training pool in the budget, reserving validation cases as specified there.

| Setting | Larger standard-task starting point | Compact pilot |
|---|---:|---:|
| Hidden width | 128 | 64 |
| Block evaluations | 8 | 4 |
| Heads | 8 | 4 |
| Slices | 64 | 32 |

Set MLP expansion to two for all compact arms. Four heads keep a head dimension of 16. These are proposed benchmark choices; published-benchmark accuracy is unknown.

Compare three models, all with identical width, heads, slices, MLP expansion, embedding, and output head:

| Arm | Unique blocks | Evaluations | Verified total parameters | Purpose |
|---|---:|---:|---:|---|
| U4 | 4 | 4 | 117,461 | Compact untied baseline |
| S1×4 | 1 | 4 | 36,326 | Test sharing at the same four-call depth |
| U1 | 1 | 1 | 36,326 | Test a shallow model with the same parameter count |

The 36K shared model is about **69% smaller** than the 117K compact untied baseline. This tests sharing within the compact regime. Comparing the compact design against a wider, deeper model changes several ingredients simultaneously; any cost or accuracy difference there belongs to the combined design.

These counts were derived from layer shapes in the [pinned upstream model](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/models/Transolver_plus.py) and verified on 2026-11-30 with `python -m looped_transolver count`. They use three scalar input channels (coordinates and coefficient), one output channel, the final head extracted, and no additional trainable modules. They include the upstream three-condition embedding even though it is unused for Darcy; removing it would change the totals.

For width `C`, heads `H`, slices `M`, head width `D=C/H`, and expansion `r`, the source-shaped block count used here is:

```text
block = 2(r+1)C² + (r+7)C + 3D² + 2DM + 3M + 1 + H
embedding_and_head = 2C² + 2C×input_channels + (10+output_channels)C
                     + output_channels
total = embedding_and_head + unique_blocks × block
```

## How this saves money

Sharing cuts weight and optimizer-state storage, but S1×4 still executes four calls. Width reduction and fewer calls directly reduce the work per example. For the dense transformations, halving width quarters the leading width-squared term; halving calls halves it again. This is operation-count reasoning, not a measured eightfold speedup. Routing, memory traffic, loading, kernel overhead, and optimization behavior still matter.

Lower activation use may also make a cheaper GPU practical. Baseten lists training on **A10G 24GB at $0.02012/minute ($1.2072/hour)**, compared with A100 80GB at about $4/hour. Fit, throughput, GPU availability, and account access remain unverified. [Baseten training pricing, checked 2026-11-28](https://www.baseten.co/pricing/)

Do not transfer A100 timing estimates to A10G unchanged. This budget uses a separate, deliberately broad, **unmeasured 0.05–0.25 seconds per optimizer update** for the compact model. Profiling must replace that envelope.

## Staged budget

| Stage | Runs | Planned A10G GPU-hours | Planned compute cost |
|---|---|---:|---:|
| C0 correctness and profiling | Fixed allocation after implementation | 0.6–1.8 | $0.72–$2.17 |
| C1 screen | 3 arms × 1 seed × 100 epochs | 1.6–7.8 | $1.89–$9.43 |
| C2 conditional follow-up | 3 arms × 3 fresh seeds × 300 epochs | 14.1–70.3 | $16.98–$84.88 |
| **All stages** | Screen plus nine fresh follow-up runs | **16.2–79.9** | **$19.59–$96.49** |

Use **$20–$100** as the provisional compute envelope. It includes 25% non-training runtime overhead for C1/C2 and 20% contingency for every stage. It excludes storage, tax, engineering, allocated setup/debugging time, and broad tuning. C0/C1 alone are about $3–$12. C0's GPU allocation assumes the implementation exists; development can take considerably longer.

Run the editable calculation with:

```bash
python3 scripts/estimate_compute.py --config budgets/compact-baseten.json
```

These are planning ranges, not a billing cap or a commitment to spend. If measured updates are slower, the budget grows proportionally. Do not launch C2 until C0/C1 show that the model fits, the control learns, and the experiment is worth extending.

## What the result can establish

Keep C1 exploratory. Before C2, freeze the configuration, split, metric, and comparison. Use the main plan's field-error metric, stochastic evaluation controls, and paired seed/case reporting. Three seeds provide a weaker uncertainty estimate than the larger five-seed study. Do not drop an unfavorable seed or keep adding runs until a threshold is met.

The main comparison is S1×4 versus U4. U1 checks whether a simpler shallow model is sufficient. If S1×4 is no better than U1, the extra repetitions need a practical justification. Compression with similar accuracy is useful, but does not establish an accuracy improvement.

Use the proposed 50% total-parameter reduction and 5% relative-error-improvement targets **against compact U4**, and label confidence intervals exploratory with only three seeds. A failure to learn triggers a bounded optimizer/stability investigation before an architectural conclusion. Two shared blocks are a possible subsequent intervention if full sharing is too restrictive; they are excluded from this starting budget.

This pilot does not establish that a 36K model beats the larger Transolver++ baseline, that the result transfers to aircraft CFD, or that it holds on unseen resolutions or PDE families. Promote a promising result to the larger study before making those claims. The model can be cheaper and less accurate; all error and cost results must be reported together.
