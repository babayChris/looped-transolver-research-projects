# Looped Transolver research and compute scope

Can repeating shared Transolver++ blocks produce a smaller, more accurate PDE surrogate?

**Status:** proposed study, 2026-11-28. No training, GPU allocation, dataset download, or paid job has been launched. This repository contains a research writeup and an editable compute calculator; it does not yet implement or train a looped model.

**Hardware preference:** use the owner's existing GPUs. GPU model, VRAM, count, and availability are awaiting inventory. The estimates below use an **A100 80GB reference workload**, not a measurement or forecast for the owner's hardware. Replace the assumed update times after profiling those GPUs. Rental prices are an optional comparison, and electricity and other operating costs are not yet estimated.

## Recommendation

For the cheapest starting experiment, use the [compact pilot](docs/compact-pilot.md): width 64, four block evaluations, four heads, and 32 slices. The proposed shared model has about **36K parameters**, compared with **117K** for its compact untied control (analytic counts pending implementation). A separate Baseten A10G budget estimates **$20–$100** for screening and a conditional three-seed follow-up, using unmeasured timing assumptions. This is a smaller research scope; comparison against the larger baseline remains future work.

```bash
python3 scripts/estimate_compute.py --config budgets/compact-baseten.json
```

The original, larger study is scoped below:

Start with a profiling and screening allocation of roughly **5–15 reference GPU-hours**. If the baseline is correct and sharing looks competitive, expand to **45–170 reference GPU-hours in total** for the small-benchmark confirmation. Confirming transfer to aircraft CFD adds about **90–350 reference GPU-hours**. A million-point volumetric study is a later, substantially larger project.

| Scope | Additional reference GPU-hours | Cumulative reference GPU-hours | What it answers |
|---|---:|---:|---|
| Profile + single-seed screen | 4.5–13.1 | 4.5–13.1 | Does it run correctly and is sharing promising? |
| Small-benchmark confirmation | 39.1–156.2 | 43.5–169.4 | Does a selected looped model improve the size/error tradeoff across five seeds? |
| Aircraft CFD confirmation | 87.5–350.0 | 131.0–519.4 | Does the finding transfer to a second, irregular-geometry task? |
| Optional million-point extension | 570–2,280 | 701–2,799 | Does it hold on a large volumetric task with point sharding? |

These are **assumption-driven planning ranges**. They include 25% non-training runtime overhead for training stages and 20% contingency. They exclude broad hyperparameter sweeps, new CFD simulation generation, and engineering time. Each stage is conditional on the preceding result. See the arithmetic and uncertainty in [Compute scope](docs/compute-scope.md).

## Read the writeup

- [Research plan](docs/research-plan.md): evidence, proposed architecture, controls, metrics, and decision rules.
- [Compact pilot](docs/compact-pilot.md): smaller models and a lower-cost Baseten starting budget.
- [Compute scope](docs/compute-scope.md): run counts, update-time assumptions, memory, hardware calibration, elapsed time, and optional rental equivalent.
- [Sources and provenance](docs/sources.md): primary sources, pinned upstream code, discrepancies, and limits of the search.
- [Editable budget](budgets/scenarios.json) and [calculator](scripts/estimate_compute.py).

## Recalculate

Python 3.10+ and the standard library are sufficient. No model dependencies are needed.

```bash
python3 scripts/estimate_compute.py
python3 scripts/estimate_compute.py --rate 0
python3 scripts/estimate_compute.py --json
```

The default table shows an optional rental equivalent at $2.19 per reference GPU-hour. `--rate 0` shows zero GPU rental charge for owned hardware; it does not estimate electricity, maintenance, or depreciation. Changing `--rate` does not change throughput. Edit `optimizer_update_seconds` in the JSON to use measured end-to-end training update times on the actual GPU.

The calculator launches no jobs. All experiment stages remain **Planned**.

## Expected outcome and limits

Compression is the more defensible hypothesis. Prior self-composing neural operators demonstrate parameter reductions, but their matched shared models can have higher error. Simultaneous accuracy improvement in Transolver++ remains an experiment. [He, Liu, and Xu, Tables 1 and 4](https://arxiv.org/html/2508.20650v2)

This is an AI-assisted research and engineering planning document. Source-backed facts, proposed experimental choices, and unmeasured cost assumptions are identified separately. The owner has not yet reviewed the experimental thresholds or selected a GPU configuration.
