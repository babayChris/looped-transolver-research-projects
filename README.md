# Looped Transolver research and compute scope

Can repeating shared Transolver++ blocks produce a smaller, more accurate PDE surrogate?

**Status (2026-12-01):** the implementation, nine-run pilot, 27-run scale-up, and 45-run parameter study are complete. The selected shared model shrank from 36,326 to **9,830 trainable parameters**, with **0.70% higher fresh-test error**, satisfying the prespecified 2% margin. See [parameter-reduction results](docs/parameter-reduction-results.md) and the [five-width figure and exact values](output/model-size-performance.html). The earlier [width-64 depth sweep](docs/scaled-experiment-results.md) found no clear loop-count benefit; the longer generated-data study favored untied U4. The original 85×85 and paid-GPU stages remain Planned. No paid resource was launched.

**Completed scale-up:** the [registered local follow-up](docs/scaled-experiment-protocol.md)
ran 300-epoch training on the original task and a six-arm depth sweep on the
official NeuralOperator 32×32 Darcy archive. It preserves shallow and
matched-depth untied controls, used three fresh training seeds, and evaluated
200 public test cases after every trial finished. It used the Mac's MPS GPU;
the original 85×85 and paid-hardware studies remain separate.

```bash
uv run --locked python scripts/download_darcy32.py
uv run --locked python -m looped_transolver run --config configs/local-long.json
uv run --locked python -m looped_transolver run --config configs/darcy32-depth.json
uv run --locked python -m looped_transolver.heldout --run runs/darcy32-depth
```

The [latency and accuracy benchmark](docs/latency-pareto-results.md) compares all 15 width-study models with original Transolver, FNO and U-Net on the same test cases and device. [Interactive Pareto plot and complete table](output/latency-pareto.html).

On 600 previously unused Darcy32 cases, the frozen U-Net achieved mean relative L2 error of **0.11385**, compared with **0.16111** for FNO and **0.28730** for original Transolver. All 600 permeability fields were unique and distinct from the 384 training inputs. This audit measures generalization within the same Darcy32 archive. [Generalization measurements](output/darcy-generalization.json) · [Evaluation script](scripts/check_darcy_generalization.py).

## Parameter-reduction study

The [registered width sweep](docs/parameter-reduction-protocol.md) originally
planned five widths and 45 trials. A [resource amendment](docs/parameter-reduction-amendment.md)
initially deferred width 8. The approved follow-up completed its nine runs, bringing the total to **45 trials** with
U1, S1×4, and U4 controls. Shared-model counts ranged from 36,326 to 401.
The validation-selected width-32 shared model retained accuracy within the
2% rule on fresh official test cases 200–399, with a 95% upper degradation
bound of 1.78%. The intervals for widths 16, 8 and 4 cross the 2% margin. Width 8 was evaluated on the same test cases after the original selection.
The width-32 shallow control was similarly accurate and faster; the larger
untied U4 remained more accurate. Trainable counts exclude fixed normalization
state shared by every model.

```bash
uv run --locked python -m looped_transolver.width_study finish --run runs/darcy32-parameters
uv run --locked python scripts/parameter_context.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python scripts/plot_parameters.py
```

These commands recompute analysis of the completed study and honor its
recorded four-width amendment. To regenerate the full comparison from the completed runs, use `uv run --locked python scripts/complete_size_comparison.py` and `uv run --no-project --python 3.12 --with matplotlib==3.11.2 python scripts/plot_model_sizes.py`. Outputs are in `runs/darcy32-parameters/`, the results
document, and compact evidence under `output/darcy32-parameters/`. The original
`parameter-sweep.json` retains the five-width plan; the machine-readable
amendment records the actual four-width scope. Training outputs are never
silently overwritten.

## Run the local experiment

The [local pilot protocol](docs/local-pilot-protocol.md) specifies the three
arms, fixed data split, training budgets, and exploratory decision rules. The
implementation preserves the pinned upstream stochastic slicing and verifies
untied output/gradient equivalence. Instantiated counts are **117,461**
parameters for U4 and **36,326** for S1×4/U1: a **69.1% reduction**.

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m looped_transolver generate --output data/local-darcy.npz
uv run --locked python -m looped_transolver run --config configs/local-pilot.json
```

Skip generation if the data file exists. Training refuses to overwrite an
existing run; change the output path in a copied configuration for a new run.
The pilot uses a locally generated 17×17 Darcy dataset, 64/16/16 cases, three
arms, three seeds, and 30 epochs. It selects on validation and reserves test
cases. Results go to `runs/local-pilot/summary.json`; source snapshots, data
checksums, per-case errors, checkpoints, curves, and timings are saved per run.
This is a feasibility experiment, not the published 85×85 benchmark.

The [architecture comparison](output/looped-transolver-architectures.html)
shows the three arms and the block's point–slice–point path.

**Hardware:** local measurements use the owner's Apple M5 Mac (32 GB unified memory). Any additional GPU inventory remains unverified. The estimates below use an **A100 80GB reference workload**, not a measurement or forecast for the owner's hardware. Replace the assumed update times after profiling those GPUs. Rental prices are an optional comparison, and electricity and other operating costs are not yet estimated.

## Recommendation

For the cheapest benchmark experiment, use the [compact pilot](docs/compact-pilot.md): width 64, four block evaluations, four heads, and 32 slices. The implemented shared model has about **36K parameters**, compared with **117K** for its compact untied control. A separate Baseten A10G budget estimates **$20–$100** for screening and a conditional three-seed follow-up, using unmeasured timing assumptions. This is a smaller research scope; comparison against the larger baseline remains future work.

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

For the calculator alone, Python 3.10+ and the standard library are sufficient.
Model training uses Python 3.11–3.13 and dependencies pinned by `uv.lock`.

```bash
python3 scripts/estimate_compute.py
python3 scripts/estimate_compute.py --rate 0
python3 scripts/estimate_compute.py --json
```

The default table shows an optional rental equivalent at $2.19 per reference GPU-hour. `--rate 0` shows zero GPU rental charge for owned hardware; it does not estimate electricity, maintenance, or depreciation. Changing `--rate` does not change throughput. Edit `optimizer_update_seconds` in the JSON to use measured end-to-end training update times on the actual GPU.

The calculator launches no jobs. All benchmark stages remain **Planned**;
the generated-data local pilot is tracked separately.

## Expected outcome and limits

Compression is the more defensible hypothesis. Prior self-composing neural operators demonstrate parameter reductions, but their matched shared models can have higher error. Simultaneous accuracy improvement in Transolver++ remains an experiment. [He, Liu, and Xu, Tables 1 and 4](https://arxiv.org/html/2508.20650v2)

This is an AI-assisted research and engineering planning document. Source-backed facts, proposed experimental choices, and unmeasured cost assumptions are identified separately. The owner has not yet reviewed the experimental thresholds or selected a GPU configuration.
