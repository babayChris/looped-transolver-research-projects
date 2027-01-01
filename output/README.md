# Saved results

Measurements, summaries and figures small enough to commit. Model checkpoints, training data and raw run folders live in `runs/` and `data/`, which Git ignores.

| Path | Study | Main files |
|---|---|---|
| `local-pilot/`, `local-long/` | Generated 17×17 Darcy | `summary.json` |
| `darcy32-depth/` | Darcy32 depth sweep, 18 runs | `results.json`, `heldout/` |
| `darcy32-parameters/` | Darcy32 width sweep, 45 runs | `five-widths.json`, `summary.json` |
| `latency-pareto.*`, `darcy-generalization.json` | Darcy32 architecture comparison | `latency-pareto.json` |
| `test-time-looping/lt1-lt4.json` | LT1 to LT4 decisions and intervals | The same file |
| `test-time-looping/followups/` | FNO-DEQ inference, conditioning, LT7 | `*/summary.json` |
| `test-time-looping/scaling/` | Hidden-state update scaling | `scaling.json` |
| `test-time-looping/recipe-scaling/` | Five recipes on three PDEs | `accuracy.csv`, `summary.csv` |
| `test-time-looping/allocation/` | Compute allocation and baselines | `comparison/`, `darcy-baselines/`, `language/`, `pde/` |
| `test-time-looping/sharing/elasticity500/` | Block sharing on Elasticity | `summary.csv`, `errors.npz` |
| `test-time-looping/sharing/layers/` | Layer interventions, probes and transfers | `ablation.csv`, `probes.csv`, `transfer.csv` |

The `latency-pareto`, `model-size-performance`, `parameter-reduction-results` and `scaled-depth-results` files at the top level are figures of the Darcy32 studies. Errors are stored as fractions, not percentages.
