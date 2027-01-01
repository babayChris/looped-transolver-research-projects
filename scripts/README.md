# Scripts

Run everything from the repository root. Saved results record the SHA-256 of the scripts that made them, and several analyses check those digests. Editing a script, even its formatting, can therefore make a replay refuse to run.

| Study | Train or measure | Analyze | Plot or report |
|---|---|---|---|
| Darcy32 pilot, depth and width | `download_darcy32.py`, `parameter_budget_guard.py` | `audit_pilot.py`, `complete_size_comparison.py`, `parameter_context.py`, `check_darcy_generalization.py`, `check_pareto.py` | `report_scaled.py`, `plot_scaled.py`, `plot_parameters.py`, `plot_model_sizes.py`, `plot_latency_pareto.py` |
| Update scaling | `trace_loop_scaling.py` | `analyze_loop_scaling.py` | `plot_loop_scaling.py` |
| Training recipes | `trace_darcy_recipes.py`, `collect_recipe_scaling.py` | `analyze_recipe_scaling.py`, `recipe_accuracy.py` | `plot_recipe_scaling.py` |
| Block sharing | `train_direct_sharing.py`, `check_pretrained_sharing.py` | `merge_sharing.py`, `analyze_direct_sharing.py` | `sharing_curves.py` |
| Layer analysis | `layer_ablation.py`, `layer_probe.py`, `probe_elasticity.py`, `patch_elasticity.py` | `analyze_layers.py` | `plot_layers.py`, `plot_layer_mesh.py`, `render_layers.py` |
| Selective sharing (not run) | `train_selective.py` | `collect_selective.py` | |
| Compute allocation | `fetch_allocation_models.py`, `trace_allocation.py`, `dense_allocation.py`, `time_allocation.py` | `compare_allocation_models.py`, `darcy_allocation_baselines.py`, `elasticity_allocation_baseline.py`, `pipe_allocation_baseline.py`, `pod_allocation.py` | `plot_allocation.py` |
| Budget | | `estimate_compute.py` | |

The LT0 to LT7 runners are modules in `looped_transolver/` (`lt0`, `lt1`, `lt5`, `lt7`, `conditioning`, `deq_efficiency`, `recipe_scaling`). The cluster job files that launched them are in `workloads/`.
