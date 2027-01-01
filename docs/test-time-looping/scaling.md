# Scaling with inference depth in looped Transolver

> The [cross-PDE follow-up](recipe-scaling.md) tests five training recipes on Darcy, elasticity and pipe flow. Relative updates still decline roughly as 1/k. The late error curve can flatten, and the most accurate training recipe changes with inference depth.

**The clearest empirical power law describes relative hidden-state changes.** In the extended Darcy traces, quadrupling the loop count from 64 to 256 cut that statistic to about 24% of its previous value, while mean prediction error increased in every configuration. A stopping rule based only on relative change can signal progress even when the model moves farther from the correct pressure field.

![Observed versus extrapolated Darcy error and the growth of the hidden state](../../output/test-time-looping/scaling/loop-scaling.png)

## Relative changes fall approximately as the reciprocal of depth

Let `h_k` be the hidden state after loop `k`. Define `d(k)` as the mean over seeds and cases of `||h_k − h_(k−1)||₂ / ||h_(k−1)||₂`. The original study measured this ratio with slicing noise disabled. A retrospective fit to the 65–256 loop traces gives **d(k) ∝ k^(−β)** with β between 1.035 and 1.047. This range summarizes separate log–log slopes across configurations. It is not a confidence interval.

| Model | Contrast | β, loops 65–256 | State norm, 256 / 64 | Absolute update norm, 256 / 64 | Relative L2 error, 64 → 256 |
|---|---:|---:|---:|---:|---:|
| Original (LRI) | 4 | 1.037 | 4.38× | 1.03× | 13.11% → 22.02% |
| Original (LRI) | 32 | 1.035 | 4.34× | 1.02× | 40.24% → 46.14% |
| Attention-conditioned (AC) | 4 | 1.046 | 4.44× | 1.04× | 10.87% → 17.00% |
| Attention-conditioned (AC) | 32 | 1.044 | 4.40× | 1.03× | 37.35% → 42.37% |

These rows use noise-free inference. With one fixed noise draw per run, β ranged from 1.035 to 1.043 and mean error again rose in all four comparisons. The [numerical results](../../output/test-time-looping/scaling/scaling.json) include a separate two-endpoint estimate and paired 95% bootstrap intervals over three training seeds and 32 whole geometries. Loop positions are repeated measurements of the same trajectories.

**Why this happens.** At step 256, the mean cosine between the preceding state and the update exceeded 0.99 in each setting. If successive updates stay close to a common nonzero vector v, then h grows roughly as k times v. Dividing an update of size ‖v‖ by a state of size roughly k‖v‖ gives a ratio near 1/k. This mechanism is consistent with the traces. It neither proves asymptotic behavior nor establishes convergence to a fixed point. The raw updates stayed large. Related work discusses [residual norm growth in deep networks](https://arxiv.org/abs/2606.16112).

**Depth extrapolation.** Using a unit-coefficient 1/k curve for noise-free d(k) gave 5.5–6.7% mean absolute percentage error over steps 65–256. A power law fitted on steps 16–64 gave 5.4–7.6%, versus 76.9–77.5% for an exponential fitted by the same log-response method. These are descriptive errors on mean update curves, separate from PDE prediction errors.

## What scales for prediction and cost

- **Inference depth.** On the original 200 contrast-4 cases, fitting mean error at 1, 2, 4 and 8 loops gives approximately k^−0.353. At 32 loops this predicts 2.11% relative L2, versus 6.07% measured. Both models trained on 1–8 loops. On [fresh cases](followup-results.md), going from 8 to 32 hurt both at contrasts 4 and 32. These data identify a useful depth range for this recipe, not a law relating optimal depth to training depth.
- **Model size.** In the distinct [public Darcy32 four-call study](../../output/darcy32-parameters/five-widths.json), 401 → 36,326 parameters reduced mean error from 35.70% to 34.84% at a fixed 40 epochs. A no-floor fit gives E ∝ P^−0.00465. Leave-one-width-out RMSE was 0.00173, versus 0.00174 for a line in log P and 0.00351 for a constant. Five widths cannot distinguish the first two forms. The newer generated-data study has only two comparable widths.
- **Compute.** On 33×33 inputs the [saved forward counts](../../output/test-time-looping/lt1-lt4.json) give 0.073320192 + 0.289473536 k GFLOPs per case at width 128, with 137,418 parameters. Width 320 gives 0.450933120 + 1.527858176 k GFLOPs, with 837,642 parameters. Weight sharing keeps parameter count fixed as k grows. These are operation counts, not timings.

For a predictive accuracy law, vary training depth independently of width and number of training geometries. Compare at matched training compute and reserve entire widths and depths for extrapolation checks. [Iso-depth scaling in language models](https://arxiv.org/abs/2604.21106) illustrates this design. Its fitted exponent has not been validated here. For early stopping, compare the relative update with a physical residual such as ‖Aû − b‖ / ‖b‖ on the same discretization. Whether that residual improves stopping remains open.

## Scope and replay

This AI-assisted analysis used existing checkpoints only. The [extended traces](../../output/test-time-looping/scaling/traces.npz) use the first 32 follow-up geometries, paired across both contrasts, on the 33×33 grid. The first 64 noise-free steps matched saved GPU traces to within 0.000002 absolute difference in both the update statistic and relative error. The additional [noise check](../../output/test-time-looping/scaling/traces_noise.npz) used seed 1001. The [original curve](results.md) averages four draws over 200 other geometries. Compare values within panels. The extension tests additional depths on familiar geometries and checkpoints. It does not test generalization to independent training runs or other PDEs.

From the repository root, run the first two commands only to regenerate the traces from local checkpoints. The last two use the included traces and saved prior results.

```sh
.venv/bin/python scripts/trace_loop_scaling.py
.venv/bin/python scripts/trace_loop_scaling.py --noise
.venv/bin/python scripts/analyze_loop_scaling.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python scripts/plot_loop_scaling.py
```
