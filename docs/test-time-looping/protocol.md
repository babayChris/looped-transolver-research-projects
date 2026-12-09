# Test-time looping study: experiment protocol (DRAFT for review)

**Status:** Revision 3, 2026-12-07. LT0 was approved, run and passed all three checks (GPU job; results in the LT0 section's timeline and the summary table). LT1 to LT4 are approved in design and implemented, not yet run. Every result cites its git commit.

**Revision 3 changes**, made after LT0 and before any LT1 to LT4 data existed:
- LT2's headline level moved from contrast 64 to 32, and test contrasts 8, 12, 24 and 32 were added. LT0's untied model had 57% error at contrast 64 against 12.8% at 16, so 64 left little room to see a gain.
- A parameter-matched looped arm, LT-LRI-W (one shared block of width 320), was added to LT1 and LT2. The main looped arm has about one-sixth of the untied model's parameters.
- Checkpoints are chosen by validation error at each arm's training maximum loop count.

**Revision 2 changes**, following the literature survey in `literature-survey.md`:
- LT2 (easy-to-hard on contrast) and LT4 (convergence tracks difficulty) are the headline claims. LT1 is a prerequisite replication of the known in-distribution test-time gain.
- FNO-DEQ and an IRNO-style model are added as published baselines in LT1, LT2 and LT4.
- Comparisons are made at matched forward FLOPs.
- Grid extrapolation is secondary and not claimed.
- LT5 is an appendix result.
- LT7 is Plasticity only, credits the public GitHub reports and drops the AirCraft leak claim.

**Precondition found while scoping:** the earlier Darcy32 models reached about 0.35 relative error, against Transolver++'s 0.005. LT0 gates everything on a baseline reaching 2% error on the easy setting.

## LT-plan: Looped Transolver experiment plan: can weight-tied looping give neural PDE surrogates test-time compute and easy-to-hard generalisation?

*Keywords:* looped transformer, weight sharing, test-time compute, neural operator, PDE surrogate, extrapolation, Transolver, benchmark leakage

**Goal:** Test two claims for a paper, each scored 4 for novelty in `literature-survey.md`. First, a looped (weight-tied, recurrent-depth) Transolver can spend extra loops at test time to solve harder PDE instances than it was trained on, specifically higher permeability contrast. Second, its per-case convergence tracks classical solver difficulty. Supporting experiments establish the baseline, replicate the known in-distribution test-time gain (FNO-DEQ already shows it), identify which training changes matter, and measure how much the known Plasticity duplication flatters reported error.

**Who can use this:** Researchers building compact neural PDE surrogates, and anyone deciding whether recurrent depth is worth adopting outside language models. A positive result gives a training recipe for spending more compute on harder physics instances at inference. A negative result says where the analogy with iterative solvers breaks.

**Shared methods:** Every experiment holds these fixed unless it names the setting as its lever.

- Code: `looped_transolver/` (single-device Transolver++ adaptation, pinned upstream `thuml/Transolver_plus@d5a23bc`), extended as listed under Implementation in the review document. Each run records the git commit, source hashes and data checksums.
- Darcy data (experiments 0 to 4): a new generated set. Fields are thresholded Gaussian random fields with a fixed physical correlation length (smoothing width = grid/8 cells). Each field has two phases with permeability 6/√c and 6·√c, where c is the contrast; c = 4 reproduces the FNO benchmark's values of 3 and 12. The source term is 1 with u = 0 on the boundary. Solutions come from the existing five-point finite-difference solver with residual at most 1e-10. The model input is the coordinates plus log permeability. Training uses 2,000 cases with contrast drawn log-uniformly from 2 to 8 on a 33×33 grid. In-distribution validation has 200 cases and each test level has 200, each split from its own generator seed.
- Model: width 128, 8 heads, 64 slices, MLP ratio 2 (the paper's standard-benchmark setting), stochastic slicing kept in training and evaluation as upstream does. The parameter-matched looped arm LT-LRI-W uses width 320, giving 838,000 parameters against the untied 8-block model's 855,000.
- Training: Adam with a one-cycle schedule at maximum learning rate 1e-3, batch 16, 300 epochs, gradient clipping at norm 1, MSE on train-normalised targets. Checkpoints are selected by in-distribution validation error only, measured at the arm's training maximum loop count (8 for the random-count arms, 4 for the fixed-count arms). Test data never selects a checkpoint or a loop count. Three training seeds per arm, with paired data order and initialisation across arms.
- Primary metric: mean per-case relative L2 error of the solution, after undoing normalisation. Each case is averaged over four fixed evaluation draws of the slicing noise. A noise-off evaluation is reported as a secondary metric, because every extra loop adds a noise draw. Forward FLOPs are measured with PyTorch's FLOP counter for every arm and loop count, and comparisons between architectures are made at matched FLOPs, not matched loop counts.
- Uncertainty: paired hierarchical bootstrap over training seeds and whole test cases (5,000 replicates, two-sided 95% intervals). Correlated mesh points are never resampled. Comparisons that are not primary are labelled exploratory.
- Compute and hygiene: GPU jobs on the cluster (cluster), one job per experiment where possible. The GPU type, update time and peak memory are recorded per trial, and budgets are set after the first experiment's profiling. A run that ends with nonfinite loss or a crash is an infrastructure error; it is rerun once with the same seed and reported.

**Summary table:**

| ID | Control | Intervention | Hypothesis | Metrics and decision | Status and result |
|---|---|---|---|---|---|
| LT0 | Classical solver; untied 4- and 8-block models trained on easy Darcy | Raise contrast and grid size | Each level raises classical iterations by at least 1.3× and untied error; untied models reach at most 2% error on easy cases | Iterations, in-distribution error and error per level; gates everything else | Concluded: all three checks passed (U8 in-distribution error 1.54%) |
| LT1 | Untied 8 blocks; FNO-DEQ; IRNO-style model | Shared block with re-injection and a random loop count, run for more loops | 16 loops beat 4 by at least 2%; 64 loops do not degrade (replication on a new backbone) | Error against loops and FLOPs | Planned |
| LT2 (headline) | Untied 8 blocks; FNO-DEQ; IRNO-style model, on harder test levels | Same shared model, 32 loops | At contrast 32: at least 10% better than untied (H2a) and at least 5% better than the best published baseline at matched FLOPs (H2b) | Error by difficulty level | Planned |
| LT3 | Fixed loops, no re-injection | 2×2 of re-injection and a random loop count | Only the combination makes extra loops help | Gain from 4 to 32 loops per arm | Planned |
| LT4 (headline) | FNO-DEQ solver iterations as a comparison | Per-case convergence of the hidden state | Loops to converge correlate with classical iterations (Spearman at least 0.5) | Rank correlation; early-exit savings | Planned |
| LT5 (appendix) | Untied 8 blocks on five standard benchmarks | The LT1 recipe | Within 2% of untied, and more loops help, on at least 3 of 5 | Error per benchmark | Planned, if LT2 is supported |
| LT6 | Untied 4 blocks (industrial setting) on AirCraft | The LT1 recipe | Matches on unseen shapes; at least 10% better on the unseen Mach number | Surface error per channel | Planned, if LT2 is supported |
| LT7 | Distinct Plasticity test cases | Test cases copied from training | Copied cases show at least 1.5× lower error | Error ratio | Planned |

**paper coverage:** The paper being scoped plays the role of the paper. Its contributions map to levers and experiments as follows.

- C1, test-time looping: lever `EVAL_LOOPS` (1, 2, 4, 8, 16, 32, 64), tested alone in LT1 and with difficulty in LT2. Published comparison methods: FNO-DEQ and an IRNO-style model, run in LT1, LT2 and LT4.
- C2, easy-to-hard generalisation (headline): lever `CONTRAST` (0..7 = 4, 8, 12, 16, 24, 32, 64, 256; headline level 32) is primary. Lever `GRID` (0..2 = 33, 65, 129) is secondary and not claimed. Each is swept alone in LT2, and they are combined at (0,0), (7,0), (0,2) and (7,2).
- C3, training recipe: levers `INJECT` (off, on) and `LOOP_SAMPLING` (fixed 4, uniform 1 to 8), crossed in LT3.
- C4, adaptive compute (headline): a convergence threshold chosen on validation; analysis in LT4.
- C5, generality: the lever `BENCHMARK` (named categories) in LT5 (an appendix result) and LT6.
- C6, benchmark hygiene: lever `SPLIT` (copied, clean) in LT7, on Plasticity only. The duplication was already reported publicly on GitHub; LT7 measures its effect.
- Difficulty calibration underpinning C2 and C4: LT0.

**Gaps and exclusions:**

- Time-dependent problems (Navier–Stokes rollout) are excluded. Autoregressive rollout is already a loop over time and needs its own design.
- Recipe variants from the language-model literature are left for later: concatenation adapters for re-injection, truncated backpropagation through loops, progressive loss, loop-index embeddings and learned halting.
- DrivAerNet++ is excluded for licence (non-commercial) and data size.
- An AirCraft split-leak claim is withdrawn: the Transolver++ paper does not say how its split was drawn. Grid extrapolation is not claimed without a control trained on several resolutions.
- Resolution extrapolation is tested only on Darcy, not on the standard benchmarks.
- Contrast extrapolation also moves the input values outside the training range. Every arm faces the same shift, so comparisons between arms stay fair, but absolute errors at high contrast mix both effects.

**Sequence:**

1. LT0 validates the difficulty lever and that the baseline can learn the easy task. Nothing else runs if it fails.
2. One training job covers LT1 to LT4: 9 arms × 3 seeds = 27 runs. The arms are untied 4, untied 8, five shared-block variants (one of them parameter-matched), FNO-DEQ and an IRNO-style model. LT2 to LT4 reuse its checkpoints with new test sets and analyses. LT7 runs alongside, since it doesn't depend on any looping result.
3. If LT2 is supported, LT5 runs as an appendix and LT6 after re-profiling on 332,000-point meshes.

## LT0: Neural PDE surrogate measurement: does raising permeability contrast make Darcy problems measurably harder, and can an untied Transolver learn the easy setting well?

*Keywords:* PDE surrogate, Darcy flow, problem difficulty, iterative solver, baseline validation, Transolver

**Research question:** Does raising permeability contrast or grid size in a two-phase Darcy problem make it harder, measured both by the iterations a classical solver needs and by the error of a neural surrogate trained only on easy cases, and does that surrogate reach low error on the easy setting?

**Who can use this:** Anyone testing extrapolation or test-time compute in neural PDE solvers. It gives a difficulty scale grounded in classical solver cost, and a check that the baseline has learned the operator before extrapolation is measured.

**Prior work:** In this repository, the width and depth studies on 32×32 Darcy (`docs/parameter-reduction-results.md`, `docs/scaled-experiment-results.md`) trained for 40 epochs on 384 cases and reached about 0.35 relative error. That is far from the published 0.005 at 85×85. Those models had not learned the operator well, which is why this baseline check comes first.

**Baseline task:** Darcy data and training as in the plan record's shared methods. The easy setting is contrast 2 to 8 on a 33×33 grid. Controls: untied 4-block (U4) and 8-block (U8) Transolvers.

**Intervention and values:** Implements the paper's difficulty-calibration step underlying C2 and C4. Levers: `CONTRAST`, ordered 0..3 = 4, 16, 64, 256, and `GRID`, ordered 0..2 = 33, 65 and 129 points per side, each changing only the generated test cases. Each lever is swept alone with the other at baseline, and both are combined at their maximum. The classical measure is the iteration count of unpreconditioned conjugate gradient to a relative residual of 1e-8, on 200 cases per level. The learnability check trains U4 and U8 (configuration IDs LT0-U4 and LT0-U8, three seeds each) and measures in-distribution test error. The neural difficulty check scores the same trained models, with no retraining, at every contrast and grid level. A level counts as harder for neural models only if their error rises there. Test geometries are shared across levels: each field is drawn once on a 129-point grid, then subsampled to 65 and 33 points and assigned each contrast. Differences between levels therefore come from contrast or resolution, not from different layouts. Training time per update and peak memory are profiled for the later budgets.

**Hypothesis:** Stated before the run.

- Median iterations grow monotonically with each lever, by at least 1.3× per level.
- U4 and U8 reach in-distribution relative L2 of at most 0.02 within 300 epochs.
- U8's error rises with each contrast level, with every step's error-ratio interval above 1.

**Decision rule:**

- Supports: both levers raise median iterations monotonically, by at least 1.3× per level, and U8 reaches at most 0.02 in-distribution error. LT1 to LT4 proceed.
- Contradicts: a lever does not raise iterations monotonically, in which case it is dropped as a difficulty axis. Or U8 stays above 0.05 after one budget extension, in which case LT1 to LT4 stop and the setup is redesigned.
- Inconclusive: U8 lands between 0.02 and 0.05. Double the epochs once, then proceed only if it reaches at most 0.02.

The neural difficulty check is decided separately:

- Supports contrast as a neural difficulty axis: U8's error rises at every contrast step, with each ratio interval above 1.
- Contradicts it: the error ratio from contrast 4 to 64 has an interval that includes 1. LT2 is then redesigned around another difficulty axis, such as correlation length or fields near the percolation threshold, before any LT1–LT4 training.
- Inconclusive: the error rises overall but not at every step. LT2 proceeds, and the gap is reported.

**Metrics:** Primary:

- median and interquartile range of CG iterations per level;
- in-distribution relative L2 for U4 and U8, with bootstrap intervals;
- U8's relative L2 at every difficulty level, with step-to-step error ratios and intervals.

Secondary: the per-case rank correlation between U8 error and CG iterations, update time, peak GPU memory and solver residuals.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Approved and launched on 2026-12-07 as one cluster job on cluster (one GPU). Code: `looped_transolver/contrast.py` and `looped_transolver/lt0.py`, config `configs/lt0.json`, workload `workloads/test-time-looping/`. Checkpoints are trained with gradient checkpointing off, a memory setting that does not change the arithmetic. Ran on 2026-12-07 from 20:35 to 23:21 UTC on one NVIDIA B200 (GPU job, code as in commit 8cd6783) and passed all three checks. Median CG iterations rose 1.6 to 1.7 times per contrast step (170, 292, 498, 786) and about 2 times per grid step. U8 reached 1.54% in-distribution error (95% interval 1.43 to 1.64%; U4 1.96%). U8's mean error rose at every contrast step (1.5%, 12.8%, 57%, 82%), and its per-case error had a Spearman correlation of 0.79 with CG iterations. U8 takes 17 ms per update and 2.0 GB at peak. Outputs: `runs/lt0-cluster/` (not committed).

## LT1: Neural PDE surrogate model failures: does running a shared-weight Transolver block for more loops at test time lower its error?

*Keywords:* looped transformer, test-time compute, weight sharing, PDE surrogate, Transolver, recurrent depth

**Research question:** If a shared Transolver block is trained with a random loop count and with the input re-injected at every loop, does running it for more loops at test time lower its error on problems like those it trained on?

**Who can use this:** Teams that want accuracy they can trade for inference compute without retraining. The answer says whether recurrent-depth training carries from language models to neural PDE solvers.

**Prior work:** This experiment is largely a replication on a new backbone, so it is a prerequisite rather than a headline claim.

- FNO-DEQ (Marwah et al., NeurIPS 2023) already shows on Darcy that a weight-tied FNO with input injection improves with more test-time fixed-point iterations.
- Implicit models (Liu, Ding, Osher and Yin, ICLR 2026) and IRNO (Liu et al., ICML 2026) report similar in-distribution gains.
- In this repository, a shared block looped a fixed 4 times matched one untied block (`docs/parameter-reduction-results.md`). Those models never used re-injection or a random loop count, and never ran more loops than in training.

Novelty is scored 2–3 in `literature-survey.md`.

**Baseline task:** Darcy as in the plan record's shared methods, with the in-distribution test set (contrast 4, 33×33 grid). Control: untied 8-block model (configuration LT-U8), which matches the shared model's compute at 8 loops.

**Intervention and values:** Implements paper contribution C1. Lever `EVAL_LOOPS`, the number of shared-block applications at test time, with values 1, 2, 4, 8, 16, 32 and 64. It changes only inference. The shared model trains as configuration LT-LRI: one shared block, a loop count drawn uniformly from 1 to 8 for each batch, and the input embedding added to the block's input before every loop. It is not added to the residual stream, so the update can shrink to zero at a fixed point. Relative to the earlier fixed-loop model this is a combined design (re-injection and random loop count together); LT3 separates the two. LT-LRI matches LT-U8's compute at 8 loops but has about one-sixth of its parameters (137,000 against 855,000). A second shared model, LT-LRI-W, is identical except for width 320, which matches LT-U8's parameter count (838,000). It separates the effect of looping from the effect of size, at about 5.3 times LT-LRI's compute per loop. Untied models cannot vary their depth, so they are evaluated once. Two published baselines are trained as well, three seeds each:

- LT-DEQ: FNO-DEQ, a weight-tied FNO solved to a fixed point.
- LT-IRNO: an IRNO-style shared refinement operator.

Each uses its authors' released code where available, pinned to a commit, or else a reimplementation from the paper. Both follow released code: FNO-DEQ from risteskilab/deq-neural-operators at commit 8bf24bd (Anderson solver, phantom gradient), and IRNO from xiaotianliu-dartmouth/Iterative_Refinement_Neural_Operator at commit d5522dd (a shared U-Net refiner). Departures, fixed before any run:

- Both train with the shared recipe's loss (MSE), not their papers' losses (relative L2 for FNO-DEQ; a multi-step spectral loss for IRNO).
- FNO-DEQ uses 8 Fourier modes instead of 12 (1.07M parameters), and returns the latest solver iterate rather than the lowest-residual one.
- IRNO has no pretrained base operator for this data. Its FNO base trains for the first half of training, then freezes while the refiner trains, and the U-Net has depth 3 instead of 4 (1.13M parameters). Its 3×3 convolutions are not resolution-independent, so its grid-65 and grid-129 results are confounded.
- FLOPs for the FNO models add the FFTs and complex products that PyTorch's counter misses. At LT-LRI's cost for 32 loops (9.3 GFLOPs per case on the 33 grid), the matched budgets are 256 FNO-DEQ iterations and about 60 IRNO steps, and both are evaluated up to those counts. Both are evaluated across their own iteration counts. Every comparison between architectures is made at matched forward FLOPs, measured with PyTorch's FLOP counter, not at matched loop counts.

**Hypothesis:** Stated before the run. LT-LRI's error at 16 loops is at least 2% lower than at 4. Error at 64 loops is no more than 2% above error at 16. The same rule is applied to LT-LRI-W as a secondary result.

**Decision rule:**

- Supports: the improvement from 4 to 16 loops is at least 2%, with the lower end of its paired 95% interval above zero, and 64 loops is within 2% of 16.
- Contradicts: the upper end of the interval for the 4-to-16 improvement is below zero, or error at 64 loops is more than 10% above error at 16.
- Inconclusive: train two more seeds once and reassess. No further seeds are added after that.

**Metrics:** Primary: relative L2 against the number of test-time loops, with the 4-to-16 improvement and its interval. Secondary, all exploratory:

- error against measured forward FLOPs for LT-LRI, LT-LRI-W, LT-U8, LT-DEQ and LT-IRNO;
- in-distribution error of LT-LRI and LT-LRI-W at 8 loops against LT-U8, as a capacity check;
- noise-off error;
- inference time per loop count;
- the training-compute ratio.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Trains in the same job as LT2 to LT4: one cluster job on one GPU, training 9 arm-seed tasks at a time in separate processes (`workloads/test-time-looping/lt1.yaml`). Running tasks side by side changes scheduling only, not any task's arithmetic: a local check gave results identical to running them one at a time.

## LT2: Neural PDE surrogate model failures: can extra test-time loops let a shared-weight Transolver solve harder Darcy problems than it was trained on?

*Keywords:* easy-to-hard generalization, extrapolation, test-time compute, looped transformer, Darcy flow, PDE surrogate

**Research question:** When the problems get harder than anything in training (higher permeability contrast or a finer grid), do extra loops let a shared-block Transolver beat an untied model of fixed depth?

**Who can use this:** Anyone deploying surrogates on inputs harder than the training data. A yes means compute can be spent on demand on hard cases. A no means looped surrogates give no extrapolation advantage.

**Prior work:** This is one of the paper's two headline claims, scored 4 for novelty on the contrast axis.

- Recurrent networks and looped transformers generalise from easy to hard on algorithmic tasks (Schwarzschild et al. 2021; Bansal et al. 2022; Fan et al. 2025).
- For PDEs, no paper was found that uses the loop count to extrapolate to higher Darcy contrast.
- Self-composing neural operators (He, Liu and Xu, 2025) list high-contrast tests as future work, so they are the main risk of being scooped.
- The finer-grid axis overlaps known work on aliasing at untrained resolutions, scored 3, so it is secondary here.

**Baseline task:** The models trained for LT1, with no retraining: LT-LRI, LT-U8, LT-DEQ and LT-IRNO, three seeds each, with LT-LRI-W as a secondary arm. The test sets come from the same generator at the difficulty levels validated in LT0.

**Intervention and values:** Implements paper contribution C2. Lever `CONTRAST`, 0..7 = 4, 8, 12, 16, 24, 32, 64, 256, and lever `GRID`, 0..2 = 33, 65, 129. Contrast 8 is the edge of the training range. Each changes only the test cases. Each lever is swept alone, and the two are combined at (0,0), (7,0), (0,2) and (7,2), 200 cases per cell. `EVAL_LOOPS` runs from 1 to 64 at every level. The primary loop count is fixed in advance at 32, four times the largest training count, so no hard data is used to choose it.

**Hypothesis:** Stated before the run.

- H2a: at contrast 32 on the training grid, LT-LRI at 32 loops has at least 10% lower error than LT-U8.
- H2b: at matched forward FLOPs, LT-LRI is at least 5% better than the better of LT-DEQ and LT-IRNO at contrast 32.
- The loop count with the lowest error rises with contrast.

**Decision rule:** H2a and H2b are judged separately.

- Supports H2a: the improvement over LT-U8 at contrast 32 is at least 10%, with the lower end of its paired 95% interval above zero.
- Contradicts H2a: the upper end of that interval is below 5%, or LT-U8 is better.
- Supports H2b: the improvement over the better published baseline is at least 5%, with the interval above zero. The claim is then new beyond prior weight-tied operators.
- Contradicts H2b: the published baseline is as good or better. The result is then reported as the known fixed-point behaviour reproduced on a Transolver backbone.
- Inconclusive, for either: train two more seeds once and reassess.

Grid extrapolation is secondary and exploratory. It is reported at grid 129 and the training contrast, but not claimed, because there is no control trained on several resolutions.

**Metrics:** Primary: relative L2 for each difficulty level, arm and loop count, and error against measured FLOPs at contrast 32. Secondary: the same comparisons at contrasts 16 and 64, the loop count with the lowest error at each level (exploratory), noise-off error, the grid axis and the combined cell (7,2).

**Status note:** Changed on 2026-12-07 after LT0 and before any LT2 data existed. The headline level moved from contrast 64 to 32, and contrasts 8, 12, 24 and 32 were added. LT0's untied model already had 57% error at contrast 64, where the input values are twice as far out as anything in training, against 12.8% at contrast 16. Contrast 32, four times beyond the training range, leaves room for extra loops to show a gain. Contrasts 16 and 64 are reported as secondary.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Uses the LT1 checkpoints.

## LT3: Neural PDE surrogate model failures: are input re-injection and a random loop count what make extra loops safe and useful for a shared-weight Transolver?

*Keywords:* looped transformer, input injection, overthinking, training recipe, ablation, PDE surrogate

**Research question:** Which part of the recurrent-depth recipe makes extra test-time loops help rather than hurt: re-injecting the input at every loop, drawing a random loop count during training, or both?

**Who can use this:** Anyone building looped surrogates who needs to know which training changes matter. It also tests whether this repository's earlier fixed-loop null result came from the missing recipe.

**Prior work:** Recurrent networks without input recall degrade with extra iterations, called overthinking (Bansal et al. 2022). Recurrent-depth language models are trained with a random iteration count (Geiping et al. 2025). The mechanism is known; confirming it for PDE surrogates is new (novelty 3). This repository's earlier shared models used neither trick.

**Baseline task:** Darcy as in the plan's shared methods. Control: configuration LT-LF4, one shared block with a fixed 4 loops and no re-injection, the earlier study's design.

**Intervention and values:** Implements paper contribution C3. A 2×2 factorial of lever `INJECT` (off, on: the input embedding is added before every loop) and lever `LOOP_SAMPLING` (fixed 4 loops, or a count drawn uniformly from 1 to 8 per batch). Configurations: LT-LF4 (off, fixed), LT-LF4I (on, fixed), LT-LR (off, random) and LT-LRI (on, random, shared with LT1). Three seeds each. Random sampling averages 4.5 loops per update against 4 for fixed, about 12% more training compute; this is declared and measured.

**Hypothesis:** Stated before the run. Only LT-LRI improves from 4 to 32 loops, on both the in-distribution and the contrast-32 test sets. LT-LF4's error rises beyond 4 loops.

**Decision rule:**

- Supports: LT-LRI's gain from 4 to 32 loops exceeds each single-change arm's gain, with paired 95% intervals on the differences above zero, and LT-LF4 degrades beyond 4 loops.
- Contradicts: a single-change arm's gain is within 2% of LT-LRI's, with an interval that includes zero. Then that change alone is enough.
- Inconclusive: report the main effects and their interaction without a ranking, and add no seeds.

**Metrics:** Primary: the relative change in error from 4 to 32 loops, per arm and test set. Secondary: the full error-against-loops curves, and the training-curve stability of each arm.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Trains in the same job as LT1.

## LT4: Neural PDE surrogate model failures: does a looped Transolver's hidden state take longer to settle on problems a classical solver finds harder?

*Keywords:* adaptive computation, convergence, early exit, iterative solver, looped transformer, PDE surrogate

**Research question:** Does the number of loops a shared-block Transolver needs before its hidden state stops changing rise with how many iterations a classical solver needs for the same problem?

**Who can use this:** Anyone wanting per-case adaptive inference cost in surrogates, by stopping when the loops converge. It also tests whether looped models behave like learned iterative solvers.

**Prior work:** This is the paper's second headline claim, scored 4 for novelty. Adaptive computation appears in Universal Transformers, and per-token convergence in recurrent-depth language models (Geiping et al. 2025). No PDE work was found that links a surrogate's latent convergence rate to coefficient contrast or to classical solver iteration counts.

**Baseline task:** Analysis only; no new training. It uses LT-LRI and LT-LR checkpoints from LT1 and LT3, the LT-DEQ checkpoints from LT1, the LT2 test sets, and per-case classical iteration counts from LT0. The same correlation is computed for LT-DEQ's fixed-point solver iterations, as a comparison.

**Intervention and values:** Implements paper contribution C4. The per-case convergence point k* is the first loop t where ‖h(t+1) − h(t)‖ / ‖h(t)‖ falls below a threshold τ. τ is chosen on in-distribution validation as the largest value at which stopping early costs at most 1% error compared with 32 loops. Up to 64 loops are traced, with the slicing noise turned off so that the noise doesn't mask convergence.

**Hypothesis:** Stated before the run. Across all test cases and levels, the Spearman correlation between k* and classical iteration count is at least 0.5, and the median k* rises with each contrast level.

**Decision rule:**

- Supports: Spearman correlation at least 0.5, with the lower end of its bootstrap interval above 0.3, and median k* monotone in contrast.
- Contradicts: the interval includes zero, or the correlation is below 0.2.
- Inconclusive: correlation between 0.2 and 0.5. Report it per difficulty level, and run no extra analyses to rescue it.

**Metrics:** Primary: Spearman correlation between k* and classical iterations, with a case bootstrap interval. Secondary: the same correlation for LT-DEQ's solver iterations; mean loops and error under early exit compared with a fixed 32 loops; and the share of cases that never converge within 64 loops.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Runs after LT1 to LT3.

## LT5: Neural PDE surrogate model failures: does the looped Transolver recipe carry over from Darcy to other PDE families with clean benchmark splits?

*Keywords:* generalization across PDEs, weight sharing, test-time compute, standard benchmarks, Transolver, PDE surrogate

**Research question:** On elasticity, plasticity, transonic airfoil, pipe flow and the published Darcy benchmark, does a shared block trained with the recurrent-depth recipe match an untied Transolver at a fraction of the block parameters, and do extra loops still help?

**Who can use this:** Anyone choosing a surrogate architecture for a new PDE family. It tells them whether one Darcy result predicts behaviour elsewhere.

**Prior work:** Self-composing neural operators report parameter savings, with mixed accuracy, on Darcy, Helmholtz and car surfaces, and FNO-DEQ reports them on Darcy and steady Navier–Stokes. Transolver++ reports untied results on these benchmarks. This repository's split audit found that the standard Plasticity test set is entirely copies of training cases, so the clean split is used here. The literature survey is in progress.

**Baseline task:** The five standard benchmarks staged on the cluster, loaded by `workloads/stage-benchmarks/load.py`:

- Darcy 85×85 with the published split.
- Elasticity, Airfoil and Pipe with the published splits.
- Plasticity with the clean split: training rows 0 to 807, test rows 808 to 887.

Control: untied 8 blocks at the paper's per-benchmark settings (width, heads, slices, epochs as in its Appendix B), configuration LT5-U8. The setting departs from the plan's shared methods only in the data and in those per-benchmark settings.

**Intervention and values:** Implements paper contribution C5. Lever `BENCHMARK`, named categories: darcy85, elasticity, plasticity-clean, airfoil, pipe. The intervention is configuration LT5-LRI, the LT1 recipe (one shared block, random 1 to 8 loops, re-injection), evaluated at 4, 8, 16 and 32 loops. Three seeds per arm and benchmark.

**Hypothesis:** Stated before the run. On at least 3 of 5 benchmarks, LT5-LRI at 16 loops is within 2% of LT5-U8's error at one eighth of the block parameters. On at least 3 of 5, 16 loops beat 4.

**Decision rule:**

- Supports: both counts reach 3 of 5, each benchmark judged by its paired 95% interval.
- Contradicts: 1 or fewer of 5 for either claim.
- Inconclusive: 2 of 5. Report each benchmark separately and add no benchmarks after the fact.

**Metrics:** Primary: relative L2 per benchmark and arm, and the parameter count. Secondary: error against loops, training and inference time, and agreement with the published untied numbers (contextual only).

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned, as an appendix result. Its novelty is low (scored 2, because FNO-DEQ and self-composing operators already show shared-weight parameter savings on several PDEs), so it never delays the headline experiments. It runs only if LT2 is supported, and the budget is set after LT0 profiling.

## LT6: Neural PDE surrogate model failures: does test-time looping help a Transolver predict surface flow on unseen aircraft shapes and an unseen flight condition?

*Keywords:* aircraft CFD, geometry generalization, out-of-distribution, test-time compute, looped transformer, PDE surrogate

**Research question:** On large irregular aircraft surface meshes, does a shared-block Transolver with the recurrent-depth recipe match an untied model on shapes it never saw, and does looping longer help on a Mach number it never saw?

**Who can use this:** Teams building industrial CFD surrogates. They need to know whether looping helps on unseen designs and operating conditions, not only on held-out cases of familiar shapes.

**Prior work:** Transolver++ reports AirCraft results on a 140/10 split whose construction it does not describe. This repository's audit showed that a random case split would leak each test shape through its other flight conditions. Whether the paper's split did is unknown, so no leak is claimed; shape-held-out folds are used because they are the clean design.

**Baseline task:** AirCraft, 150 cases of 331,971 surface points (30 shapes × 5 flight conditions). The model reads positions, normals and the flight condition (Mach, angle of attack, sideslip) and predicts the 6 surface channels. Splits come from `workloads/stage-benchmarks/splits/aircraft.json`: five shape-held-out folds and the held-out Mach 2 condition. Control: untied 4 blocks at the paper's industrial setting (width 256, 8 heads, 32 slices, 200 epochs), configuration LT6-U4.

**Intervention and values:** Implements paper contribution C5. Lever `SPLIT_KIND`, named categories: unseen shapes (5 folds, one seed each) and unseen Mach number (three seeds). The intervention is configuration LT6-LRI, the LT1 recipe, evaluated at 4, 8, 16 and 32 loops.

**Hypothesis:** Stated before the run. On unseen shapes, LT6-LRI at 16 loops is within 2% of LT6-U4, averaged over folds. On the unseen Mach number, it is at least 10% better at 32 loops.

**Decision rule:**

- Supports: both conditions hold, each judged by its paired 95% interval (the fold bootstrap resamples shapes).
- Contradicts: the upper end of the interval for the Mach-number improvement is below 5%, and the error on unseen shapes is more than 5% worse.
- Inconclusive: any other outcome. Report both splits as they stand, without adding folds or seeds.

**Metrics:** Primary: surface relative L2 for each of the 6 channels, and their unweighted mean. Secondary: normal-force coefficient from integrated pressure, error against loops, peak GPU memory and time.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Conditional on LT2 being supported (no longer on LT5), and needs re-profiling at 332,000 points per case. The planning range in `docs/compute-scope.md` is about 90 to 350 reference GPU-hours.

## LT7: Neural PDE surrogate measurement: how much does testing on copies of training cases flatter a surrogate's reported error?

*Keywords:* benchmark leakage, duplicate data, train-test split, PDE surrogate, evaluation hygiene, Plasticity

**Research question:** How much lower is a surrogate's reported error when every test case is a copy of a training case, compared with distinct test cases from the same data?

**Who can use this:** Anyone comparing against published neural-operator results on the Plasticity benchmark, and benchmark maintainers. It turns a known duplication into a measured size of error inflation.

**Prior work:** The duplication itself is already public. GitHub issues neuraloperator/Geo-FNO#17 and neuraloperator/neuraloperator#763 (opened 2026-11-30) report that rows 888 to 986 copy rows 0 to 98, and a later comment confirms that all 80 standard test inputs appear in training. This repository's split audit (2026-12-07) found the same thing independently. No paper was found that measures the effect on reported error. That measurement is the contribution here, scored 3 for novelty. The record credits the GitHub reports.

An earlier draft also covered AirCraft. That part is withdrawn: the Transolver++ paper does not say how its split was drawn, so a leak cannot be shown.

**Baseline task:** An untied 8-block Transolver at the paper's Plasticity setting (configuration LT7-U8), trained on clean training rows 0 to 807, three seeds.

**Intervention and values:** Implements paper contribution C6. Lever `SPLIT`, with values leaky and clean. One trained model is evaluated on two test sets:

- clean rows 808 to 887;
- rows 907 to 986, which are copies of training rows 19 to 98, all inside the clean training set.

This isolates the leak with no change to training. A separate reference run, configuration LT7-U8-legacy, trains on the paper's original split (training rows 0 to 899). It is not part of the leak comparison.

**Hypothesis:** Stated before the run. Error on the copied test set is at least 1.5× lower than on the clean test set.

**Decision rule:**

- Supports: the clean-to-copied error ratio is at least 1.5, with the lower end of its bootstrap interval above 1.
- Contradicts: the interval includes 1, so the duplication does not measurably flatter results.
- Inconclusive: the ratio is above 1 but below 1.5. Report it as measured inflation without a claim of practical importance.

**Metrics:** Primary: the ratio of clean to copied-case error, with intervals over seeds and cases. Secondary: the LT7-U8-legacy error compared with the published 0.0011 (contextual), and the per-case error distribution on copied cases.

**Registration:** Predictions are committed in `docs/test-time-looping/` before launch.

**Timeline:** Planned. Can run alongside LT1 to LT4.

## Implementation

1. **Generator** (`looped_transolver/contrast.py`): done for LT0. `contrast.ensure` adds missing test levels to an existing dataset from the same seed, so new levels share the test geometries and existing files are never rewritten.
2. **Looped arms** (`looped_transolver/looping.py`): one shared block with optional re-injection, a fixed or uniform random training loop count, predictions at several loop counts from one pass, a per-case hidden-state trace, and FLOP counting. The width-128 looped arms start from the untied model's first block, embedding and head for the same seed.
3. **Baselines** (`looped_transolver/baselines.py`): FNO-DEQ and an IRNO-style refinement operator, from the authors' code pinned to a commit where it is released, otherwise reimplemented from the papers.
4. **Runner** (`looped_transolver/lt1.py`, config `configs/lt1.json`): trains every arm with the shared recipe, draws loop counts from a seeded stream shared across arms, chooses checkpoints on validation, and saves per-case errors for every arm, level and loop count. Each run is saved separately, so a preempted job resumes and arms can be split across jobs.
5. **Analysis** (`looped_transolver/lt_analysis.py`): the LT1 to LT4 decision rules as written above, with the paired hierarchical bootstrap; runnable on merged outputs.
6. **Cluster workloads** (`workloads/test-time-looping/`): LT0 done; LT1 to LT4 as one job, or split by arm across GPUs; LT7 later.
7. **LT5, implemented 2026-12-09; it runs only if LT2 is supported:** `looped_transolver/benchmarks.py` (adapters following `workloads/stage-benchmarks/load.py`), `looped_transolver/lt5.py` (runner and decision rule, through LT1's `train_and_save`), config `configs/lt5.json`, workload `workloads/test-time-looping/lt5.yaml` (one GPU per benchmark). Settings and departures from the published scripts (thuml/Transolver `PDE-Solving-StandardBenchmark`):
   - Taken from those scripts: width 128, 8 heads, 64 slices, 500 epochs, and batch sizes pipe 8, airfoil 4, Darcy 4, elasticity 1, plasticity 8.
   - Kept from the shared methods: MLP ratio 2 (the scripts use 1 except for pipe), Adam with clipping at 1 (the scripts use AdamW with weight decay 1e-5 and clipping at 0.1), and MSE on targets standardised per channel (the scripts use relative L2 loss).
   - Validation: the last 10% of each training split selects the checkpoint, so models train on 900 cases (plasticity 727, not 808). The published scripts select on test.
   - Plasticity predicts all 4 channels × 20 time steps at once as 80 outputs; upstream conditions on time. The metric is unchanged: relative L2 over each case's whole trajectory.
   - Darcy uses raw coordinates, not upstream's unified position encoding.
   - Published untied numbers (contextual only) are not in the config yet. They will be copied from the Transolver paper's table before analysis.
   - The parity claim counts a benchmark when the 95% interval of mean(LRI at 16 loops) / mean(U8) − 1 lies below +0.02. The loops claim counts one when the interval of 1 − mean(16 loops) / mean(4 loops) lies above 0.
8. **Later, only if gated in:** the AirCraft pipeline for LT6.

## Open questions for the reviewer


## Decisions already set (change any before approval)

- **Model size:** width 128, 8 heads, 64 slices; the parameter-matched looped arm uses width 320.
- **Thresholds:**
  - LT0: at most 2% in-distribution error.
  - LT1: at least 2% gain from 4 to 16 loops.
  - LT2: at contrast 32, at least 10% better than untied (H2a), and at least 5% better than the best published baseline (H2b).
  - LT4: Spearman correlation of at least 0.5.
  - LT5: at least 3 of 5 benchmarks.
  - LT7: at least 1.5×.
- **Seeds:** three per arm, with one fixed two-seed extension allowed in LT1 and LT2.
- **Compute:** the LT1–LT4 budget is set from LT0's profiling and shown to you before submission.
