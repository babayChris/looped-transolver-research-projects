# Literature survey and novelty assessment: looped (weight-tied) Transolver for neural PDE solving

Date of search: 2026-12-07. Sources: arXiv (abs pages, HTML full text, and the arXiv export API for titles, authors and dates), PMLR / NeurIPS proceedings pages, NeurIPS and ICLR virtual sites, and GitHub issue trackers via `gh`.

How each entry was verified:
- **[V]**: I checked the title, authors and date against arXiv metadata. I also checked the venue on a proceedings or conference page, or in the arXiv comment field.
- **[V-arXiv]**: I checked the title, authors and date on arXiv. I did not verify any venue; the work is a preprint or its venue is unknown to me.
- **[P]**: I verified only partially (title and URL), from search snippets or a conference page.

Claims marked "(read)" come from the full text, which I fetched and read. All other claims come from the abstract.

---

## 1. Annotated bibliography

### 1A. Looped, universal and recurrent-depth transformers, and deep-thinking networks

1. **Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser. "Universal Transformers." ICLR 2019.** https://arxiv.org/abs/1807.03819 [V]
   - Applies one block recurrently over depth and adds per-position ACT halting.
   - This is the origin of the weight-tied transformer and the adaptive halting behind C4.
   - Relevance: it is background only and has no PDE content.

2. **Lan, Chen, Goodman, Gimpel, Sharma, Soricut. "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations." ICLR 2020.** https://arxiv.org/abs/1909.11942 [V; I took the venue from memory and the arXiv listing, not from a proceedings page]
   - Shares parameters across layers to save parameters. This is the NLP precedent for the 36K to 9.8K result.

3. **Schwarzschild, Borgnia, Gupta, Huang, Vishkin, Goldblum, Goldstein. "Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks." NeurIPS 2021.** https://proceedings.neurips.cc/paper/2021/hash/3501672ebc68a5524629080e3ef60aef-Abstract.html (arXiv 2106.04537) [V]
   - Recurrent nets trained on easy prefix-sum, maze and chess instances solve harder ones when given more iterations at test time.
   - This is the template for C2. Its tasks are discrete and algorithmic, not PDEs.

4. **Schwarzschild, Gupta, Ghiasi, Goldblum, Goldstein. "The Uncanny Similarity of Recurrence and Depth."** https://arxiv.org/abs/2102.11011 [V-arXiv]
   - Earlier v1 title: "Thinking Deeply with Recurrence: Generalizing from Easy to Hard Sequential Reasoning Problems."
   - Weight-tied recurrent nets behave like deep feed-forward nets at matched effective depth. This supports C5's claim of parameter savings at equal accuracy.

5. **Bansal, Schwarzschild, Borgnia, Emam, Huang, Goldblum, Goldstein. "End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking." NeurIPS 2022.** https://proceedings.neurips.cc/paper_files/paper/2022/hash/7f70331dbe58ad59d83941dfa7d975aa-Abstract.html (arXiv 2202.05826; the arXiv title says "Logical Extrapolation") [V]
   - Introduces "recall" (re-feeding the input at every iteration) and a progressive loss with a random number of iterations, which together prevent "overthinking".
   - This is the direct source of the C3 recipe, and C3's ablation re-asks its question in a PDE setting.

6. **Giannou, Rajput, Sohn, Lee, Lee, Papailiopoulos. "Looped Transformers as Programmable Computers." ICML 2023, PMLR 202:11398–11442.** https://proceedings.mlr.press/v202/giannou23a.html [V]
   - Shows a looped transformer can emulate iterative algorithms, including linear-algebra routines.
   - This is a theoretical motivation for looped models as iterative solvers.

7. **Yang, Lee, Nowak, Papailiopoulos. "Looped Transformers are Better at Learning Learning Algorithms." ICLR 2024.** https://arxiv.org/abs/2311.12424 [V; venue from the arXiv comment]
   - A looped transformer with input injection matches a standard transformer on in-context regression with fewer than 10% of its parameters.
   - Close in spirit to the project's parameter-efficiency result; the domain is synthetic in-context learning.

8. **Fan, Du, Ramchandran, Lee. "Looped Transformers for Length Generalization." ICLR 2025.** https://arxiv.org/abs/2409.15647 [V; venue from the arXiv comment]
   - Uses an input-dependent number of loops and input injection, and extrapolates to longer inputs by looping more.
   - This is the closest language-side analogue of C2, where "harder" corresponds to "longer".

9. **Saunshi, Dikkala, Li, Kumar, Reddi. "Reasoning with Latent Thoughts: On the Power of Looped Transformers." ICLR 2025.** https://arxiv.org/abs/2502.17416 [V; venue from the arXiv comment]
   - A k-layer model looped L times nearly matches a kL-layer model on reasoning tasks.
   - Supports the parameter-efficiency framing.

10. **Geiping, McLeish, Jain, Kirchenbauer, Singh, Bartoldson, et al. "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach." NeurIPS 2025.** https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract.html (arXiv 2502.05171) [V]
    - A 3.5B model with prelude, recurrent core and coda, trained with a randomly sampled recurrence count and input injection. Test-time recurrence improves reasoning.
    - It also reports that per-token convergence varies with token difficulty, which is a direct precedent for the C4 mechanism in language.
    - C1 ports this recipe to PDEs.

11. **Bae, Kim, Bayat, Kim, Ha, Schuster, et al. "Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation." NeurIPS 2025.** https://neurips.cc/virtual/2025/poster/118085 (arXiv 2507.10524) [V]
    - Per-token routers choose the recursion depth of a shared block.
    - Precedent for adaptive compute (C4) through learned routing rather than convergence monitoring.

12. **Liu, Ding, Osher, Yin. "Expressive Power of Implicit Models: Rich Equilibria and Test-Time Scaling." ICLR 2026.** https://arxiv.org/abs/2510.03638 [V; ICLR 2026 poster page https://iclr.cc/virtual/2026/poster/10009635]
    - (read) The paper argues that the expressivity of implicit (weight-tied fixed-point) models grows with test-time iterations.
    - (read) It includes an FNO-core implicit model on 2D steady Navier–Stokes. Error decreases monotonically over 50 iterations to 0.078, against 0.179 for an explicit FNO with equal parameters.
    - Relevance: this is direct prior evidence for C1 on a PDE with an FNO core, though not with a Transolver backbone or a random-K recipe.

13. **2026 looped-transformer papers relevant to C3 and C4** [all V-arXiv]
    - Yang, Huang, Wang, Mirzasoleiman. "Learning to Extrapolate in Depth with Looped Transformers." https://arxiv.org/abs/2610.14456
      - Proves a *finite extrapolation window* for graph connectivity: too few test-time loops propagate too little, and too many create false connections.
      - Gives a theoretical frame for C3 "overthinking"; any C3 claim that more loops *always* help should be tempered by it.
    - Kim. "Dynamical phase selection controls compute scaling in looped transformers." https://arxiv.org/abs/2608.26556
      - Relates relaxation time and spectral gap of the trained map to the scaling of test-time compute.
      - Relevant to the C4 claim that convergence rate tracks difficulty.
    - Kavuncu, Hafez. "LSTM-UT and Bounded Gated Memory for Looped Transformers." https://arxiv.org/abs/2609.19521
      - Looped models lose the computation past their trained depth on a dynamical rollout, and a fixed decay on the residual stream fixes it.
      - An alternative stabilizer that C3 should include as an ablation arm or discuss.
    - Zemtsov et al. "Rotate the Loop: Blockwise Conformality for Looped Transformers." NeurIPS 2026 workshop. https://arxiv.org/abs/2610.14030
      - The parameterization of state injection decides whether extra loops help.
    - Liang, Jin, Pan. "Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers." https://arxiv.org/abs/2609.33144
    - Kohli, Parthasarathy, Sun, Yao. "Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers." COLM 2026, per the arXiv comment. https://arxiv.org/abs/2604.07822
      - Depth extrapolation works, but overthinking appears.
    - Wang et al. "Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers." https://arxiv.org/abs/2606.18524
    - Li et al. "DeepLoop: Depth Scaling for Looped Transformers." https://arxiv.org/abs/2607.13491
      - These two give practical residual-scaling rules that matter when the loop count K is sampled.
    - You et al. "Improving Test-Time Scaling with Adaptive Looped Transformers." https://arxiv.org/abs/2609.35748
      - Looped LMs show steeper accuracy-per-compute slopes but underperform non-looped models at matched compute.
      - This is a caution for C1: compare at matched FLOPs, not only at matched parameters.
    - Le et al. "Looped Transformers: Architecture, Training, and Inference." Survey. https://arxiv.org/abs/2611.35712
      - Cite it for the design space.

14. **Recurrent depth outside language (closest non-PDE analogues)** [V-arXiv]
    - Wang et al. "LoopREG: Representation Supervision Enables Test-Time Recurrent Depth in Diffusion Transformers." https://arxiv.org/abs/2610.17877
      - Naive recurrence degrades beyond the training depth. With representation supervision, one extra inference visit improves FID.
    - He. "RD-ViT: Recurrent-Depth Vision Transformer for Semantic Segmentation…" https://arxiv.org/abs/2605.03999
      - Dense prediction with a looped block, state injection and ACT. It reports stable behaviour beyond the training iteration count.
      - Small-scale, single-author work.
    - Lai, Quinn, Bao, Gilpin. "Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction." https://arxiv.org/abs/2610.19552
      - Looped transformers emulate dynamical propagators in context, using gradient-descent iterations as recurrent depth.
      - Lightweight models trained on ODEs and PDEs generalize to OOD dynamics.
      - This is the only "looped transformer + PDE" paper I found. Its mechanism (in-context one-step forecasting) differs from a steady-state operator surrogate.

### 1B. Weight sharing, recurrence and fixed points in neural operators

15. **Marwah, Pokle, Kolter, Lipton, Lu, Risteski. "Deep Equilibrium Based Neural Operators for Steady-State PDEs." NeurIPS 2023.** https://arxiv.org/abs/2312.00234 [V; NeurIPS 2023 per the arXiv comment and https://neurips.cc/virtual/2023/poster/70120]
    - (read) Weight-tied FNO (FNO-WT) and FNO-DEQ use **input injection at every layer**.
    - (read) On Darcy (Li et al. data at 85×85), they reach 0.0055 with one 2.37M-parameter block. An untied FNO++ with 7.71M parameters reaches 0.0064.
    - (read) **More fixed-point iterations at test time reduce error, then saturate.**
      - Darcy: 0.0777 at 2 steps, about 0.0057 at 8 steps, then flat.
      - Navier–Stokes: 0.0847 at 24 steps, 0.0744 at 48 steps, 0.0746 at 64 steps.
    - (read) The paper has no distribution-shift test.
    - This is the **closest prior work for C1, C5, and partly C3**: weight-tied operator, input injection, test-time iteration gains on Darcy.

16. **He, Liu, Xu. "Self-composing neural operators for high-frequency and multiscale PDE surrogates."** arXiv 2508.20650 (v1 28 Aug 2025; v2 2 Aug 2026; v1 title: "Self-Composing Neural Operators with Depth and Accuracy Scaling via Adaptive Train-and-Unroll Approach"). https://arxiv.org/abs/2508.20650 [V-arXiv; I found no venue]
    - (read) SC-NO applies a single shared backbone n times. In the Helmholtz/USCT model the coefficients are re-fed at each step, which is input injection.
    - (read) Train-and-Unroll grows depth as a curriculum.
    - (read) Darcy smooth, rough and multiscale: self-composed variants use 3–4× fewer parameters and are slightly *less* accurate. For example, MgNO reaches 0.715 and MgNO-self 0.800 (×10⁻²).
    - (read) On OT Car-CFD with OTNO and OTMgNO backbones, sharing is "competitive" and the gain is training efficiency.
    - (read) There is no test of more compositions at inference than training and no OOD/contrast test.
    - (read) The conclusion lists "stronger high-contrast and out-of-distribution tests" as **future work**, so this group is a plausible near-term competitor on C2.
    - (read) Its theory says extra compositions "recycle the approximation error" down to a bias floor.
    - This is the closest work for C5 and the direct "weight-shared neural operator" citation.

17. **Liu, Shang, Wang, Ren, Yang. "Iterative Refinement Neural Operators are Learned Fixed-Point Solvers: A Principled Approach to Spectral Bias Mitigation." ICML 2026 (Spotlight, per the arXiv comment).** https://arxiv.org/abs/2605.24041 [V-arXiv; venue from the comment]
    - (read) A shared-weight refinement operator (a U-Net) sits on top of a frozen base operator, and the original input is concatenated at each step. It is trained with a fixed K of 4 or 6.
    - (read) It is evaluated up to 2K steps and "remains stable beyond the training horizon". With some step sizes, error diverges for k > 6.
    - (read) Datasets are TR-2D, Active Matter, ERA5 super-resolution and CE-Gauss; there is no Darcy and no harder-instance OOD test.
    - **This is a direct precedent for the C1 phenomenon** (test-time iterations beyond the training horizon in neural operators). It is not looped-backbone depth and has no random K.

18. **You, Zhang, Ross, Lee, Yu. "Learning Deep Implicit Fourier Neural Operators (IFNOs) with Applications to Heterogeneous Material Modeling." CMAME 2022.** https://arxiv.org/abs/2203.08205 [P; I confirmed the arXiv ID and authors via search, and the journal via its DOI listing]
    - Layers share parameters, so the infinite-depth limit is a fixed point. Shallow-to-deep training.
    - An early weight-tied FNO that predates FNO-DEQ.

19. **Ye, Zhang, Wang. "Recurrent Neural Operators: Stable Long-Term PDE Prediction."** https://arxiv.org/abs/2505.20721 [V-arXiv]
    - Recurrence is over *time* (rolling out on its own predictions during training), not over depth.
    - Cite it only to disambiguate the term "recurrent".

20. **Lippe, Veeling, Perdikaris, Turner, Brandstetter. "PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers." NeurIPS 2023 (spotlight).** https://arxiv.org/abs/2308.05732, poster at https://neurips.cc/virtual/2023/poster/71688 [V]
    - Multistep, diffusion-style refinement of each prediction, applied to temporal rollouts.
    - The mechanism differs: noise-level-conditioned denoising, not weight-tied depth. Cite it as an alternative test-time refinement mechanism.

21. **Hsieh, Zhao, Eismann, Mirabella, Ermon. "Learning Neural PDE Solvers with Convergence Guarantees." ICLR 2019.** https://arxiv.org/abs/1906.01200 [P; I took the authors from memory and the title and venue from a search snippet]
    - Learns a correction to a classical iterator with guaranteed convergence. Trained on 64×64 grids and generalizes to larger grids and geometries.
    - This is the "learned iterative solver" lineage. The model *is* an iterative solver, unlike an operator surrogate.

22. **Serrano, Han, Oyallon, Ho, Morel. "Test-time Generalization for Physics through Neural Operator Splitting."** https://arxiv.org/abs/2602.00884 [V-arXiv]
    - Test-time search over compositions of pretrained operators for OOD dynamics.
    - It is another form of "test-time compute for PDEs", via search rather than depth.

23. **Additional adaptive-compute work in neural operators** [V-arXiv / P]
    - "From Uniform to Adaptive: General Skip-Block Mechanisms for Efficient PDE Neural Operators." https://arxiv.org/abs/2511.00032 [P]
      - Gives depth per region in proportion to the complexity of that region.
      - This is the closest PDE precedent for C4, but it uses routing, not convergence.
    - Ibrahim, Burger, Jonathan. "Conformally Calibrated Adaptive Computation in Neural Operators." https://arxiv.org/abs/2611.23440 [V-arXiv]
      - Selects width and modes per input; the axis is width, not loop count.

### 1C. Extrapolation to harder or out-of-distribution PDE instances; resolution

24. **Sakarvadia et al. "The False Promise of Zero-Shot Super-Resolution in Machine-Learned Operators." ICLR 2026.** https://arxiv.org/abs/2510.06646, poster at https://iclr.cc/virtual/2026/poster/10008025 [V]
    - Machine-learned operators, including FNO, alias when run at an untrained resolution. Darcy trained at 16 and tested at 128 shows artifacts.
    - Relevance to C2: any finer-grid extrapolation claim must separate "more loops help" from known discretization-mismatch failure. Run an untied control at each resolution, plus a multi-resolution-trained reference.
    - The results are contested by https://arxiv.org/abs/2512.01421 [P].

25. **Chen, Zhang, Deng. "Learnable composition for neural operators."** https://arxiv.org/abs/2609.03069 [V-arXiv; a NeurIPS 2026 virtual page exists for the title but I did not open it]
    - Composes a frozen local operator to handle *larger* Darcy domains.
    - This is extrapolation by composition in space, not depth. It is a related but distinct easy-to-hard axis.

26. **Out-of-distribution Darcy permeability or contrast tests** [P]
    - Examples: Neural Basis Method, https://arxiv.org/abs/2602.17776; ASNO, https://arxiv.org/abs/2506.11328.
    - These test OOD heterogeneity or contrast, but none uses iteration count as the lever.
    - I found **no** paper that trains a neural operator on low-contrast Darcy and shows test-time depth recovering accuracy at high contrast.

### 1D. Transolver family and ablations

27. **Wu, Luo, Wang, Wang, Long. "Transolver: A Fast Transformer Solver for PDEs on General Geometries." ICML 2024, PMLR 235:53681–53705.** https://proceedings.mlr.press/v235/wu24r.html [V]
    - Defines the Plasticity 900/80 and Pipe protocols that C6 targets.

28. **Luo, Wu, Zhou, Xing, Di, Wang, Long. "Transolver++: An Accurate Neural Solver for PDEs on Million-Scale Geometries." ICML 2025, PMLR 267:41432–41449.** https://proceedings.mlr.press/v267/luo25o.html [V]
    - (read) AirCraft: "over 30 aircraft designs under 5 different incoming flow conditions", "140 training cases and 10 test cases".
    - (read) The paper does **not** state how the split was chosen or whether geometries are held out.
    - The repo's `airplane_dataset.json` is a placeholder listing one train file (`11_2.0_0.0_0.0.h5`) and one test file (`91_2.0_0.0_0.0.h5`). I checked this directly.

29. **Wen, Mishra. "Does Transolver really need a Transformer?"** arXiv 2609.32525 (v1 26 Sep 2026, v2 25 Nov 2026). https://arxiv.org/abs/2609.32525 [V-arXiv]
    - **The ID is correct, but the title in the project notes ("what matters in Transolver") is wrong.** Use the title above.
    - On nine 3D fluid benchmarks, replacing token attention with a fixed linear map leaves accuracy unchanged. Removing slicing and deslicing, or applying them only once, collapses performance.
    - Relevance: this is important for framing. If attention is dispensable but *repeated* slicing matters, then a looped slice/deslice block is the natural unit to tie. The paper does not test weight tying.

30. **Wu, Guo, Li, Dou, Long, He, Matusik. "GeoPT: Scaling Physics Simulation via Lifted Geometric Pre-Training."** https://arxiv.org/abs/2602.20399 [V-arXiv; the "ICML" keyword appears in the template only, so the venue is unconfirmed]
    - (read) AirCraft is used with a 100/50 split (and 140 training samples in one comparison). The text says the benchmark "involves a serious out-of-domain generalization challenge due to the training-test geometry gap".
    - The split procedure is not given. This suggests the *GeoPT* split may already be geometry-held-out, which C6 should check before claiming the community uses a leaky split.

31. Not found: any Transolver variant with shared weights across layers. Searches for "shared/tied/looped/recurrent Transolver" returned nothing.

### 1E. Benchmark hygiene (C6)

32. **GitHub issues reporting the Plasticity duplicates (verified with `gh`)**
    - **neuraloperator/Geo-FNO #17, "Duplicate Samples in Plasticity Dataset".** https://github.com/neuraloperator/Geo-FNO/issues/17
      - Opened 2026-11-30 by `bear-carlson-px`. Reports 99 duplicate pairs in `plas_N987_T20.mat`, with a detection script attached.
      - A comment by `CAOShurong` on 2026-12-06 independently confirms the 99 pairs by exact equality. It states that under the example's first-900/last-80 split, **"All 80 test inputs have an identical training input"** (e.g. rows 19 and 907). It also asks whether `buri_plas_N987_time.mat` keeps the same ordering.
      - No maintainer response so far.
    - **neuraloperator/neuraloperator #763, "Duplicate Entries in Test/Train for Plasticity dataset".** https://github.com/neuraloperator/neuraloperator/issues/763
      - Same author, same date, no comments.
    - **I did not determine whether these issues come from the project's own team.** If they do, they are your own prior disclosure. If they do not, **C6a is already public**, though not in any paper I found.
    - No related issue exists in thuml/Transolver (27 issues checked), thuml/Transolver_plus (13 checked) or thuml/Neural-Solver-Library.

33. **AirCraft leakage**
    - I found no report in papers, GitHub issues or the GeoPT card.
    - Grouped-by-geometry splits are an established practice elsewhere. For example, "Ground-Wing" (https://arxiv.org/abs/2611.04571 [P]) splits by unique geometry so that ride heights of one geometry never straddle train and test.
    - Cite this as practice, not as prior discovery.

34. **McGreivy, Hakim. "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations." Nature Machine Intelligence 2024.** https://arxiv.org/abs/2407.07218 [V; DOI 10.1038/s42256-024-00897-5]
    - The framing reference for the C6 hygiene section.

---

## 2. Novelty table

| | Closest prior work | Already established | What would be new | Novelty (1–5) | Confidence |
|---|---|---|---|---|---|
| **C1** Test-time depth scaling: random-K training plus input injection; more loops at inference lowers error | FNO-DEQ / FNO-WT (Marwah 2023); IRNO (Liu et al., ICML 2026); implicit FNO in Liu–Ding–Osher–Yin (ICLR 2026); Geiping 2025 for the recipe | Weight-tied operators with input injection improve with more test-time iterations on Darcy and NS, then saturate (FNO-DEQ). A shared refinement operator extrapolates to 2× its training horizon (IRNO). | (i) Doing it with a **Transolver (slice-attention) backbone on irregular meshes**. (ii) The **random-K (Geiping) training recipe** in operators. (iii) A clean error-versus-loops curve against matched-FLOP untied controls. | **2–3** | Medium-high. The prior art is strong and I found it easily. |
| **C2** Easy-to-hard extrapolation (contrast up to 256×, finer grids) via longer looping | Schwarzschild 2021 / Bansal 2022 (non-PDE); SC-NO lists high-contrast OOD as future work; Sakarvadia 2026 for resolution | Easy-to-hard via recurrence exists for algorithmic tasks. OOD-contrast Darcy studies exist, but not with depth as the lever. | No paper found that trains an operator on low-contrast or coarse Darcy and shows **test-time depth recovering accuracy on high-contrast or finer instances** against untied controls. | **4** (contrast axis); **3** (resolution axis, confounded with super-resolution literature) | Medium. The field is moving fast and SC-NO's authors flag this exact direction. |
| **C3** Recipe ablation: injection and random K are what make extra loops help; explains the fixed-K null | Bansal 2022 (recall plus progressive loss against overthinking); Geiping 2025; 2026 analyses (finite extrapolation window, LSTM-UT decay, Rotate-the-Loop); IRNO's step-size divergence | In language and algorithmic settings, injection and randomized depth are known prerequisites, and overthinking is documented. | A controlled ablation **in neural operators**, linked to the project's own null result at fixed K. FNO-DEQ already uses injection, so it is not an ablation of it. | **3** | Medium |
| **C4** Per-case hidden-state convergence slows on harder (higher-contrast) cases, mirroring classical iteration counts | Geiping 2025 (per-token convergence varies with difficulty); UT/ACT; MoR; Skip-Block Routing (2511.00032); Kim 2026 (relaxation time vs compute) | Difficulty-dependent convergence in looped LMs. Region-wise adaptive depth in PDE operators via routing. | Showing that **latent convergence rate correlates with physical conditioning (contrast)** and tracks CG or multigrid iteration counts, then using it as a per-sample halting criterion. I found no PDE precedent. | **4** | Medium-low. Hard to search exhaustively, and DEQ papers may report residual-versus-iteration curves without a difficulty analysis. |
| **C5** Generality: parameter efficiency and test-time looping on Pipe, Plasticity, AirCraft (geometry-held-out), Mach-held-out | SC-NO (Darcy, Helmholtz, Car-CFD: sharing is competitive and saves parameters); FNO-DEQ; Saunshi 2025 / ALBERT | Weight sharing in operators gives near-parity at 3–4× fewer parameters. | Transolver-specific evidence on 3D irregular geometry with held-out geometry and condition folds. Incremental unless test-time looping helps OOD folds. | **2** | Medium-high |
| **C6a** Plasticity rows 888–986 duplicate 0–98, so the 900/80 test set is fully duplicated | Geo-FNO #17 and neuraloperator #763 (2026-11-30); a comment on 2026-12-06 confirms all 80 test inputs are duplicated | **Already publicly reported on GitHub**, including the split consequence | Quantifying the impact on published Transolver-family numbers (re-evaluating on de-duplicated tests). A peer-reviewed write-up; I found none in papers. | **1–2** as discovery; **3** as an impact study | High for the GitHub reports. Medium that no paper reports it. |
| **C6b** A random 140/10 AirCraft split leaks test geometries (5 conditions per geometry) | None found. GeoPT asserts a "training-test geometry gap" on its 100/50 split. | Nothing specific. Grouped splits are standard practice elsewhere (Ground-Wing). | A first documentation, if Transolver++'s 140/10 was in fact random by case. **This must be verified**: the paper does not say how it split, and the repo JSON is a placeholder. | **3–4**, conditional | Low-medium. It depends on the actual split used. |

---

## 3. Biggest threats to novelty

1. **FNO-DEQ (Marwah et al., NeurIPS 2023)** already shows three things on Darcy flow:
   - a weight-tied neural operator with **input injection**;
   - **4× fewer parameters** than untied FNO at better accuracy;
   - **error falling with more test-time iterations**, then saturating.

   This pre-empts the generic C1 and C5 claims. The paper must present C1 as "with a Transolver backbone and the random-K recipe, and *extrapolating* in depth to harder instances". It cannot present C1 as "test-time iterations help neural operators".

2. **IRNO (Liu et al., ICML 2026 Spotlight)** shows that shared-weight iterative refinement with the input concatenated stays stable and keeps improving at up to 2× its training horizon in neural operators. It is not looped-backbone depth and has no OOD-difficulty test, but reviewers will cite it against C1.

3. **SC-NO (He, Liu, Xu)** is a weight-shared neural operator on Darcy, Helmholtz and Car-CFD, with a theory of depth-wise error reduction. It explicitly names "stronger high-contrast and out-of-distribution tests" as future work. **This is the highest scoop risk for C2.**

4. **Implicit models (Liu, Ding, Osher, Yin, ICLR 2026)** show expressivity and accuracy improving with test-time iterations for an FNO-core implicit model on NS.

5. **Geo-FNO issue #17 and neuraloperator #763** **scoop C6a outright as a discovery**, unless they are the project's own posts. A comment of 2026-12-06 already states that all 80 test inputs are duplicated.

6. Language-side work (Bansal 2022, Geiping 2025, and many 2026 papers) means C3's *mechanism* is known. Only its PDE confirmation is new.

**No single paper scoops the full combination:** a looped Transolver trained with random K and input injection, tested easy-to-hard on Darcy contrast against untied controls, with convergence tracking difficulty. I found none.

---

## 4. Suggested positioning and venues

**Positioning sentence (draft):**
> "Weight-tied neural operators are known to match untied ones at a fraction of the parameters and to benefit from extra fixed-point iterations in-distribution (Marwah et al., 2023; He et al., 2025; Liu et al., 2026); we show that, when trained with recurrent-depth recipes (randomized loop count and input re-injection), a looped Transolver can spend extra test-time depth to *extrapolate* to harder PDE instances, namely higher-contrast Darcy coefficients unseen in training, and that its per-case latent convergence rate tracks physical difficulty much like classical iterative solvers."

Lead with C2 and C4, and treat C1 and C5 as supporting. Present C3 as the explanation for the earlier null result at fixed K.

**Venues:**
- **Main track:** ICLR 2027 or ICML 2027, if C2 and C4 hold with strong untied, matched-FLOP and DEQ baselines. Include FNO-DEQ and/or IRNO-style refinement as baselines; reviewers will ask.
- **Workshop:** NeurIPS ML4PS or an AI4Science workshop for a C1+C2 Darcy-only version. This is the realistic first target given 32×32 data and small models.
- **C6:** a short note in a NeurIPS Datasets & Benchmarks track or a workshop on reproducibility or benchmarks. Better still, fold it into the main paper's experimental-protocol section. Given the public GitHub reports, frame C6a as "impact of a known duplication on reported results" and C6b as the new finding, once the actual Transolver++ split is confirmed.

---

## 5. Search scope and limits

**What I searched**
- About 30 web searches, standard and extended, covering:
  - looped, universal and recurrent-depth transformers;
  - test-time depth for PDEs and neural operators;
  - DEQ and implicit neural operators; weight-tied and self-composing operators;
  - learned iterative solvers; PDE-Refiner;
  - OOD and contrast Darcy; zero-shot super-resolution;
  - adaptive compute in operators;
  - Transolver follow-ups; Plasticity and AirCraft leakage.
- arXiv metadata, via the export API, for about 40 IDs.
- Full text read of SC-NO v2, FNO-DEQ, IRNO, the Transolver++ AirCraft description, GeoPT's AirCraft details and Liu et al. ICLR 2026.
- GitHub issue lists in thuml/Transolver, thuml/Transolver_plus, thuml/Neural-Solver-Library, neuraloperator/Geo-FNO and neuraloperator/neuraloperator, plus the Transolver++ repo tree and `airplane_dataset.json`.

**What I could not cover**
- I did not search OpenReview review threads directly. I searched no reviews of Transolver or Transolver++ for split complaints.
- The NeurIPS-proceedings PDF fetch of FNO-DEQ returned binary; I used the arXiv HTML instead.
- IRNO's appendix (k=48 extrapolation) and part of GeoPT's appendix were truncated.
- I did not check Google Scholar or Semantic Scholar citation graphs. A forward-citation check on FNO-DEQ, SC-NO and IRNO is the most valuable next step.
- I could not verify a "recurrent-FNO (Abdul Majid et al., 2026)" mentioned by a search engine summary; I found no such paper.
- Some 2026 entries ([V-arXiv]) have no confirmed venue.
- ALBERT's venue (ICLR 2020) and Hsieh et al.'s author list come partly from memory and snippets.
- The arXiv landscape on looped transformers is very active, with about 15 relevant preprints from July to November 2026, so new PDE-specific work could appear at any time.
