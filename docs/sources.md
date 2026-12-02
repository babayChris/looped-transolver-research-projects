# Sources and provenance

Checked 2026-11-28. This was a targeted primary-source feasibility and compute-scoping review, not a systematic review. No model was trained and no reported time is a local measurement. Sources below support specific facts; the proposed experiment and timing envelopes are our design choices.

## Primary papers

1. **Luo, H., Wu, H., Zhou, H., Xing, L., Di, Y., Wang, J., & Long, M. (2025). Transolver++: An Accurate Neural Solver for PDEs on Million-Scale Geometries.** ICML, PMLR 267, 41432–41449. [Publication record](https://proceedings.mlr.press/v267/luo25o.html), [arXiv v2 full text](https://arxiv.org/html/2502.02414v2), [DOI](https://doi.org/10.48550/arXiv.2502.02414). Read scope: model design, dataset descriptions, configuration table, and industrial implementation notes. Supports the choice of Transolver++ and dataset-specific reference configurations. We did not infer a measured per-update time from this paper. The arXiv v2 implementation table is numbered 7; the conference version's corresponding table is numbered 10.

2. **He, J., Liu, X., & Xu, J. (2026 revision; first posted 2025). Self-composing neural operators for high-frequency and multiscale PDE surrogates.** [arXiv v2](https://arxiv.org/html/2508.20650v2), [DOI](https://doi.org/10.48550/arXiv.2508.20650). Read scope: self-composition definition, Sections 2.5 and 3, Table 1, Section 4.4 and Table 4, and conclusions. Supports parameter sharing as an established neural-operator design and cautions against assuming that fewer parameters improve accuracy. Its backbones and reported costs do not provide Transolver++ timing calibration. Publication status was not independently audited beyond the arXiv record.

3. **Wen, S., & Mishra, S. (2026). Does Transolver really need a Transformer?** [arXiv v1](https://arxiv.org/html/2609.32525v1), [record](https://arxiv.org/abs/2609.32525). Read scope: architecture, ablation suite and protocol, results discussion, and kernel scope. Supports preserving repeated slicing/deslicing as a sensible design inference. Its baseline is Transolver, not a depth-shared Transolver++ experiment. Its “tied” projections concern slicing/deslicing, not sharing the full block over iterations. This is a preprint; this writeup does not claim its conclusions apply universally.

## Pinned upstream code

Official repository: [thuml/Transolver_plus](https://github.com/thuml/Transolver_plus). Inspected commit: [`d5a23bc734a0ebac56384cf72049a26af9673452`](https://github.com/thuml/Transolver_plus/commit/d5a23bc734a0ebac56384cf72049a26af9673452). The repository was identified through the original authors' Transolver README. On 2026-11-30 the unmodified model and its MIT license were vendored in `third_party/Transolver_plus/` for numerical-equivalence tests. The single-device adaptation uses the same transformations with the head extracted and block reuse added; distributed point sharding and the 3D reference grid are outside this pilot.

| Source | Finding relevant to scope |
|---|---|
| [README](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/README.md) | AirCraft is the provided entry point; standard benchmark checkpoints are linked; temperature stability is called out |
| [Model](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/models/Transolver_plus.py) | Output head lives in the final block; attention/MLP are checkpointed; Gumbel slicing also runs during evaluation |
| [Main](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/main_airplane.py) | Industrial model instantiated with four blocks, width 256, eight heads, 32 slices; uses CUDA/NCCL |
| [Launch script](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/scripts/transolver_plus.sh) | Sets one process and 200 epochs, but passes `--eval 1`; running it unchanged does not launch training |
| [Training](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/train_airplane.py) | Normalized MSE training, gradient clipping, Adam, per-update scheduling; loader/step accounting needs validation if batch semantics change |
| [Dataset loader](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/dataset/dataset.py) | Hard-coded split location; custom iterator yields individual cases, so changing a batch argument alone does not establish batching |
| [Example split](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/airplane_dataset.json) | Contains one training file and one test file; not the paper-sized experiment split |

The inspected tree does not contain a complete standard-benchmark training path. A Darcy adapter and runnable training entry point are implementation work, rather than something the current planning repository can launch. No dataset link was downloaded, and availability, license terms, full split reconstruction, and checksums remain to be checked before training.

## Optional price reference

[Runpod GPU pricing](https://www.runpod.io/pricing), checked 2026-11-28. The page displayed A100 SXM 80GB at $2.19/GPU-hour, H100 SXM at $4.39/GPU-hour, and standard network storage below 1TB at $0.07/GB/month. These are optional comparison rates because the owner prefers existing hardware. Rates do not establish performance equivalence between devices. Storage, tax, idle time, and availability can change the bill.

## Search scope and unverified assumptions

Compact-pilot pricing addendum (2026-11-28): [Baseten training pricing](https://www.baseten.co/pricing/) lists A10G 24GB at $0.02012/minute ($1.2072/hour) and A100 80GB at approximately $4/hour. The separate compact budget uses the A10G rate and an unmeasured timing envelope; neither model fit nor training throughput has been verified. Parameter counts in the compact plan are analytic counts of the pinned source shapes, not instantiated-model measurements.

Searches covered Transolver++, looped/recurrent-depth transformers, self-composing neural operators, Transolver with weight sharing, and the official code's training settings. Representative query strings included `"Transolver++" "looped"`, `"Transolver" "recurrent depth"`, `"Transolver" "weight sharing" recurrent`, and `"Self-composing neural operators"`. Sources were selected for direct relevance, primary provenance, and accessible paper sections or code; no exhaustive database export or screening counts were produced.

This search did not establish whether another work already implements the exact proposed sharing pattern. The plan therefore makes no novelty claim. Neither source existence nor publication status establishes that a finding transfers to our model.

Unverified inputs: actual GPUs and availability, dataset access and full splits, implementation behavior after refactoring, training convergence, precision tolerance, peak VRAM, end-to-end update times, inference latency, and statistical power. GPU-hours are calculated from explicit envelopes for these future runs. No source is cited as evidence that our proposed model is already smaller and more accurate.
