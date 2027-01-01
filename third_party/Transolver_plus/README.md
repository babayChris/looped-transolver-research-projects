# Pinned reference

`Transolver_plus.py` and `LICENSE` are unmodified copies from
[`thuml/Transolver_plus@d5a23bc734a0ebac56384cf72049a26af9673452`](https://github.com/thuml/Transolver_plus/tree/d5a23bc734a0ebac56384cf72049a26af9673452).
Copyright (c) 2025 THUML @ Tsinghua University; MIT license.

The reference is used in numerical tests. The test imports the PyTorch truncated
normal initializer in place of the timm import and removes distributed
all-reduces (identity for a single point shard). Neither change edits the
vendored file. Production implementation lives in `looped_transolver/model.py`.
It extracts the final head, supports weight sharing, and runs on one device.
Multi-GPU point sharding and the upstream 3D reference grid are outside this pilot.

## Direct weight-sharing comparison

`train_airplane.py` is an unmodified copy of the [released training module](https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452/train_airplane.py) under the same MIT license. The direct comparison separately imports this trainer and the original model file, including timm and upstream activation checkpointing. The runner verifies both file digests before training. The earlier single-device implementation in `looped_transolver/model.py` is not used for this experiment.

See [the experiment protocol](../../docs/test-time-looping/direct-sharing.md) for the distinction between this public AirCraft trainer and the unavailable standard-benchmark training code. On a single Mac GPU the runner provides identity reductions for the two single-shard distributed sums. CPU parity tests execute the original collectives in a one-rank Gloo group.
