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
