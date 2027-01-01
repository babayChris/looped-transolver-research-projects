"""Cache the native Elasticity and stride-four Pipe tasks for the recipe study.

Split indices follow workloads/stage-benchmarks/load.py. Pipe uses the first
1,200 cases of the archive, so its test set is 1000:1200, not the last 200.
"""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import benchmarks
from .data import sha256


def pipe33(root):
    """Keep native indices 0,4,...,128 along both axes before flattening in C order."""
    p = Path(root) / "pipe"
    x, y, q = [np.load(p / f"Pipe_{key}.npy", mmap_mode="r") for key in ("X", "Y", "Q")]
    if (len(x) < 1200 or x.shape[1:] != (129, 129) or y.shape != x.shape
            or q.shape != (len(x), 3, 129, 129)):
        raise ValueError(f"Expected native Pipe 129x129 grid with three Q channels, "
                         f"got X={x.shape}, Y={y.shape}, Q={q.shape}")
    xy = np.stack((x[:1200, ::4, ::4], y[:1200, ::4, ::4]), axis=-1)
    velocity = q[:1200, 0, ::4, ::4]
    xy = xy.reshape(1200, 33 * 33, 2).astype(np.float32)
    velocity = velocity.reshape(1200, 33 * 33, 1).astype(np.float32)
    return xy[:1000], velocity[:1000], xy[1000:], velocity[1000:]


def _validate(name, arrays, ranges):
    points = 972 if name == "elasticity" else 33 * 33
    seen = {}
    for split, (lo, hi) in ranges.items():
        for field, channels in (("x", 2), ("y", 1)):
            arr = arrays[f"{split}_{field}"]
            expected = (hi - lo, points, channels)
            if arr.shape != expected or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {name} {split}_{field}, expected finite float32 {expected}, "
                                 f"got {arr.shape} {arr.dtype}. Check the cache and val_fraction.")
        # Hash the entire ordered mesh. Adding zero canonicalizes signed zero.
        # Matching inputs alone would already leak a geometry, even if targets differed.
        for row, mesh in enumerate(arrays[f"{split}_x"], lo):
            digest = hashlib.sha256(np.ascontiguousarray(mesh + np.float32(0))).digest()
            prior, index = seen.setdefault(digest, (split, row))
            if prior != split:
                raise ValueError(f"{name} leakage: duplicate input mesh in {prior} row {index} "
                                 f"and {split} row {row}")


def prepare(name, root, cache, val_fraction=0.1):
    """Write a benchmarks.load-compatible cache and return a JSON-ready manifest."""
    if name not in ("elasticity", "pipe33"):
        raise ValueError(f"Unsupported recipe dataset {name!r}")
    if not 0 < val_fraction < 1 or round(1000 * val_fraction) >= 1000:
        raise ValueError("val_fraction must leave at least one training and validation case")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.npz"
    end = 1000 - max(1, round(1000 * val_fraction))
    ranges = {"train": [0, end], "val": [end, 1000],
              "test": [1800, 2000] if name == "elasticity" else [1000, 1200]}
    if path.exists():
        with np.load(path) as src:
            arrays = {key: src[key] for key in src.files}
        _validate(name, arrays, ranges)
    else:
        loader = benchmarks.elasticity if name == "elasticity" else pipe33
        x, y, test_x, test_y = loader(Path(root))
        (tx, ty), (vx, vy) = benchmarks.split_val(x, y, val_fraction)
        arrays = dict(train_x=tx, train_y=ty, val_x=vx, val_y=vy, test_x=test_x, test_y=test_y)
        _validate(name, arrays, ranges)
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            np.savez(tmp, **arrays)
        Path(tmp.name).replace(path)
    return {"file": path.name, "sha256": sha256(path),
            "shapes": {key: list(arr.shape) for key, arr in arrays.items()},
            "splits": ranges, "split_convention": "zero-based half-open raw row ranges",
            "val_fraction": val_fraction, "exact_input_overlap_across_splits": 0,
            "sampling": ("native 972 points" if name == "elasticity" else
                         "129x129 grid, [::4, ::4], C-order, Q channel 0")}
