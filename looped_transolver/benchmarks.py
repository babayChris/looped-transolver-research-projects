"""The five LT5 standard benchmarks, as [cases, points, channels] arrays for the looped runner.

Protocol: docs/test-time-looping/protocol.md#lt5. The loaders follow
workloads/stage-benchmarks/load.py, which mirrors thuml/Transolver's
PDE-Solving-StandardBenchmark/exp_*.py splits and targets, with two changes for this study:

- Plasticity uses the clean split (training rows 0-807, test rows 808-887; the published test
  rows are copies of training rows, see workloads/stage-benchmarks/splits/plasticity.json).
- The last `val_fraction` of each training split is held out for checkpoint selection, so the
  test split never selects a checkpoint (the published scripts select on test).

The model input is the point coordinates followed by any input field, as upstream concatenates
them. Plasticity's 4 deformation channels x 20 time steps are predicted at once as 80 output
channels (upstream conditions on time and loops over the 20 steps instead); its relative L2 is
still over the whole [points, 4, 20] field per case, as upstream's full-trajectory error.

`prepare` reads the raw files once and writes <cache>/<name>.npz, which every training task
then loads; `load` returns training-normalised inputs and raw targets.
"""

import gc
import hashlib
import json
from pathlib import Path

import numpy as np

# Raw-file layout under the staged root (${WORK_ROOT}/datasets/transolver).
PLASTICITY_CLEAN = {"train": (0, 808), "test": (808, 888)}


def grid(h, w):
    x, y = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    return np.stack([x, y], -1).reshape(-1, 2).astype(np.float32)


def _with_pos(pos, field):
    """[cases, points, 2 + channels]: coordinates first, then the input field."""
    return np.concatenate([np.broadcast_to(pos, (len(field), *pos.shape)), field], -1).astype(np.float32)


def elasticity(root):
    s = np.load(root / "elasticity/Meshes/Random_UnitCell_sigma_10.npy").T  # (2000, 972)
    xy = np.load(root / "elasticity/Meshes/Random_UnitCell_XY_10.npy").transpose(2, 0, 1)  # (2000, 972, 2)
    x, y = xy.astype(np.float32), s[..., None].astype(np.float32)
    return x[:1000], y[:1000], x[-200:], y[-200:]


def plasticity(root):
    import scipy.io

    d = scipy.io.loadmat(root / "plasticity/plas_N987_T20.mat")
    inp = d["input"].astype(np.float32)  # (987, 101) die profile
    out = d["output"].astype(np.float32).swapaxes(-2, -1)  # (987, 101, 31, 4, 20)
    field = np.repeat(inp[:, :, None], 31, axis=2).reshape(len(inp), -1, 1)
    x = _with_pos(grid(101, 31), field)
    y = out.reshape(len(out), 101 * 31, 4 * 20)  # channel index = deformation * 20 + time
    (a, b), (c, e) = PLASTICITY_CLEAN["train"], PLASTICITY_CLEAN["test"]
    return x[a:b], y[a:b], x[c:e], y[c:e]


def airfoil(root):
    p = root / "airfoil/naca"
    x = np.stack([np.load(p / "NACA_Cylinder_X.npy"), np.load(p / "NACA_Cylinder_Y.npy")], -1)
    q = np.load(p / "NACA_Cylinder_Q.npy", mmap_mode="r")[:1200, 4]  # Mach number
    x = x[:1200].reshape(1200, -1, 2).astype(np.float32)
    y = np.asarray(q).reshape(1200, -1, 1).astype(np.float32)
    return x[:1000], y[:1000], x[1000:1200], y[1000:1200]


def pipe(root):
    p = root / "pipe"
    x = np.stack([np.load(p / "Pipe_X.npy"), np.load(p / "Pipe_Y.npy")], -1)[:1200]
    q = np.load(p / "Pipe_Q.npy", mmap_mode="r")[:1200, 0]  # horizontal velocity
    x = x.reshape(1200, -1, 2).astype(np.float32)
    y = np.asarray(q).reshape(1200, -1, 1).astype(np.float32)
    return x[:1000], y[:1000], x[-200:], y[-200:]


def darcy85(root):
    import scipy.io

    r, s, parts = 5, 85, []
    for name, n in (("smooth1", 1000), ("smooth2", 200)):
        d = scipy.io.loadmat(root / f"darcy/piececonst_r421_N1024_{name}.mat", variable_names=["coeff", "sol"])
        coeff = d["coeff"][:n, ::r, ::r][:, :s, :s].reshape(n, -1, 1)
        sol = d["sol"][:n, ::r, ::r][:, :s, :s].reshape(n, -1, 1).astype(np.float32)
        parts += [_with_pos(grid(s, s), coeff), sol]
        del d
        gc.collect()
    return tuple(parts)


LOADERS = {"darcy85": darcy85, "elasticity": elasticity, "plasticity-clean": plasticity,
           "airfoil": airfoil, "pipe": pipe}


def split_val(x, y, fraction):
    """Hold out the last `fraction` of the training split (the files are not ordered by any
    property, as the split audit found)."""
    n_val = max(1, round(len(x) * fraction))
    return (x[:-n_val], y[:-n_val]), (x[-n_val:], y[-n_val:])


def prepare(name, root, cache, val_fraction):
    """Write <cache>/<name>.npz once; return its manifest entry. Safe to call again."""
    path = cache / f"{name}.npz"
    if not path.exists():
        train_x, train_y, test_x, test_y = LOADERS[name](Path(root))
        (tx, ty), (vx, vy) = split_val(train_x, train_y, val_fraction)
        tmp = path.with_name(f"{path.name}.tmp")
        with open(tmp, "wb") as handle:
            np.savez(handle, train_x=tx, train_y=ty, val_x=vx, val_y=vy, test_x=test_x, test_y=test_y)
        tmp.replace(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    with np.load(path) as d:
        shapes = {k: list(d[k].shape) for k in d.files}
    return {"file": path.name, "sha256": digest.hexdigest(), "shapes": shapes}


def load(cache, name):
    """(data, sets) in the form lt1.train and lt1.evaluate take: inputs standardised per
    channel with training statistics; targets raw, with per-channel statistics in data["stats"]
    (the trainer standardises them, the evaluator undoes it before the relative L2)."""
    import torch

    with np.load(cache / f"{name}.npz") as d:
        arrays = {k: d[k] for k in d.files}
    x_mean, x_std = arrays["train_x"].mean((0, 1)), arrays["train_x"].std((0, 1)) + 1e-8
    stats = {"u_mean": torch.from_numpy(arrays["train_y"].mean((0, 1))),
             "u_std": torch.from_numpy(arrays["train_y"].std((0, 1)) + 1e-8)}

    def pair(split):
        x = torch.from_numpy((arrays[f"{split}_x"] - x_mean) / x_std).float()
        return x, torch.from_numpy(arrays[f"{split}_y"]).float()

    data = {"stats": stats, "train": pair("train"), "val": pair("val")}
    return data, {"val": data["val"], "test": pair("test")}


def channels(cache, name):
    with np.load(cache / f"{name}.npz") as d:
        return int(d["train_x"].shape[-1]), int(d["train_y"].shape[-1])


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Cache the LT5 benchmarks and report their shapes.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    print(json.dumps({n: prepare(n, args.root, args.cache, args.val_fraction) for n in LOADERS}, indent=2))


if __name__ == "__main__":
    main()
