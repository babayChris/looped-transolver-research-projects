"""Load every staged benchmark the way the Transolver training scripts do, and export small samples.

Each loader mirrors the split, target selection and downsampling of thuml/Transolver
PDE-Solving-StandardBenchmark/exp_*.py (and Transolver_plus for AirCraft), then reports tensor
shapes and value ranges. A few preprocessed train and test cases per benchmark go to
OUTPUT_DIR/samples/ as .npz, small enough to download and inspect locally.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import scipy.io

K = 2  # train cases exported per benchmark (plus one test case)


def summary(**arrays) -> dict:
    return {k: {"shape": list(v.shape), "min": float(np.min(v)), "max": float(np.max(v)),
                "mean": float(np.mean(v))} for k, v in arrays.items()}


def grid(h: int, w: int) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    return np.stack([x, y], -1).reshape(-1, 2).astype(np.float32)


def elasticity(root: Path):
    s = np.load(root / "elasticity/Meshes/Random_UnitCell_sigma_10.npy").T  # (2000, 972)
    xy = np.load(root / "elasticity/Meshes/Random_UnitCell_XY_10.npy").transpose(2, 0, 1)  # (2000, 972, 2)
    return dict(train_x=xy[:1000], train_y=s[:1000], test_x=xy[-200:], test_y=s[-200:])


SPLITS = Path(__file__).with_name("splits")


def plasticity(root: Path, split: str = "clean"):
    """split: 'clean' (duplicates dropped, 808/80) or 'legacy' (Transolver's 900/80; every test case is
    a copy of a train case). See splits/plasticity.json."""
    rows = json.loads((SPLITS / "plasticity.json").read_text())["splits"][split]
    d = scipy.io.loadmat(root / "plasticity/plas_N987_T20.mat")
    inp = d["input"].astype(np.float32)
    out = d["output"].astype(np.float32).swapaxes(-2, -1)  # (987, 101, 31, 4, 20)
    x = np.repeat(inp[:, :, None], 31, axis=2).reshape(len(inp), -1, 1)
    y = out.reshape(len(out), -1, 4, 20)
    (a, b), (c, e) = rows["train"], rows["test"]
    return dict(train_x=x[a:b], train_y=y[a:b], test_x=x[c:e], test_y=y[c:e], pos=grid(101, 31))


def plasticity_legacy(root: Path):
    return plasticity(root, "legacy")


def airfoil(root: Path):
    p = root / "airfoil/naca"
    x = np.stack([np.load(p / "NACA_Cylinder_X.npy"), np.load(p / "NACA_Cylinder_Y.npy")], -1)
    q = np.load(p / "NACA_Cylinder_Q.npy", mmap_mode="r")[:1200, 4]  # Mach number
    x = x[:1200].reshape(1200, -1, 2).astype(np.float32)
    y = np.asarray(q).reshape(1200, -1).astype(np.float32)
    return dict(train_x=x[:1000], train_y=y[:1000], test_x=x[1000:1200], test_y=y[1000:1200])


def pipe(root: Path):
    p = root / "pipe"
    x = np.stack([np.load(p / "Pipe_X.npy"), np.load(p / "Pipe_Y.npy")], -1)[:1200]
    q = np.load(p / "Pipe_Q.npy", mmap_mode="r")[:1200, 0]  # horizontal velocity
    x = x.reshape(1200, -1, 2).astype(np.float32)
    y = np.asarray(q).reshape(1200, -1).astype(np.float32)
    return dict(train_x=x[:1000], train_y=y[:1000], test_x=x[-200:], test_y=y[-200:])


def ns2d(root: Path):
    u = scipy.io.loadmat(root / "ns2d/NavierStokes_V1e-5_N1200_T20.mat")["u"]  # (1200, 64, 64, 20)
    a, b = u[..., :10].reshape(1200, -1, 10), u[..., 10:20].reshape(1200, -1, 10)
    return dict(train_x=a[:1000], train_y=b[:1000], test_x=a[-200:], test_y=b[-200:], pos=grid(64, 64))


def darcy(root: Path):
    r, s = 5, 85
    out = {}
    for split, name, n in (("train", "smooth1", 1000), ("test", "smooth2", 200)):
        path = root / f"darcy/piececonst_r421_N1024_{name}.mat"
        if split == "test" and not path.exists():
            print("darcy: test file smooth2 not staged, loading train only", flush=True)
            continue
        d = scipy.io.loadmat(path, variable_names=["coeff", "sol"])
        out[f"{split}_x"] = d["coeff"][:n, ::r, ::r][:, :s, :s].reshape(n, -1).astype(np.float32)
        out[f"{split}_y"] = d["sol"][:n, ::r, ::r][:, :s, :s].reshape(n, -1).astype(np.float32)
        del d
        gc.collect()
    out["pos"] = grid(s, s)
    return out


LOADERS = {"elasticity": elasticity, "plasticity": plasticity, "plasticity_legacy": plasticity_legacy,
           "airfoil": airfoil,
           "pipe": pipe, "ns2d": ns2d, "darcy": darcy}


def aircraft_split(root: Path, split: str) -> tuple[list[Path], list[Path]]:
    """Train and test .h5 files for a named split in splits/aircraft.json (geo_fold_0..4, geo_holdout2,
    cond_holdout_ma2, random_cases_leaky)."""
    spec = json.loads((SPLITS / "aircraft.json").read_text())["splits"][split]
    files = sorted(p for p in root.glob("*.h5") if not p.name.endswith("_edge.h5"))

    def is_test(p: Path) -> bool:
        g, ma, al, be = p.stem.split("_")
        if "test_geometries" in spec:
            return int(g) in spec["test_geometries"]
        if "test_conditions" in spec:
            return f"{ma}/{al}/{be}" in spec["test_conditions"]
        return p.stem in spec["test_cases"]

    return [p for p in files if not is_test(p)], [p for p in files if is_test(p)]


def aircraft(root: Path, out: Path | None) -> dict:
    files = sorted(p for p in root.glob("*.h5") if not p.name.endswith("_edge.h5"))
    with h5py.File(files[0]) as f:
        rec = {"cases": len(files), "first": files[0].name, "attrs": {k: float(v) for k, v in f.attrs.items()},
               **summary(pos=f["pos"][:], normals=f["normals"][:], values=f["values"][:])}
    spec = json.loads((SPLITS / "aircraft.json").read_text())["splits"]
    rec["splits"] = {name: [len(x) for x in aircraft_split(root, name)] for name in spec}
    if out:
        for p in (files[0], files[0].with_name(files[0].stem + "_edge.h5")):
            shutil.copy(p, out / f"aircraft_{p.name}")
    return rec


def drivaer(root: Path, out: Path | None) -> dict:
    files = sorted((root / "collated/samples").glob("*.npy"))
    arr = np.load(files[0])
    rec = {"cases": len(files), "first": files[0].name, "columns": "x y z p tau_x tau_y tau_z",
           **summary(sample=arr)}
    if out:
        shutil.copy(files[0], out / f"drivaernetpp_{files[0].name}")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--aircraft", required=True, type=Path)
    args = parser.parse_args()
    out_dir = os.environ.get("OUTPUT_DIR")
    samples = Path(out_dir, "samples") if out_dir else None
    if samples:
        samples.mkdir(parents=True, exist_ok=True)

    report = {}
    for name, fn in LOADERS.items():
        t0 = time.time()
        try:
            d = fn(args.root)
        except OSError as err:  # scipy wraps a missing file in a plain OSError
            report[name] = {"missing": str(err)}
            print(name, "MISSING", err, flush=True)
            continue
        report[name] = {"load_seconds": round(time.time() - t0, 1),
                        **summary(**{k: v for k, v in d.items() if k != "pos"})}
        if samples:
            take = {"train_x": K, "train_y": K, "test_x": 1, "test_y": 1}
            np.savez_compressed(samples / f"{name}.npz",
                                **{k: d[k][:n] for k, n in take.items() if k in d},
                                **({"pos": d["pos"]} if "pos" in d else {}))
        print(name, json.dumps({k: v["shape"] for k, v in report[name].items() if isinstance(v, dict)}), flush=True)
        del d
        gc.collect()

    report["aircraft"] = aircraft(args.aircraft, samples)
    print("aircraft", report["aircraft"]["cases"], "cases", flush=True)
    report["drivaernetpp_sample"] = drivaer(args.root / "drivaernetpp_sample", samples)
    print("drivaernetpp_sample", report["drivaernetpp_sample"]["cases"], "cases", flush=True)

    text = json.dumps(report, indent=2)
    if out_dir:
        Path(out_dir, "load_report.json").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
