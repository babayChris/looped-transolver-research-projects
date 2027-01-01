"""Rescore OneScience's frozen HO-FNO Pipe predictions on our Pipe33 output grid.

Run with --fetch to download just the three public arrays, then without flags to
check target alignment and summarize. No third-party code or weights are loaded.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import urllib.request

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.data import sha256
from looped_transolver.looping import build, flops
from scripts.darcy_allocation_baselines import compare, REFERENCE, REPS, SEED
from scripts.recipe_accuracy import weights

REV = "379fcf4f7c5de748d52a1d4fb1a9ee67ae300ec5"
REPO = "https://huggingface.co/OneScience-Group/HO-FNO-Pipe-Flow"
# LFS SHA-256 digests from the pinned model repository's tree API.
FILES = {
    "inputs": "4d727a1b4081fa15a2c56edc913f1c86e7229cf3436078e8e51e68d2a6f10b4b",
    "targets": "ee13aeee2d26f69fb80e364a47c016181312395326440148b27af8ce04ebb442",
    "predictions": "9f0c6082b7adf5943503cf446a1c7e934e05d4bae9a638d13a3aad69bd81c46b",
}
DATA = ROOT / "data/allocation"
HO = DATA / "hofno"
PIPE = DATA / "pipe"
CACHE = DATA / "cache/pipe33.npz"
ARCHIVE = ROOT / "output/test-time-looping/recipe-scaling/pipe33"
OUT = ROOT / "output/test-time-looping/allocation/pipe-ho"


def fetch():
    HO.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = HO / f"{name}.npy"
        if not path.exists():
            tmp = path.with_suffix(".npy.partial")
            url = f"{REPO}/resolve/{REV}/results/{path.name}"
            with urllib.request.urlopen(url, timeout=120) as stream, tmp.open("wb") as output:
                shutil.copyfileobj(stream, output)
            if sha256(tmp) != digest:
                raise ValueError(f"Downloaded hash mismatch for {name}")
            tmp.replace(path)
        if sha256(path) != digest:
            raise ValueError(f"Unexpected local file for {name}")
        print(name, digest, np.load(path, mmap_mode="r").shape, flush=True)


def read_arrays():
    arrays = {}
    for name, digest in FILES.items():
        path = HO / f"{name}.npy"
        if sha256(path) != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        channels = 2 if name == "inputs" else 1
        if a.shape != (200, 129, 129, channels) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {name}")
        arrays[name] = a
    return arrays


def same_array(actual, expected, label):
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError(f"{label} differs from the archive. Cannot pair these cases.")


def check_alignment(arrays, data):
    """Require exact equality after the float32 conversion used in both experiments."""
    if data["splits"] != {"train": [0, 900], "val": [900, 1000], "test": [1000, 1200]}:
        raise ValueError("Unexpected Pipe split")
    if sha256(CACHE) != data["sha256"]:
        raise ValueError("Pipe33 cache does not match recipe-scaling run")
    for key, published in (("X", arrays["inputs"][..., 0]), ("Y", arrays["inputs"][..., 1]),
                           ("Q", arrays["targets"][..., 0])):
        raw = np.load(PIPE / f"Pipe_{key}.npy", mmap_mode="r", allow_pickle=False)
        subset = raw[1000:1200, 0] if key == "Q" else raw[1000:1200]
        same_array(subset.astype(np.float32), published, f"Full-resolution {key}")
    with np.load(CACHE) as z:
        for key, array in (("test_x", "inputs"), ("test_y", "targets")):
            same_array(arrays[array][:, ::4, ::4].reshape(200, 1089, -1), z[key], f"Pipe33 {key}")


def relative_error(arrays, stride):
    p, y = (arrays[k][:, ::stride, ::stride].reshape(200, -1).astype(np.float64)
            for k in ("predictions", "targets"))
    denom = np.linalg.norm(y, axis=1)
    if np.any(denom == 0):
        raise ValueError("Zero target")
    return np.linalg.norm(p - y, axis=1) / denom


def hofno_cost():
    """Analytical estimate from the pinned 8-layer model/config, before output subsampling."""
    c, n, layers, modes = 128, 129**2, 8, 50 * 24
    pointwise = 2 * c**2 + 2 * 4 * c**2  # factor projection, FFN expansion and contraction
    bias_norm = 2 * c + 5 * c + 2 * c  # factor and FFN biases, two RMS scales
    spectral = 2 * c * modes  # separate positive and negative complex weights
    params = 5 * c + (c + 1) + layers * (pointwise + bias_norm + 2 * spectral)
    fft = round(5 * c * n * math.log2(n))
    # A depthwise complex multiplication costs four real multiplies and two real adds.
    estimate = 2 * n * (5 * c + layers * pointwise) + layers * (fft + 6 * spectral)
    return dict(parameters=params, estimated_flops=estimate)


def evaluate(check_only=False):
    arrays = read_arrays()
    full, subset = relative_error(arrays, 1), relative_error(arrays, 4)
    np.testing.assert_allclose(full.mean(), 0.00488773500546813, rtol=1e-6)
    if (full.argmin(), full.argmax()) != (76, 193):
        raise ValueError("Published best and worst samples do not match")
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    cfg, data = manifest["config"], manifest["data"]
    if cfg["seeds"] != [0, 1, 2] or cfg["eval_seeds"] != [1001, 1002, 1003, 1004]:
        raise ValueError("Unexpected LF8I seeds")
    with np.load(ARCHIVE / "accuracy.npz") as z:
        tied = z["LF8I/pipe33"][..., cfg["test_counts"].index(8)].astype(np.float64)
    if tied.shape != (3, 200) or not np.isfinite(tied).all() or np.any(tied <= 0):
        raise ValueError("Unexpected LF8I errors")
    model = build(cfg["arms"]["LF8I"], 0, cfg).eval()
    lf_cost = dict(parameters=model.unique_parameters(), flops=flops(model, torch.zeros(1, 1089, 2), 8))
    if check_only:
        print("Archive checks only. Pairing not yet verified.")
        print("HO-FNO full", full.mean(), "subset", subset.mean(), hofno_cost())
        print("LF8I8", tied.mean(), lf_cost)
        return
    check_alignment(arrays, data)
    w = weights(3, 200, REPS, SEED)
    ext = ("HO-FNO", 8)
    results = compare({ext: np.broadcast_to(subset, tied.shape), REFERENCE: tied}, w)
    results[ext].pop("seed_errors")
    sources = {p: f"{REPO}/blob/{REV}/{p}" for p in (
        "config/config.yaml", "scripts/common.py", "scripts/train.py", "scripts/inference.py",
        "model/ho_fno_pipe.py", "results/inference_metrics.json", "results/best_metrics.json")}
    metadata = dict(
        source=f"{REPO}/tree/{REV}/results", sources=sources, sha256=FILES,
        archive=str(ARCHIVE.relative_to(ROOT)), cache=data, accuracy_sha256=sha256(ARCHIVE / "accuracy.npz"),
        alignment="Rows 1000:1200, Q channel 0. Full meshes and targets identical after float32 conversion. "
                  "Every fourth point on each axis matches the exact cached Pipe33 test inputs and targets.",
        model="OneScience HO-FNO, order 2, width 128, 8 layers, 50x24 modes, seed 2026. "
              "Only the public prediction arrays were scored.",
        lf8i_training_seeds=cfg["seeds"], lf8i_eval_seeds=cfg["eval_seeds"], lf8i_device=manifest["device"],
        metric="Mean case-relative L2 in fractions. Gain = 1 - HO-FNO stride-four mean / LF8I8 mean.",
        bootstrap=dict(seed=SEED, replicates=REPS, coverage=0.95,
                       method="Paired geometry resampling and independent LF8I seed resampling. "
                              "Conditional on the single published HO-FNO prediction set."),
        cost="HO-FNO architecture estimate counts real parameters including two per complex value, pointwise "
             "matmuls, 5CN log2(N) per FFT pair and six real FLOPs per depthwise complex product. LF8I uses "
             "the PyTorch FLOP counter. Per-case, per-draw estimates omit nonspectral elementwise operations.",
        caveats=["OneScience selected epoch 494 of 500 on the same test metric. The interval does not account "
                 "for test-set selection or variability across HO-FNO training seeds.",
                 "HO-FNO trained on 1000 cases and received full 129x129 inputs. LF8I trained on 900, "
                 "validated on 100 and received only 33x33 inputs. The comparison matches scoring points, "
                 "not input resolution or computational budget. The full-grid mean is context only."])
    result = dict(metadata=metadata, hofno=dict(**hofno_cost(), full_error=float(full.mean()),
                  full_median=float(np.median(full)), subset_median=float(np.median(subset)), **results[ext]),
                  lf8i8=dict(**lf_cost, **results[REFERENCE]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "results.npz", indices=np.arange(1000, 1200), hofno_full=full,
                        hofno_subset=subset, lf8i8=tied)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["hofno"], result["lf8i8"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Download and verify the three published arrays")
    mode.add_argument("--check-only", action="store_true", help="Verify archives without pairing or saving")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.fetch:
        fetch()
    else:
        evaluate(args.check_only)
