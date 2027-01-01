"""Fresh Darcy comparison of frozen LT1 baselines to archived recipe-scaling predictions.

Run from the repo root:
    python scripts/darcy_allocation_baselines.py --evaluate U4 U8 --device mps --threads 2
    python scripts/darcy_allocation_baselines.py --evaluate DEQ IRNO --device cpu --threads 3
    python scripts/darcy_allocation_baselines.py --evaluate FNO --device cpu --threads 1
    python scripts/darcy_allocation_baselines.py
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver import contrast
from looped_transolver.data import sha256, solve_darcy
from looped_transolver.looping import build, flops
from looped_transolver.lt1 import noise_on, stochastic
from scripts.recipe_accuracy import intervals, weights

LT1 = ROOT / "runs/lt1-cluster-14f85589ea"
TRAIN = ROOT / "runs/followups/input-check/train.npz"
FRESH = ROOT / "data/darcy-fresh-20261225"
ARCHIVE = ROOT / "output/test-time-looping/recipe-scaling/darcy8"
OUT = ROOT / "output/test-time-looping/allocation/darcy-baselines"
DATASETS = ("c4_g33", "c32_g33")
BASELINES = {"U4": [4], "U8": [8], "DEQ": [5, 32, 64, 65], "IRNO": [6, 15, 16], "FNO": [0]}
TIED = ("LF4", "LF4I", "LR", "LRI", "LF8I")
STEPS = (4, 8, 12)
REFERENCE = ("LF8I", 8)
REPS = 5000
SEED = 20261225


def checkpoint_arm(arm):
    # At zero refinements IRNO returns the standalone frozen FNO.
    return "IRNO" if arm == "FNO" else arm


def source():
    cfg = json.loads((ROOT / "configs/lt1.json").read_text())
    archived = json.loads((ARCHIVE / "manifest.json").read_text())
    paths = {d: FRESH / f"test_{d}.npz" for d in DATASETS}
    original = json.loads((LT1 / "data_manifest.json").read_text())["files"]
    for split in ("train.npz", "val.npz"):
        if original[split] != archived["data"]["sha256"][split]:
            raise ValueError(f"Training split mismatch {split}")
    for path in [TRAIN, *paths.values()]:
        if sha256(path) != archived["data"]["sha256"][path.name]:
            raise ValueError(f"Data mismatch {path}")
    for name in ("seeds", "eval_seeds", "eval_batch", "width", "heads", "slices", "mlp_ratio",
                 "epochs", "batch_size", "lr", "eval_every", "reference_depth"):
        if cfg[name] != archived["config"][name]:
            raise ValueError(f"Config mismatch {name}")
    return cfg, archived, paths


def evaluate(arms, device):
    cfg, manifest, paths = source()
    stats = contrast.normalization(TRAIN)
    data = {d: contrast.tensors(p, stats) for d, p in paths.items()}
    OUT.mkdir(exist_ok=True, parents=True)
    for arm in arms:
        counts = BASELINES[arm]
        errors = {d: [] for d in DATASETS}
        meta = {"arm": arm, "steps": counts, "device": str(device), "torch": torch.__version__,
                "checkpoints": {}, "data": manifest["data"]["sha256"]}
        for seed in cfg["seeds"]:
            t = time.perf_counter()
            source_arm = checkpoint_arm(arm)
            checkpoint = LT1 / "checkpoints" / f"{source_arm}_seed{seed}.pt"
            model = build(cfg["arms"][source_arm], seed, cfg)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(device).eval()
            meta["checkpoints"][checkpoint.name] = sha256(checkpoint)
            meta["draws"] = len(cfg["eval_seeds"]) if stochastic(model) else 1
            for d, (x, u) in data.items():
                result = noise_on(model, x, u, stats, device, counts, cfg)
                errors[d].append(np.stack([result[k] for k in counts], -1))
                print(arm, seed, d, np.mean(errors[d][-1], 0), f"{time.perf_counter()-t:.2f}s", flush=True)
        np.savez_compressed(OUT / f"{arm}.npz", metadata=json.dumps(meta), **errors)


def read_errors(cfg, manifest):
    """Pair by training seed and case index, after validating ordering and source files."""
    series = {d: {} for d in DATASETS}
    sources = {}
    for arm, counts in BASELINES.items():
        src = checkpoint_arm(arm)
        with np.load(OUT / f"{arm}.npz") as z:
            meta = json.loads(z["metadata"].item())
            checkpoints = {f"{src}_seed{s}.pt": sha256(LT1 / "checkpoints" / f"{src}_seed{s}.pt")
                           for s in cfg["seeds"]}
            draws = len(cfg["eval_seeds"]) if arm in ("U4", "U8") else 1
            if (meta["arm"], meta["steps"], meta["draws"], meta["checkpoints"], meta["data"]) != (
                    arm, counts, draws, checkpoints, manifest["data"]["sha256"]):
                raise ValueError(f"Inconsistent results for {arm}")
            sources[arm] = meta
            for d in DATASETS:
                add_columns(series[d], arm, z[d], counts, counts, cfg)
    with np.load(ARCHIVE / "accuracy.npz") as z:
        for d in DATASETS:
            for arm in TIED:
                add_columns(series[d], arm, z[f"{arm}/{d}"], manifest["config"]["test_counts"], STEPS, cfg)
    return series, sources


def add_columns(series, arm, array, counts, wanted, cfg):
    if (array.shape != (len(cfg["seeds"]), cfg["n_test"], len(counts))
            or not np.isfinite(array).all() or np.any(array <= 0)
            or len(set(counts)) != len(counts)):
        raise ValueError(f"Bad accuracy array for {arm}")
    for k in wanted:
        series[arm, k] = array[..., counts.index(k)].astype(np.float64)


def cost_table(cfg, manifest):
    """Count one standalone forward, including the FNO correction from LT1."""
    existing = json.loads((LT1 / "flops.json").read_text())
    x = torch.zeros(1, cfg["train_grid"] ** 2, 3)
    table = {}
    for arm, counts in {**BASELINES, **dict.fromkeys(TIED, STEPS)}.items():
        src = checkpoint_arm(arm)
        spec = (manifest["config"] if arm in TIED else cfg)["arms"][src]
        model = build(spec, 0, cfg).eval()
        for s in cfg["seeds"]:
            name = f"{src}_seed{s}"
            rec = (manifest["records"][name] if arm in TIED else
                   json.loads((LT1 / "records" / f"{name}.json").read_text()))
            if (rec["arm"], rec["seed"], rec["spec"], rec["parameters"], rec["select_loops"]) != (
                    src, s, spec, model.unique_parameters(), model.select_loops):
                raise ValueError(f"Wrong architecture in record for {name}")
        parameters = model.unique_parameters()
        if arm == "FNO":
            parameters = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.base.parameters())
        for k in counts:
            cost = flops(model, x, k)
            if existing.get(src, {}).get(str(k), cost) != cost:
                raise ValueError(f"FLOP count changed for {arm} at {k}")
            table[arm, k] = dict(parameters=parameters, flops=cost,
                                 standard_depth=(k == model.select_loops) if arm != "FNO" else None)
    budget = table[REFERENCE]["flops"]
    for arm, k in (("DEQ", 65), ("IRNO", 15)):
        model = build(cfg["arms"][arm], 0, cfg).eval()
        if not table[arm, k]["flops"] <= budget < flops(model, x, k + 1):
            raise ValueError(f"{arm} no longer matches the budget at {k}")
    return table


def compare(series, w):
    """Ratio of paired means, with one common bootstrap for all strategies."""
    keys = list(series)
    ref = keys.index(REFERENCE)
    values = np.stack(list(series.values()), axis=-1).astype(np.float64)
    by_seed = values.mean(axis=1)
    means = by_seed.mean(axis=0)
    boot = w @ values.reshape(-1, len(keys))
    gain = 1 - means / means[ref]
    boot_gain = 1 - boot / boot[:, [ref]]
    return {key: dict(error=float(means[i]), ci95_error=intervals(boot[:, i]),
                      seed_errors=by_seed[:, i].tolist(), gain_vs_lf8i8=float(gain[i]),
                      ci95_vs_lf8i8=intervals(boot_gain[:, i])) for i, key in enumerate(keys)}


def direct_check(path):
    """The targets come from this same discretization, so this checks roundoff only."""
    with np.load(path) as z:
        coeff, target = z["coeff"], z["sol"].astype(np.float64)
    solutions, residuals = zip(*(solve_darcy(a) for a in coeff))
    error = np.linalg.norm(np.stack(solutions) - target, axis=(1, 2)) / np.linalg.norm(target, axis=(1, 2))
    return dict(cases=len(coeff), error=float(error.mean()), max_error=float(error.max()),
                max_linear_residual=max(residuals))


def summary():
    cfg, manifest, paths = source()
    series, sources = read_errors(cfg, manifest)
    costs = cost_table(cfg, manifest)
    w = weights(len(cfg["seeds"]), cfg["n_test"], REPS, SEED)
    metadata = dict(
        error="Mean case-relative L2, fractional units. Four slice draws averaged for Transolvers.",
        gain="1 minus candidate mean divided by LF8I at 8 mean. Positive favors the candidate.",
        bootstrap=dict(replicates=REPS, seed=SEED, coverage=0.95,
                       method="Percentile. Cartesian product of independently resampled training seeds and "
                              "whole geometries, paired across models and depths. No multiplicity correction."),
        seeds=cfg["seeds"], cases=cfg["n_test"], eval_seeds=cfg["eval_seeds"], batch=cfg["eval_batch"],
        budget=costs[REFERENCE]["flops"], matched={"DEQ": 65, "IRNO": 15, "U8": 8},
        parameters="Unique real scalars, counting two per complex parameter.",
        flops="One 33x33 forward at the indicated depth per draw. PyTorch counter plus LT1 analytical "
              "FFT/complex corrections. FLOPs are estimates, not measured runtime.",
        notes=["Fixed depths, with no best-depth selection on these cases. DEQ65 and IRNO15 are the "
               "largest integer step counts under the LF8I8 forward budget. DEQ5 is the prior short control.",
               "FNO is the frozen base from the first 150 training epochs of IRNO, evaluated alone at zero "
               "refinements. IRNO counts include the base. DEQ and IRNO use local LT1 adaptations.",
               "The tied archive and untied results use different backends. Slice draws are averaged within "
               "each model, not paired across backends. Only three training seeds contribute uncertainty.",
               "Direct solves use the label generator on the stored coefficients. This is a numerical "
               "consistency check, not an independent reference or a throughput comparison."],
        archive=dict(folder=str(ARCHIVE.relative_to(ROOT)), sha256=sha256(ARCHIVE / "accuracy.npz"),
                     device=manifest["device"], torch=manifest["torch"], data=manifest["data"]),
        sources=sources)
    rows = []
    for d in DATASETS:
        for (arm, k), stats in compare(series[d], w).items():
            rows.append(dict(dataset=d, arm=arm, steps=k, **costs[arm, k], **stats))
    return dict(metadata=metadata, rows=rows, direct_solve={d: direct_check(p) for d, p in paths.items()})


def write(result):
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (OUT / "summary.csv").open("w", newline="") as file:
        keys = ("dataset", "arm", "steps", "parameters", "flops", "standard_depth", "error", "gain_vs_lf8i8")
        writer = csv.writer(file)
        writer.writerow([*keys, "error_low", "error_high", "gain_low", "gain_high", "seed0", "seed1", "seed2"])
        for r in result["rows"]:
            writer.writerow([*(r[k] for k in keys), *r["ci95_error"], *r["ci95_vs_lf8i8"], *r["seed_errors"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", nargs="+", choices=list(BASELINES),
                        help="Only evaluate these baselines. Omit to summarize all completed evaluations.")
    parser.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.evaluate:
        if args.device == "mps" and set(args.evaluate) - {"U4", "U8"}:
            parser.error("Use CPU for Fourier baselines")
        evaluate(args.evaluate, torch.device(args.device))
    else:
        write(summary())
