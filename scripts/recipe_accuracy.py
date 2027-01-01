"""Analyze four-draw, 200-case relative errors and uncertainty of the late update exponent."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np
if __package__:
    from .analyze_recipe_scaling import BASE, MATCHED, MODES, SEEDS, TRAIN_MAX
else:
    from analyze_recipe_scaling import BASE, MATCHED, MODES, SEEDS, TRAIN_MAX

GROUPS = {"darcy8": ("c4_g33", "c32_g33"), "elasticity": ("elasticity",), "pipe33": ("pipe33",)}
PAIRS = [("LRI", "LF8I"), ("LRI", "LF4I"), ("LR", "LF4"), ("LRI", "LR"), ("LF4I", "LF4"), ("LF8I", "LF4I")]


def weights(nseeds, ncases, reps, seed=20261225):
    """Resample seed indices and case indices independently, then take their Cartesian product."""
    rng = np.random.default_rng(seed)
    a = rng.multinomial(nseeds, np.ones(nseeds)/nseeds, size=reps)
    b = rng.multinomial(ncases, np.ones(ncases)/ncases, size=reps)
    return (a[:, :, None] * b[:, None, :]).reshape(reps, -1) / (nseeds * ncases)


def intervals(values):
    return np.percentile(values, [2.5, 97.5], axis=0).tolist()


def beta_precision(values, w):
    """Preserve every time series as one unit. Use one coefficient per bootstrapped mean."""
    series = values.astype(np.float64)[:, :, :, 2].reshape(w.shape[1], 256)
    u = np.log(np.arange(65,257))
    u -= u.mean()
    slope = -u / (u @ u)
    betas = np.log(w @ series[:, 64:]) @ slope
    return float(np.log(series.mean(axis=0)[64:]) @ slope), intervals(betas), betas


def describe(arm, measurements, counts, w):
    e = np.asarray(measurements, dtype=np.float64)
    if e.shape != (len(SEEDS), 200, len(counts)) or not np.isfinite(e).all() or (e <= 0).any():
        raise ValueError(f"Invalid errors {arm} {e.shape}")
    mean = e.mean(axis=(0, 1))
    boot = w @ e.reshape(-1, len(counts))
    by_seed = e.mean(axis=1)
    best = int(np.argmin(mean))
    t = TRAIN_MAX[arm]
    out = dict(train_max=t, error=dict(zip(counts, mean.tolist())), error_interval=intervals(boot),
               error_by_seed=by_seed.tolist(), min_error=float(mean[best]), argmin=counts[best],
               argmin_by_seed=[counts[k] for k in by_seed.argmin(axis=-1)])
    for tag, first, last in (("max_32",t,32), ("8_32",8,32), ("64_256",64,256), ("max_256",t,256)):
        a, b = counts.index(first), counts.index(last)
        out[tag] = dict(change=float(mean[b]/mean[a]-1), ci=intervals(boot[:,b]/boot[:,a]-1),
                        by_seed=(by_seed[:,b]/by_seed[:,a]-1).tolist(),
                        fraction_worse=float((e[..., b] > e[..., a]).mean()))
    return out, boot


def analyze(base, reps=5000):
    result = {"metadata": {"seeds": SEEDS, "cases": 200, "draws": [1001,1002,1003,1004],
              "bootstrap": {"draws": reps, "seed": 20261225, "coverage": 0.95,
                            "method": "Percentiles. Resample training seeds and whole cases with replacement, "
                                      "paired within dataset across depths and arms. The four draws are averaged."},
              "error": "Per-case relative L2. All errors and changes are fractions.",
              "change": "End mean divided by start mean minus one. Positive means degradation.",
              "comparisons": "At a common inference depth, first arm error divided by second minus one. "
                             "Beta contrasts are additive differences on the 32-case trace sample."},
              "cells": {}, "comparisons": {}}
    weights_e, weights_d = weights(len(SEEDS), 200, reps), weights(len(SEEDS), 32, reps)
    for folder, levels in GROUPS.items():
        root = base / folder
        cfg = json.loads((root/"manifest.json").read_text())["config"]
        counts = cfg["test_counts"]
        if (cfg["seeds"] != SEEDS or cfg["eval_seeds"] != result["metadata"]["draws"]
                or result["metadata"].setdefault("counts", counts) != counts):
            raise ValueError("Inconsistent test configuration")
        for level in levels:
            boots, fits = {}, {}
            with np.load(root/"accuracy.npz") as f:
                for arm in MATCHED:
                    key = f"{arm}/{level}"
                    result["cells"][key], boots[arm] = describe(arm, f[key], counts, weights_e)
            for mode, file in MODES.items():
                with np.load(root/file) as f:
                    for arm in MATCHED:
                        key = f"{arm}/{level}"
                        beta, ci, draws = beta_precision(f[key], weights_d)
                        result["cells"][key][mode] = dict(beta=beta, beta_interval=ci)
                        fits[arm, mode] = draws
            for a, b in PAIRS:
                left, right = (result["cells"][f"{arm}/{level}"] for arm in (a,b))
                comp = result["comparisons"][f"{a}_vs_{b}/{level}"] = {}
                for k in [4, 8, 32, 64, 256]:
                    j = counts.index(k)
                    comp[k] = dict(change=left["error"][k]/right["error"][k]-1,
                                   ci=intervals(boots[a][:,j]/boots[b][:,j]-1))
                for mode in MODES:
                    comp[mode] = dict(beta_diff=left[mode]["beta"]-right[mode]["beta"],
                                     ci=intervals(fits[a,mode]-fits[b,mode]))
    return result


def tabulate(result):
    for key, v in result["cells"].items():
        arm, level = key.split("/")
        row = dict(dataset=level, arm=arm, train_max=v["train_max"], best_measured_k=v["argmin"],
                   min_error=v["min_error"], beta=v["noise_off"]["beta"],
                   beta_low=v["noise_off"]["beta_interval"][0], beta_high=v["noise_off"]["beta_interval"][1])
        for k, e in v["error"].items():
            row[f"error_{k}"] = e
        for tag in ["max_32", "8_32", "64_256", "max_256"]:
            d = v[tag]
            row.update({f"change_{tag}":d["change"], f"low_{tag}":d["ci"][0], f"high_{tag}":d["ci"][1]})
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    path = parser.parse_args().base
    analysis = analyze(path)
    (path/"accuracy.json").write_text(json.dumps(analysis, indent=2, allow_nan=False)+"\n")
    rows = list(tabulate(analysis))
    with (path/"accuracy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
