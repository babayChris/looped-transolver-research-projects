"""Summarize matched 256-step inference traces across training recipes and PDEs.

Run from the repository root with
    python scripts/analyze_recipe_scaling.py [--base output/test-time-looping/recipe-scaling]

Errors and changes are fractions. A positive error change indicates deterioration.
The same checkpoints, cases and steps recur throughout these descriptive comparisons.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1] / "output/test-time-looping/recipe-scaling"
DATASETS = ("c4_g33", "c32_g33", "elasticity", "pipe33")
FACTORIAL = ("LF4", "LF4I", "LR", "LRI")
MATCHED = (*FACTORIAL, "LF8I")
TRAIN_MAX = {"LF4": 4, "LF4I": 4, "LR": 8, "LRI": 8, "LF8I": 8}
FIELDS = ["state_norm_before_step", "update_norm", "relative_update", "relative_error", "cosine"]
MODES = {"noise_off": "traces.npz", "noise_on": "traces_noise.npz"}
CHECKPOINTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CHANGES = ("change_max_32", "change_8_32", "change_64_256")
SEEDS = [0, 1, 2]
CASES = 32
STEPS = 256


def fit_beta(relative_update, start, end):
    """Negative OLS slope of log mean relative update vs log step, both bounds inclusive."""
    k = np.arange(start, end + 1)
    return float(-np.polyfit(np.log(k), np.log(relative_update[k - 1]), 1)[0])


def summarize(values, arm):
    """One row per arm, dataset and noise mode. Steps in the output are one-based."""
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (len(SEEDS), CASES, STEPS, len(FIELDS)) or not np.isfinite(v).all():
        raise ValueError(f"invalid trace dimensions or nonfinite values for {arm}: {v.shape}")
    by_seed = v.mean(axis=1)
    state, update, relative, error, cosine = v.mean(axis=(0, 1)).T
    if (by_seed[:, 15:, 2] <= 0).any() or (by_seed[:, :, 3] < 0).any():
        raise ValueError(f"nonpositive relative update or negative error for {arm}")
    train_max = TRAIN_MAX[arm]
    if min(state[63], update[63]) <= 0 or (by_seed[:, [train_max - 1, 7, 63], 3] <= 0).any():
        raise ValueError(f"zero denominator in growth ratio or error change for {arm}")

    seed_beta = [fit_beta(x[:, 2], 65, 256) for x in by_seed]
    late_steps = np.arange(65, 257)
    result = {
        "train_max": train_max,
        "beta": fit_beta(relative, 65, 256),
        "beta_by_seed": seed_beta,
        "beta_range": [min(seed_beta), max(seed_beta)],
        "beta_16_64": fit_beta(relative, 16, 64),
        "beta_65_128": fit_beta(relative, 65, 128),
        "beta_129_256": fit_beta(relative, 129, 256),
        "reciprocal_mape": float(np.abs((1 / late_steps) / relative[64:] - 1).mean()),
        "state_growth": float(state[255] / state[63]),
        "update_growth": float(update[255] / update[63]),
        "relative_update_growth": float(relative[255] / relative[63]),
        "cosine_256": float(cosine[255]),
        "error": {str(k): float(error[k - 1]) for k in CHECKPOINTS},
        "error_by_seed": {str(k): by_seed[:, k - 1, 3].tolist() for k in CHECKPOINTS},
        "argmin": int(error.argmin()) + 1,
        "min_error": float(error.min()),
    }
    for key, start, end in zip(CHANGES, (train_max, 8, 64), (32, 32, 256)):
        result[key] = float(error[end - 1] / error[start - 1] - 1)
        result[key + "_by_seed"] = (by_seed[:, end - 1, 3] / by_seed[:, start - 1, 3] - 1).tolist()
    return result


def factorial(cells, dataset):
    """Contrasts on the common four arms only. Compare error at identical inference depths."""
    rows = [cells[f"{arm}/{dataset}"] for arm in FACTORIAL]

    def contrasts(values):
        fixed, fixed_i, random, random_i = values
        return {
            "random_minus_fixed": ((random - fixed) + (random_i - fixed_i)) / 2,
            "injection_minus_none": ((fixed_i - fixed) + (random_i - random)) / 2,
            "interaction": (random_i - random) - (fixed_i - fixed),
        }

    out = {key: contrasts(row[key] for row in rows) for key in ("beta", "change_8_32", "change_64_256")}
    for k in (4, 8, 32, 64, 256):
        out[f"error_{k}"] = contrasts(row["error"][str(k)] for row in rows)
    return out


def read_cells(base, mode):
    """Use all five same-device traces in each split of the matched experiment."""
    cells = {}
    sources = {"darcy8": DATASETS[:2], "elasticity": ("elasticity",), "pipe33": ("pipe33",)}
    for folder, datasets in sources.items():
        path = base / folder / MODES[mode]
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
            expected = {"seeds": SEEDS, "steps": STEPS, "fields": FIELDS, "noise": mode == "noise_on",
                        "dimensions": ["seed", "case", "step", "field"]}
            for key, value in expected.items():
                if key in meta and meta[key] != value:
                    raise ValueError(f"{sidecar}: unexpected {key}")
            if "cases" in meta and meta["cases"] not in (CASES, list(range(CASES))):
                raise ValueError(f"{sidecar}: expected the first {CASES} cases in order")
        with np.load(path, allow_pickle=False) as traces:
            expected = {f"{arm}/{dataset}" for dataset in datasets for arm in MATCHED}
            mismatch = expected ^ set(traces.files)
            if mismatch:
                raise ValueError(f"{path}: missing or unexpected cells {sorted(mismatch)}")
            for key in traces.files:
                arm, _ = key.split("/")
                cells[key] = summarize(traces[key], arm)

    return {f"{a}/{d}": cells[f"{a}/{d}"] for d in DATASETS for a in MATCHED}


def analyze(base):
    results = {
        "metadata": {
            "seeds": SEEDS, "cases_per_seed": CASES, "steps": STEPS, "fields": FIELDS,
            "beta": "Negative log-log slope of mean relative update over steps 65–256 inclusive.",
            "beta_range": "Minimum and maximum of the three seed slopes, each fit after averaging cases.",
            "reciprocal_mape": "Mean absolute fractional error of 1/k on mean relative update, steps 65–256.",
            "growth": "Mean at step 256 divided by mean at step 64. State norm is measured before the step.",
            "error": "Mean per-case relative L2 error after the named step. Argmin covers all 256 steps.",
            "changes": "Ratio of endpoint mean errors minus one. Positive means higher error.",
            "factorial": ("Descriptive differences on LF4, LF4I, LR and LRI. Main effects average the two "
                          "paired contrasts. Interaction is the injection effect at random depth minus that "
                          "at fixed depth. Random 1–8 and fixed 4 differ in both distribution and mean depth."),
        }
    }
    for mode in MODES:
        results[mode] = read_cells(base, mode)
    results["factorial"] = {mode: {ds: factorial(results[mode], ds) for ds in DATASETS} for mode in MODES}
    return results


def csv_rows(results):
    for mode in MODES:
        for key, cell in results[mode].items():
            arm, dataset = key.split("/")
            row = {"dataset": dataset, "arm": arm, "mode": mode, "train_max": cell["train_max"],
                   "beta": cell["beta"], "beta_min": cell["beta_range"][0], "beta_max": cell["beta_range"][1]}
            for name in ("beta_16_64", "beta_65_128", "beta_129_256", "reciprocal_mape", "state_growth",
                         "update_growth", "relative_update_growth", "cosine_256"):
                row[name] = cell[name]
            row["error_max_train"] = cell["error"][str(cell["train_max"])]
            for k in (4, 8, 32, 64, 256):
                row[f"error_{k}"] = cell["error"][str(k)]
            for name in (*CHANGES, "argmin", "min_error"):
                row[name] = cell[name]
            yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    base = parser.parse_args(argv).base
    results = analyze(base)
    (base / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    rows = list(csv_rows(results))
    with (base / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{v:.9g}" if isinstance(v, float) else v for key, v in row.items()})


if __name__ == "__main__":
    main()
