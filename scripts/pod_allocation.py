"""Validation-selected proper orthogonal decomposition (POD) with Gaussian kernel ridge.

From the project root, with the two recipe caches available, run
    .venv/bin/python scripts/pod_allocation.py [--datasets elasticity pipe33]

Geometry and fields use supplied point order. Both must have consistent node
correspondence for this model to be useful. It is sensitive to independent
per-example reordering, even when the same physical mesh is represented.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist, cdist, squareform

if __package__:
    from .recipe_accuracy import intervals, weights
else:
    from recipe_accuracy import intervals, weights

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/allocation/cache"
ARCHIVE = ROOT / "output/test-time-looping/recipe-scaling"
OUT = ROOT / "output/test-time-looping/allocation/pod"
DATASETS = {"elasticity": (972, 1800), "pipe33": (1089, 1000)}
RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, "full")
SCALES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
RIDGES = tuple(10.0 ** power for power in range(-10, 1))
SEED, REPS = 20261225, 5000


def relative_l2(prediction, target):
    """One ratio per geometry, operating on the entire physical field."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape")
    norm = np.linalg.norm(target, axis=1)
    if np.any(norm <= 0):
        raise ValueError("Cannot calculate relative error on a zero field")
    error = np.linalg.norm(prediction - target, axis=1) / norm
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite relative error")
    return error


class PODKernel:
    """Training statistics, target basis and Gaussian kernel on registered coordinates."""

    def __init__(self, xy, y):
        xy = np.asarray(xy, dtype=np.float64)
        self.mean = xy.mean(axis=(0, 1))
        self.scale = xy.std(axis=(0, 1)) + 1e-8
        self.x = self.flatten(xy)
        distances = pdist(self.x)
        self.median = float(np.median(distances))
        if not np.isfinite(self.median) or self.median <= 0:
            raise ValueError("Invalid median training distance")
        self.d2 = squareform(distances ** 2)
        self.template = y.mean(axis=0, dtype=np.float64)
        self.centered = y - self.template
        _, _, self.modes = np.linalg.svd(self.centered, full_matrices=False)

    def flatten(self, xy):
        return ((xy - self.mean) / self.scale).reshape(len(xy), -1)

    def predict_centered(self, query_d2, sigma, ridge):
        # Solving against the query kernel gives one set of train-case weights
        # shared by every output coefficient. Ridge is on the unscaled Gram.
        gram = np.exp(-self.d2 / (2 * sigma ** 2))
        gram.flat[::len(gram) + 1] += ridge
        kernel = np.exp(-query_d2 / (2 * sigma ** 2))
        w = cho_solve(cho_factor(gram, lower=True), kernel.T)
        return w.T @ self.centered

    def reconstruct(self, centered, rank):
        # Kernel ridge is linear in the response. Projecting after prediction
        # gives exactly the same field as fitting the POD scores separately.
        if rank == "full":
            return self.template + centered
        basis = self.modes[:rank]
        return self.template + (centered @ basis.T) @ basis

    def select(self, xy, y):
        """Only validation rows enter this grid search. Ties use grid order."""
        d2 = cdist(self.flatten(xy), self.x, metric="sqeuclidean")
        rows = []
        for scale in SCALES:
            sigma = scale * self.median
            for ridge in RIDGES:
                centered = self.predict_centered(d2, sigma, ridge)
                for rank in RANKS:
                    if rank != "full" and rank >= len(self.modes):
                        continue
                    pred = self.reconstruct(centered, rank)
                    error = float(relative_l2(pred, y).mean())
                    rows.append(dict(scale=scale, sigma=sigma, ridge=ridge, rank=rank,
                                     val_error=error))
        return min(rows, key=lambda row: row["val_error"]), rows

    def predict(self, xy, settings):
        d2 = cdist(self.flatten(xy), self.x, metric="sqeuclidean")
        centered = self.predict_centered(d2, settings["sigma"], settings["ridge"])
        return self.reconstruct(centered, settings["rank"])


def compare(candidate, reference, reps=REPS):
    """Paired test cases. Only the looped model has a training-seed dimension."""
    seeds, cases = reference.shape
    if (candidate.shape != (cases,) or not np.isfinite(candidate).all()
            or not np.isfinite(reference).all() or (reference <= 0).any() or (candidate < 0).any()):
        raise ValueError("Expected paired nonnegative candidate and positive reference errors")
    w = weights(seeds, cases, reps, SEED)
    # Marginalize over the looped seeds for deterministic kernel predictions.
    pod = w.reshape(reps, seeds, cases).sum(axis=1) @ candidate
    lf = w @ reference.ravel()
    a, b = float(candidate.mean()), float(reference.mean())
    return dict(error=a, ci95_error=intervals(pod), lf8i8_error=b, ci95_lf8i8=intervals(lf),
                lf8i8_seed_errors=reference.mean(axis=1).tolist(),
                difference=b - a, ci95_difference=intervals(lf - pod),
                gain_vs_lf8i8=1 - a / b, ci95_vs_lf8i8=intervals(1 - pod / lf))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_inputs(dataset, path, manifest):
    nodes, first = DATASETS[dataset]
    data, cfg = manifest["data"], manifest["config"]
    splits = {"train": [0, 900], "val": [900, 1000], "test": [first, first + 200]}
    shapes = {f"{split}_{field}": [b - a, nodes, channels]
              for split, (a, b) in splits.items() for field, channels in (("x", 2), ("y", 1))}
    counts = cfg["test_counts"]
    if (manifest["dataset"] != dataset or data["file"] != path.name or data["shapes"] != shapes
            or data["splits"] != splits or data["sha256"] != digest(path)
            or cfg["seeds"] != [0, 1, 2] or cfg["eval_seeds"] != [1001, 1002, 1003, 1004]
            or 8 not in counts or len(set(counts)) != len(counts)):
        raise ValueError(f"Cache or reference mismatch for {dataset}")


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(dataset, cache=CACHE, archive=ARCHIVE, out=OUT):
    path = cache / f"{dataset}.npz"
    ref = archive / dataset
    manifest = json.loads((ref / "manifest.json").read_text())
    check_inputs(dataset, path, manifest)
    with np.load(path, allow_pickle=False) as data:
        model = PODKernel(data["train_x"], data["train_y"][..., 0])
        chosen, validation = model.select(data["val_x"], data["val_y"][..., 0].astype(float))
        # No refitting on validation cases. Evaluate exactly one selected model.
        prediction = model.predict(data["test_x"], chosen)
        candidate = relative_l2(prediction, data["test_y"][..., 0].astype(float))

    with np.load(ref / "accuracy.npz", allow_pickle=False) as src:
        counts = manifest["config"]["test_counts"]
        errors = src[f"LF8I/{dataset}"]
        if errors.shape != (3, 200, len(counts)):
            raise ValueError("Invalid LF8I archive dimensions")
        reference = errors[:, :, counts.index(8)].astype(float)
    result = dict(dataset=dataset, selected=chosen, validation_count=len(validation),
                  median_train_distance=model.median, **compare(candidate, reference))
    result["metadata"] = {
        "data": manifest["data"], "accuracy_sha256": digest(ref / "accuracy.npz"),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "reference": "LF8I at loop 8, seeds 0,1,2. Within-seed errors average slice draws 1001-1004.",
        "error": "Mean per-case relative L2 in physical units. All results use fractions.",
        "difference": "LF8I mean minus POD mean. Positive favors POD.",
        "gain_vs_lf8i8": "One minus POD mean divided by LF8I mean. Positive favors POD.",
        "kernel": "Flatten XY standardized by training channel. exp(-distance^2/(2*sigma^2)), "
                  "sigma = scale times median pair distance. Add ridge times I to training Gram.",
        "pod": "Subtract training mean field by node. Keep leading right singular vectors of the "
               "centered training fields. Full uses direct field regression without truncation.",
        "selection": "Minimum mean validation error. First grid row breaks ties. No validation refit.",
        "bootstrap": dict(replicates=REPS, seed=SEED, coverage=0.95,
                          method="Percentile. Resample paired whole test cases and LF8I training seeds "
                                 "independently, crossing them. The POD model is deterministic. "
                                 "Conditional on trained models and validation selection."),
        "ordering": "This model depends on the supplied point order. Pipe has corresponding grid "
                    "indices. Elasticity uses raw node indices on irregular meshes, with no extra "
                    "registration. Independent point permutations would change the model.",
    }
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / f"{dataset}_validation.csv", validation)
    first = DATASETS[dataset][1]
    write_table(out / f"{dataset}_cases.csv", [
        dict(raw_row=first + i, pod=float(x), **{f"lf8i8_seed{s}": reference[s, i] for s in range(3)})
        for i, x in enumerate(candidate)])
    (out / f"{dataset}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "metadata"}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    for dataset in parser.parse_args().datasets:
        run(dataset)
