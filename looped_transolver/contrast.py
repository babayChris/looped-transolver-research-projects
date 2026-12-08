"""Two-phase Darcy data with controlled difficulty: permeability contrast and grid size.

Protocol: docs/test-time-looping/protocol.md (experiment LT0 and shared methods).

Each case is a thresholded Gaussian random field drawn ONCE on a base grid (129 points per
side by default, smoothing width base/8 cells, so the physical correlation length is fixed).
Coarser grids are exact subsamples of that field, so every test level shares the same
geometries. Permeability is 6/sqrt(c) in one phase and 6*sqrt(c) in the other: c is the
contrast, the geometric mean stays 6, and c=4 gives the FNO benchmark's 3 and 12. The PDE is
-div(a grad u) = 1 with u = 0 on the boundary, solved by data.solve_darcy. Test levels also
record the number of unpreconditioned conjugate-gradient iterations needed for a relative
residual of 1e-8, the classical difficulty measure.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import cg

from .data import darcy_system, sha256, solve_darcy

GEOMETRIC_MEAN = 6.0
CG_RTOL = 1e-8


def phase_fields(rng, count, base):
    fields = np.empty((count, base, base), dtype=bool)
    for i in range(count):
        field = gaussian_filter(rng.normal(size=(base, base)), sigma=base / 8)
        fields[i] = field > field.mean()
    return fields


def subsample(phases, grid):
    base = phases.shape[-1]
    if (base - 1) % (grid - 1):
        raise ValueError(f"grid {grid} does not subsample base {base} exactly")
    step = (base - 1) // (grid - 1)
    return phases[:, ::step, ::step]


def permeability(phase, contrast):
    root = math.sqrt(contrast)
    return np.where(phase, GEOMETRIC_MEAN * root, GEOMETRIC_MEAN / root)


def cg_iterations(coefficient):
    matrix, rhs, _ = darcy_system(coefficient)
    count = [0]

    def tick(_):
        count[0] += 1

    _, info = cg(matrix, rhs, rtol=CG_RTOL, atol=0.0, maxiter=200_000, callback=tick)
    return count[0], int(info)


def _solve(job):
    coefficient, want_cg = job
    solution, residual = solve_darcy(coefficient)
    iterations, info = cg_iterations(coefficient) if want_cg else (-1, 0)
    return solution.astype(np.float32), residual, iterations, info


def _solve_all(coefficients, want_cg, workers):
    jobs = [(a, want_cg) for a in coefficients]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_solve, jobs, chunksize=8))
    else:
        results = [_solve(job) for job in jobs]
    solutions, residuals, iterations, infos = zip(*results)
    if max(residuals) > 1e-9:
        raise RuntimeError(f"direct solver residual {max(residuals):.2e} exceeds tolerance")
    if any(infos):
        raise RuntimeError("conjugate gradient failed to converge on some cases")
    return np.stack(solutions), np.asarray(residuals), np.asarray(iterations)


def levels(config):
    """Test levels: each contrast on the training grid, each grid at the base contrast,
    and the hardest combination. Names look like c16_g33."""
    contrasts, grids = config["test_contrasts"], config["test_grids"]
    c0, g0 = contrasts[0], grids[0]
    out = [(c, g0) for c in contrasts] + [(c0, g) for g in grids[1:]] + [(contrasts[-1], grids[-1])]
    return [(f"c{c:g}_g{g}", c, g) for c, g in dict.fromkeys(out)]


def generate(out_dir, config, workers=1):
    """Write train.npz, val.npz and one test_<level>.npz per level, plus manifest.json."""
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists():
        raise FileExistsError(out_dir / "manifest.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    base, grid = config["base_grid"], config["train_grid"]
    lo, hi = config["train_contrast"]
    seeds = np.random.SeedSequence(config["data_seed"]).spawn(3)
    started, manifest = time.time(), {"config": config, "files": {}, "levels": {}}

    for name, seed, count in (("train", seeds[0], config["n_train"]), ("val", seeds[1], config["n_val"])):
        rng = np.random.default_rng(seed)
        phases = subsample(phase_fields(rng, count, base), grid)
        contrast = np.exp(rng.uniform(math.log(lo), math.log(hi), size=count))
        coeff = np.stack([permeability(p, c) for p, c in zip(phases, contrast)]).astype(np.float32)
        sol, residual, _ = _solve_all(coeff, False, workers)
        np.savez_compressed(out_dir / f"{name}.npz", coeff=coeff, sol=sol, contrast=contrast.astype(np.float32),
                            residuals=residual)

    for name in ("train.npz", "val.npz"):
        manifest["files"][name] = sha256(out_dir / name)
    _write_levels(out_dir, config, levels(config), workers, manifest)
    manifest["seconds"] = round(time.time() - started, 1)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# Settings that determine the training, validation and test shapes. A dataset can only be
# extended with new test levels if these match the config it was generated from.
SHAPE_KEYS = ("data_seed", "base_grid", "train_grid", "train_contrast", "n_train", "n_val", "n_test")


def _write_levels(out_dir, config, wanted, workers, manifest):
    """Solve and write test_<level>.npz for each (name, contrast, grid). The test shapes are
    regenerated from the same seed, so new levels share geometries with existing ones."""
    seeds = np.random.SeedSequence(config["data_seed"]).spawn(3)
    test_phases = phase_fields(np.random.default_rng(seeds[2]), config["n_test"], config["base_grid"])
    for name, contrast, g in wanted:
        coeff = np.stack([permeability(p, contrast) for p in subsample(test_phases, g)]).astype(np.float32)
        sol, residual, iterations = _solve_all(coeff, True, workers)
        path = out_dir / f"test_{name}.npz"
        np.savez_compressed(path, coeff=coeff, sol=sol, contrast=np.full(len(coeff), contrast, np.float32),
                            residuals=residual, cg_iterations=iterations)
        manifest["levels"][name] = {"contrast": contrast, "grid": g}
        manifest["files"][path.name] = sha256(path)
        print(f"generated {name}: median CG iterations {int(np.median(iterations))}", flush=True)


def ensure(out_dir, config, workers=1):
    """Generate the dataset if absent; otherwise add any test levels the config asks for that
    are missing. Existing files are never rewritten."""
    import fcntl

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ".lock", "w") as lock:  # jobs sharing a dataset extend it one at a time
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _ensure_locked(out_dir, config, workers)


def _ensure_locked(out_dir, config, workers):
    if not (out_dir / "manifest.json").exists():
        return generate(out_dir, config, workers)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    mismatched = [k for k in SHAPE_KEYS if manifest["config"].get(k) != config.get(k)]
    if mismatched:
        raise ValueError(f"dataset {out_dir} was generated with different {mismatched}")
    missing = [lv for lv in levels(config) if lv[0] not in manifest["levels"]]
    if missing:
        started = time.time()
        _write_levels(out_dir, config, missing, workers, manifest)
        manifest.setdefault("extensions", []).append(
            {"levels": [lv[0] for lv in missing], "seconds": round(time.time() - started, 1)})
        tmp = out_dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(out_dir / "manifest.json")
    return manifest


def grid_coordinates(grid):
    yy, xx = np.meshgrid(np.linspace(0, 1, grid), np.linspace(0, 1, grid), indexing="ij")
    return np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32)


def normalization(train_path):
    """Scalar statistics (not per point), so one model can be evaluated on any grid."""
    with np.load(train_path) as d:
        log_a, u = np.log(d["coeff"]), d["sol"]
    return {"log_a_mean": float(log_a.mean()), "log_a_std": float(log_a.std()),
            "u_mean": float(u.mean()), "u_std": float(u.std())}


def tensors(path, stats):
    """(x, u): x = [coordinates, standardised log permeability], u = raw solution, both
    flattened to [cases, points, channels]."""
    import torch

    with np.load(path) as d:
        coeff, sol = d["coeff"], d["sol"]
    cases, grid = coeff.shape[0], coeff.shape[1]
    log_a = (np.log(coeff).reshape(cases, -1, 1) - stats["log_a_mean"]) / stats["log_a_std"]
    coords = np.broadcast_to(grid_coordinates(grid), (cases, grid * grid, 2))
    x = np.concatenate([coords, log_a], -1).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(sol.reshape(cases, -1, 1).astype(np.float32))
