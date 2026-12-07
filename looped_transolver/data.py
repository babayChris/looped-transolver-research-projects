"""Darcy data generation, benchmark loading and train-only normalization."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def darcy_system(coefficient):
    """Sparse system of -div(a grad u)=1 on the unit square with u=0 on the boundary.

    Symmetric conservative five-point finite differences with harmonic face
    permeability. Only interior nodes are unknowns. Returns (matrix, rhs, n), where n
    is the interior size per side.
    """
    a = np.asarray(coefficient, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 5:
        raise ValueError("coefficient must be a square grid of size >=5")
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("coefficient must be finite and positive")
    n = a.shape[0] - 2
    center = a[1:-1, 1:-1]
    face = lambda neighbor: 2 * center * neighbor / (center + neighbor)
    left, right = face(a[1:-1, :-2]), face(a[1:-1, 2:])
    down, up = face(a[:-2, 1:-1]), face(a[2:, 1:-1])
    # Break horizontal links at row boundaries in the flattened grid.
    horizontal = -right.ravel()[:-1].copy()
    horizontal[np.arange(n - 1, n * n - 1, n)] = 0
    vertical = -up.ravel()[:-n]
    matrix = diags(
        [vertical, horizontal, (left + right + down + up).ravel(), horizontal, vertical],
        [-n, -1, 0, 1, n], format="csr",
    ) * (a.shape[0] - 1) ** 2
    return matrix, np.ones(n * n), n


def solve_darcy(coefficient):
    """Direct solve of darcy_system; returns solution and relative linear-system residual."""
    matrix, rhs, n = darcy_system(coefficient)
    interior = spsolve(matrix, rhs)
    residual = np.linalg.norm(matrix @ interior - rhs) / np.linalg.norm(rhs)
    solution = np.zeros(np.shape(coefficient), dtype=np.float64)
    solution[1:-1, 1:-1] = interior.reshape(n, n)
    return solution, float(residual)


def generate(path, *, seed=20261130, grid=17, train=64, val=16, test=16):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if min(train, val, test) < 1 or grid < 5:
        raise ValueError("positive split sizes and grid >=5 required")
    rng = np.random.default_rng(seed)
    coefficients, solutions, residuals = [], [], []
    for _ in range(train + val + test):
        field = gaussian_filter(rng.normal(size=(grid, grid)), sigma=grid / 8)
        field = (field - field.mean()) / max(field.std(), 1e-8)
        a = np.where(field > 0, 12.0, 3.0)
        u, residual = solve_darcy(a)
        coefficients.append(a)
        solutions.append(u)
        residuals.append(residual)
    if max(residuals) > 1e-10:
        raise RuntimeError("PDE solver residual exceeds tolerance")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, coeff=np.asarray(coefficients, dtype=np.float32),
        sol=np.asarray(solutions, dtype=np.float32),
        train_idx=np.arange(train), val_idx=np.arange(train, train + val),
        test_idx=np.arange(train + val, train + val + test),
        seed=seed, residuals=residuals,
        provenance="locally generated binary-coefficient Darcy; NOT published benchmark",
    )
    return {"path": str(path), "sha256": sha256(path), "cases": len(coefficients),
            "grid": grid, "max_solver_residual": max(residuals)}


def read_mat(path):
    try:
        values = loadmat(path)
        return np.asarray(values["coeff"], dtype=np.float32), np.asarray(values["sol"], dtype=np.float32)
    except NotImplementedError:
        import h5py
        with h5py.File(path) as values:
            # MATLAB v7.3 stores reversed dimensions, unlike scipy.io.loadmat.
            return (np.asarray(values["coeff"], dtype=np.float32).transpose(2, 1, 0),
                    np.asarray(values["sol"], dtype=np.float32).transpose(2, 1, 0))


def read_neuraloperator(path):
    """Official Zenodo tensor archive: x=binary coefficient encoding, y=solution.

    For binary x, map 0/1 to 1/2 solely to satisfy the positive-input
    invariant. Train-only standardization removes this affine recoding; these
    numbers are not claimed to be the original physical permeability values.
    """
    values = torch.load(path, map_location="cpu", weights_only=True)
    arrays = []
    for key in ("x", "y"):
        tensor = values[key]
        if tensor.ndim == 4 and tensor.shape[1] == 1:
            tensor = tensor[:, 0]
        if tensor.ndim != 3:
            raise ValueError(f"{key} must have shape [cases, height, width] or [cases, 1, height, width]")
        binary = bool(torch.all((tensor == 0) | (tensor == 1))) if key == "x" else False
        tensor = tensor.to(torch.float32)
        if key == "x" and binary:
            tensor = tensor + 1
        arrays.append(tensor.numpy())
    return tuple(arrays)


def load_dataset(path, *, validation_cases=100, split_seed=42, stride=1, include_test=False,
                 train_cases=None, test_start=0, test_cases=200):
    """NPZ generated data, or directory with canonical FNO Darcy MAT files.

    Published test MAT file is not read unless include_test=True. NPZ arrays
    reside in one container, but test tensors are never selected during training.
    """
    path = Path(path)
    if stride < 1:
        raise ValueError("stride must be positive")
    if type(test_start) is not int or test_start < 0 or type(test_cases) is not int or test_cases < 1:
        raise ValueError("test_start must be nonnegative and test_cases positive")
    if path.suffix == ".pt":
        if "_train_" not in path.name:
            raise ValueError("Supply a darcy_train_<resolution>.pt training-pool file")
        a, u = read_neuraloperator(path)
        if len(a) < 1000 or not 0 < validation_cases < 1000:
            raise ValueError("public-data screen needs >=1000 training-pool cases")
        a, u = a[:1000], u[:1000]
        order = np.random.default_rng(split_seed).permutation(1000)
        val_idx, train_idx = order[:validation_cases], order[validation_cases:]
        test_idx = np.array([], dtype=int)
        provenance = ("NeuralOperator Team Darcy, Zenodo 12784353 v2; first 1000 training-pool cases; "
                      "binary coefficient recoded affinely before normalization; adapted split")
        hashes = {path.name: sha256(path)}
        if include_test:
            test_path = path.with_name(path.name.replace("_train_", "_test_"))
            test_a, test_u = read_neuraloperator(test_path)
            stop = test_start + test_cases
            if len(test_a) < stop:
                raise ValueError("Requested public held-out case window exceeds available cases")
            test_idx = np.arange(len(a), len(a) + test_cases)
            a, u = (np.concatenate([a, test_a[test_start:stop]]),
                    np.concatenate([u, test_u[test_start:stop]]))
            hashes[test_path.name] = sha256(test_path)
    elif path.is_dir():
        train_path = path / "piececonst_r421_N1024_smooth1.mat"
        a, u = read_mat(train_path)
        if len(a) < 1000 or not 0 < validation_cases < 1000:
            raise ValueError("benchmark needs >=1000 training-pool cases and valid validation size")
        a, u = a[:1000], u[:1000]
        order = np.random.default_rng(split_seed).permutation(1000)
        val_idx, train_idx = order[:validation_cases], order[validation_cases:]
        test_idx = np.array([], dtype=int)
        provenance = "published FNO Darcy, adapted split"
        hashes = {train_path.name: sha256(train_path)}
        if include_test:
            test_path = path / "piececonst_r421_N1024_smooth2.mat"
            test_a, test_u = read_mat(test_path)
            stop = test_start + test_cases
            if len(test_a) < stop:
                raise ValueError("Requested benchmark test case window exceeds available cases")
            test_idx = np.arange(len(a), len(a) + test_cases)
            a, u = (np.concatenate([a, test_a[test_start:stop]]),
                    np.concatenate([u, test_u[test_start:stop]]))
            hashes[test_path.name] = sha256(test_path)
    else:
        with np.load(path, allow_pickle=False) as values:
            a, u = values["coeff"], values["sol"]
            train_idx, val_idx, test_idx = [values[f"{s}_idx"] for s in ("train", "val", "test")]
            provenance = str(values["provenance"])
        hashes = {path.name: sha256(path)}
    if a.shape != u.shape or a.ndim != 3 or not np.isfinite(a).all() or not np.isfinite(u).all():
        raise ValueError("coeff/sol must be matching finite [cases, height, width] arrays")
    if (a <= 0).any():
        raise ValueError("Darcy coefficient must be positive")
    indices = [np.asarray(x) for x in (train_idx, val_idx, test_idx)]
    for idx in indices:
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or len(idx) == 0 and include_test:
            raise ValueError("split indices must be nonempty integer vectors")
        if (idx < 0).any() or (idx >= len(a)).any():
            raise ValueError("split index out of bounds")
    combined = np.concatenate(indices)
    if len(set(combined.tolist())) != len(combined):
        raise ValueError("split indices overlap or contain duplicates")
    if len(train_idx) < 2 or len(val_idx) < 1:
        raise ValueError("at least two training and one validation cases required")
    if train_cases is not None:
        if type(train_cases) is not int or not 2 <= train_cases <= len(train_idx):
            raise ValueError("train_cases must be between two and the available training cases")
        train_idx = train_idx[:train_cases]
        indices[0] = train_idx
    original_grid = a.shape[1:]
    a = torch.from_numpy(a[:, ::stride, ::stride].copy()).flatten(1).unsqueeze(-1)
    u = torch.from_numpy(u[:, ::stride, ::stride].copy()).flatten(1).unsqueeze(-1)
    # Use actual subsampled coordinates, including correct spacing if stride does not divide.
    yy, xx = torch.meshgrid(torch.linspace(0, 1, original_grid[0])[::stride],
                            torch.linspace(0, 1, original_grid[1])[::stride], indexing="ij")
    coords = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
    a_mean, a_std = a[train_idx].mean(0), a[train_idx].std(0).clamp_min(1e-6)
    u_mean, u_std = u[train_idx].mean(0), u[train_idx].std(0).clamp_min(1e-6)
    x = torch.cat([coords.expand(len(a), -1, -1), (a - a_mean) / a_std], dim=-1)
    result = {"train": (x[train_idx], u[train_idx]), "val": (x[val_idx], u[val_idx])}
    if include_test:
        result["test"] = (x[test_idx], u[test_idx])
    result["normalization"] = {"a_mean": a_mean, "a_std": a_std, "u_mean": u_mean, "u_std": u_std}
    result["manifest"] = {"provenance": provenance, "sha256": hashes, "stride": stride,
                          "points": x.shape[1], "splits": {name: idx.tolist() for name, idx in
                          zip(("train", "val", "test"), indices)}}
    if include_test and (path.suffix == ".pt" or path.is_dir()):
        result["manifest"]["test_source_indices"] = list(range(test_start, test_start + test_cases))
    return result
