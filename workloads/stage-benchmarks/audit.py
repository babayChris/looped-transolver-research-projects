"""Audit how diverse the train and test sets of each Transolver++ benchmark are, and how they relate.

For the six standard benchmarks the split is the one the Transolver scripts use (load.py). Inputs and
outputs are audited separately, each case flattened to one vector and standardised with train
statistics. Every metric is also computed for random splits of the same sizes drawn from the same
pool, so a number can be read against what an i.i.d. split would give.

Metrics, per benchmark and per side (x = input, y = target):
  nn_loo_median   median distance from a train case to its nearest other train case (train spread)
  nn_test_median  median distance from a test case to its nearest train case
  nn_ratio        nn_test_median / nn_loo_median; about 1 for i.i.d., above 1 when test lies off train
  frac_test_out   share of test cases farther from train than the 95th percentile of nn_loo
  self_nn_test    share of test cases whose nearest pooled neighbour is another test case
                  (two-sample 1-NN test; i.i.d. gives about (n_test - 1) / (n - 1))
  pca_k95         train principal components needed for 95% of train variance
  test_var_in_k95 share of test variance (about the train mean) inside those components
  dup_*           near-duplicates (distance under 1e-3 of the median spread): within train,
                  within test, and test cases with a near-copy in train
  eff_rank        participation ratio of the train spectrum, a size-free diversity measure
Distances are root-mean-square over standardised features, so they are comparable across sizes.

AirCraft (no published split) is audited by geometry and flight condition, including how often a
random 140/10 case split puts a test geometry's sibling conditions in train. DrivAerNet++ is audited
from its official split lists (design-family mix per split); only 8 cases are staged, so no field
statistics are computed for it.
"""

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np

from load import LOADERS

MAX_DIM = 60_000  # columns kept per side; wider vectors are subsampled evenly
RANDOM_SPLITS = 5


def flat(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1)
    if a.shape[1] > MAX_DIM:
        a = a[:, np.linspace(0, a.shape[1] - 1, MAX_DIM).astype(int)]
    return np.ascontiguousarray(a, dtype=np.float32)


def sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def split_metrics(z: np.ndarray, tr: np.ndarray, te: np.ndarray) -> dict:
    """z: all cases (already flattened). tr, te: index arrays."""
    a, b = z[tr], z[te]
    mu, sd = a.mean(0), a.std(0)
    sd[sd < 1e-8 * max(sd.max(), 1e-30)] = np.inf  # constant columns carry no information
    a, b = (a - mu) / sd, (b - mu) / sd
    dim = np.isfinite(sd).sum()
    scale = np.sqrt(max(dim, 1))

    daa = sqdist(a, a)
    np.fill_diagonal(daa, np.inf)
    dba = sqdist(b, a)
    dbb = sqdist(b, b)
    np.fill_diagonal(dbb, np.inf)
    loo = np.sqrt(daa.min(1)) / scale
    tnn = np.sqrt(dba.min(1)) / scale
    p95 = np.percentile(loo, 95)
    med = float(np.median(loo))
    eps = 1e-3 * med if med > 0 else 1e-9
    # two-sample 1-NN: is a test case's nearest pooled neighbour another test case?
    self_nn = float(np.mean(dbb.min(1) < dba.min(1)))

    # PCA of train through its Gram matrix (n << dim)
    g = a @ a.T
    w, v = np.linalg.eigh(g)
    w, v = w[::-1].clip(min=0), v[:, ::-1]
    frac = np.cumsum(w) / w.sum()
    k = int(np.searchsorted(frac, 0.95) + 1)
    comps = (v[:, :k].T @ a) / np.sqrt(w[:k])[:, None]  # k x dim, orthonormal rows
    proj = b @ comps.T
    test_in = float((proj ** 2).sum() / (b ** 2).sum())
    eff_rank = float(w.sum() ** 2 / (w ** 2).sum())
    return {
        "nn_loo_median": med,
        "nn_test_median": float(np.median(tnn)),
        "nn_ratio": float(np.median(tnn) / med) if med > 0 else None,
        "frac_test_out": float(np.mean(tnn > p95)),
        "self_nn_test": self_nn,
        "self_nn_expected": (len(te) - 1) / (len(tr) + len(te) - 1),
        "pca_k95": k,
        "test_var_in_k95": test_in,
        "eff_rank": eff_rank,
        "dup_train": int(np.sum(np.sqrt(daa.min(1)) / scale < eps)),
        "dup_test": int(np.sum(np.sqrt(dbb.min(1)) / scale < eps)),
        "dup_test_in_train": int(np.sum(tnn < eps)),
        "test_nn_index_hist": np.bincount(dba.argmin(1) * 10 // len(tr), minlength=10).tolist(),
    }, tnn, loo


def per_case_summary(y: np.ndarray) -> np.ndarray:
    y = y.reshape(len(y), -1)
    return np.stack([y.mean(1), y.std(1), np.abs(y).max(1)], 1)


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic."""
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def occupancy(pts: np.ndarray, bins: int = 24) -> np.ndarray:
    """Order-invariant 2-D descriptor of a point cloud (for Elasticity, whose points are unordered)."""
    out = np.empty((len(pts), bins * bins), np.float32)
    for i, p in enumerate(pts):
        h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=bins, range=[[0, 1], [0, 1]])
        out[i] = h.ravel() / len(p)
    return out


def audit_standard(name: str, d: dict, rng: np.random.Generator, extra: dict) -> tuple[dict, dict]:
    ntr, nte = len(d["train_x"]), len(d["test_x"])
    sides = {"x": (d["train_x"], d["test_x"]), "y": (d["train_y"], d["test_y"])}
    if name == "elasticity":
        sides["x_occupancy"] = (occupancy(d["train_x"]), occupancy(d["test_x"]))
    if name == "ns2d":  # the first frame alone is the initial condition
        sides["x_frame0"] = (d["train_x"][..., 0], d["test_x"][..., 0])
    rec, arrays = {"n_train": ntr, "n_test": nte}, {}
    for side, (p, q) in sides.items():
        z = np.concatenate([flat(p), flat(q)])
        tr, te = np.arange(ntr), np.arange(ntr, ntr + nte)
        actual, tnn, loo = split_metrics(z, tr, te)
        rand = []
        for _ in range(RANDOM_SPLITS):
            perm = rng.permutation(len(z))
            rand.append(split_metrics(z, perm[:ntr], perm[ntr:])[0])
        keys = [k for k, v in actual.items() if isinstance(v, (int, float)) and v is not None]
        actual["random_split_mean"] = {k: float(np.mean([r[k] for r in rand if r[k] is not None])) for k in keys}
        actual["random_split_std"] = {k: float(np.std([r[k] for r in rand if r[k] is not None])) for k in keys}
        rec[side] = actual
        arrays[f"{name}_{side}_test_nn"] = tnn
        arrays[f"{name}_{side}_train_loo"] = loo
        # 2-D PCA picture of the pool, train-fitted
        zs = (z - z[tr].mean(0)) / np.where(z[tr].std(0) > 0, z[tr].std(0), 1)
        u, s, vt = np.linalg.svd(zs[tr] @ zs[tr].T)
        comps = (u[:, :2].T @ zs[tr]) / np.sqrt(s[:2])[:, None]
        arrays[f"{name}_{side}_pca2"] = (zs @ comps.T).astype(np.float32)
        print(name, side, json.dumps({k: actual[k] for k in ("nn_ratio", "frac_test_out", "self_nn_test", "test_var_in_k95", "dup_test_in_train")}), flush=True)
        del z, zs
        gc.collect()
    # per-case target summaries: is test's spread of field levels like train's?
    st, se = per_case_summary(d["train_y"]), per_case_summary(d["test_y"])
    rec["target_case_summary_ks"] = {k: ks(st[:, i], se[:, i]) for i, k in enumerate(("mean", "std", "absmax"))}
    rec["target_case_summary"] = {
        split: {k: [float(np.percentile(s[:, i], q)) for q in (5, 50, 95)] for i, k in enumerate(("mean", "std", "absmax"))}
        for split, s in (("train", st), ("test", se))}
    rec.update(extra)
    return rec, arrays


def audit_aircraft(root: Path, rng: np.random.Generator) -> tuple[dict, dict]:
    files = sorted(p for p in root.glob("*.h5") if not p.name.endswith("_edge.h5"))
    cases = []
    for p in files:
        m = re.match(r"(\d+)_([\d.]+)_([\d.]+)_([\d.]+)$", p.stem)
        with h5py.File(p) as f:
            a = {k: float(v) for k, v in f.attrs.items()}
            vals = f["values"][:]
        cases.append({"file": p.name, "geom": int(m.group(1)), "cond": "/".join(m.groups()[1:]), **a,
                      "cp_mean": float(vals[:, 0].mean()), "cp_std": float(vals[:, 0].std())})
    geoms = sorted({c["geom"] for c in cases})
    conds = sorted({c["cond"] for c in cases})

    desc, bbox = [], {}
    for g in geoms:
        p = next(f for f in files if f.stem.startswith(f"{g}_"))
        with h5py.File(p) as f:
            pos = f["pos"][:]
        lo, hi = pos.min(0), pos.max(0)
        bbox[g] = (hi - lo).tolist()
        q = (pos - lo) / 5000.0  # every body is 5000 long; keep absolute scale for the others
        h, _ = np.histogramdd(q, bins=(16, 16, 16), range=[[0, 1]] * 3)
        desc.append(h.ravel() / len(pos))
    desc = np.asarray(desc, np.float32)
    dg = np.sqrt(sqdist(desc, desc))
    np.fill_diagonal(dg, np.inf)
    geom_nn = dg.min(1)

    # random 140/10 case splits, the size the paper used
    n, nte = len(cases), 10
    gid = np.array([c["geom"] for c in cases])
    leak, held = [], []
    for _ in range(10_000):
        te = rng.choice(n, nte, replace=False)
        tr_g = set(gid[np.setdiff1d(np.arange(n), te)])
        leak.append(np.mean([g in tr_g for g in gid[te]]))
        held.append(len(set(gid[te]) - tr_g))
    rec = {
        "n_cases": n, "n_geometries": len(geoms), "conditions": conds,
        "cases_per_geometry": dict(Counter(int(g) for g in gid).most_common()),
        "random_140_10_split": {
            "mean_share_of_test_cases_whose_geometry_is_in_train": float(np.mean(leak)),
            "share_of_splits_with_any_geometry_fully_held_out": float(np.mean(np.array(held) > 0))},
        "geometry_bbox": {str(g): bbox[g] for g in geoms},
        "geometry_nn_distance": {str(g): float(x) for g, x in zip(geoms, geom_nn)},
        "geometry_nn_distance_median": float(np.median(geom_nn)),
        "geometry_pairwise_distance_median": float(np.median(dg[np.isfinite(dg)])),
        "coeff_by_condition": {c: {k: [float(min(x[k] for x in cases if x["cond"] == c)),
                                       float(max(x[k] for x in cases if x["cond"] == c))]
                                   for k in ("Cl", "CN", "CA", "cp_mean", "cp_std") if k in cases[0]}
                               for c in conds},
    }
    arrays = {"aircraft_geom_ids": np.array(geoms), "aircraft_geom_dist": np.where(np.isfinite(dg), dg, 0),
              "aircraft_case_table": np.array([[c["geom"], c.get("Cl", np.nan), c.get("CN", np.nan),
                                                c["cp_mean"], c["cp_std"]] for c in cases], np.float64)}
    return rec, arrays


def audit_drivaer(root: Path) -> dict:
    out = {}
    for p in sorted((root / "collated/splits").glob("*")):
        text = p.read_text()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = [s for s in text.split() if s]
        lists = obj if isinstance(obj, dict) else {p.stem: obj}
        for split, ids in lists.items():
            if not isinstance(ids, list):
                continue
            fam = Counter(re.sub(r"_\d+$", "", str(i)) for i in ids)
            out[f"{p.name}:{split}"] = {"n": len(ids), "families": dict(fam.most_common())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--aircraft", required=True, type=Path)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    out_dir = Path(os.environ.get("OUTPUT_DIR", "."))
    rng = np.random.default_rng(0)

    report, arrays = {}, {}
    for name, fn in LOADERS.items():
        if args.only and name not in args.only:
            continue
        d = fn(args.root)
        extra = {}
        if name == "darcy":
            # the train and test files are separate draws: check they are not the same file
            extra["test_equals_train_prefix"] = bool(np.array_equal(d["train_x"][:200], d["test_x"]))
        report[name], a = audit_standard(name, d, rng, extra)
        arrays.update(a)
        del d
        gc.collect()

    if not args.only or "aircraft" in args.only:
        report["aircraft"], a = audit_aircraft(args.aircraft, rng)
        arrays.update(a)
        print("aircraft", json.dumps(report["aircraft"]["random_140_10_split"]), flush=True)
    if not args.only or "drivaernetpp" in args.only:
        report["drivaernetpp_splits"] = audit_drivaer(args.root / "drivaernetpp_sample")
        print("drivaernetpp", json.dumps({k: v["n"] for k, v in report["drivaernetpp_splits"].items()}), flush=True)

    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out_dir / "audit_arrays.npz", **arrays)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
