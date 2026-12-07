"""Audit the new splits and export compact data for the diversity atlas.

Per standard benchmark (with Plasticity in both its clean and legacy splits): a train-fitted 2-D PCA of
every case's input and target, the train spectrum, nearest-neighbour distances (test to train, train to
train), the audit metrics, and a gallery of six mutually distant cases picked by farthest-point sampling
on the target. For AirCraft: a per-case coefficient table, shape descriptors and planform point clouds,
and a shape-distance audit of every split in splits/aircraft.json.
Everything goes to OUTPUT_DIR/viz.npz and viz_report.json.
"""

import argparse
import gc
import json
import os
from pathlib import Path

import h5py
import numpy as np

from audit import audit_standard, flat, sqdist
from load import LOADERS, SPLITS, aircraft_split

GALLERY = 6


def pca(z_tr: np.ndarray, z_all: np.ndarray, k: int):
    mu, sd = z_tr.mean(0), z_tr.std(0)
    sd[sd == 0] = 1
    a, b = (z_tr - mu) / sd, (z_all - mu) / sd
    w, v = np.linalg.eigh(a @ a.T)
    w, v = w[::-1].clip(min=1e-12), v[:, ::-1]
    comps = (v[:, :k].T @ a) / np.sqrt(w[:k])[:, None]
    return (b @ comps.T).astype(np.float32), (w / w.sum()).astype(np.float32)


def farthest(points: np.ndarray, k: int) -> list[int]:
    c = points - points.mean(0)
    idx = [int(np.argmin((c ** 2).sum(1)))]  # start from the most typical case
    d = ((points - points[idx[0]]) ** 2).sum(1)
    while len(idx) < k:
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, ((points - points[idx[-1]]) ** 2).sum(1))
    return idx


def gallery_fields(name: str, d: dict, pool_x: np.ndarray, pool_y: np.ndarray, pick: list[int]) -> dict:
    """Input and target fields of the picked cases, in each benchmark's own layout."""
    x, y = pool_x[pick], pool_y[pick]
    if name == "elasticity":
        return {"pts": x, "val": y}
    if name.startswith("plasticity"):
        return {"die": x.reshape(len(pick), 101, 31)[:, :, 0], "out": y.reshape(len(pick), 101, 31, 4, 20)[..., -1]}
    if name == "airfoil":
        return {"mesh": x.reshape(len(pick), 221, 51, 2), "val": y.reshape(len(pick), 221, 51)}
    if name == "pipe":
        return {"mesh": x.reshape(len(pick), 129, 129, 2), "val": y.reshape(len(pick), 129, 129)}
    if name == "ns2d":
        return {"in0": x.reshape(len(pick), 64, 64, 10)[..., 0], "out9": y.reshape(len(pick), 64, 64, 10)[..., -1]}
    if name == "darcy":
        return {"coef": x.reshape(len(pick), 85, 85), "sol": y.reshape(len(pick), 85, 85)}
    raise KeyError(name)


def standard(name: str, d: dict, rng) -> tuple[dict, dict]:
    rec, _ = audit_standard(name, d, rng, {})
    ntr = len(d["train_x"])
    arrays = {}
    for side in ("x", "y"):
        tr, te = flat(d[f"train_{side}"]), flat(d[f"test_{side}"])
        z = np.concatenate([tr, te])
        p, spec = pca(tr, z, 10)
        arrays[f"{name}/{side}_pca"] = p
        arrays[f"{name}/{side}_spectrum"] = spec[:60]
        # nearest-neighbour distances, rms over standardised features (as in audit.py)
        mu, sd = tr.mean(0), tr.std(0)
        keep = sd > 1e-8 * max(sd.max(), 1e-30)
        a, b = (tr[:, keep] - mu[keep]) / sd[keep], (te[:, keep] - mu[keep]) / sd[keep]
        daa = sqdist(a, a)
        np.fill_diagonal(daa, np.inf)
        s = np.sqrt(keep.sum())
        arrays[f"{name}/{side}_loo"] = (np.sqrt(daa.min(1)) / s).astype(np.float32)
        arrays[f"{name}/{side}_tnn"] = (np.sqrt(sqdist(b, a).min(1)) / s).astype(np.float32)
        del z, tr, te, a, b, daa
        gc.collect()
    arrays[f"{name}/n_train"] = np.array(ntr)
    pool_x = np.concatenate([d["train_x"], d["test_x"]])
    pool_y = np.concatenate([d["train_y"], d["test_y"]])
    pick = farthest(arrays[f"{name}/y_pca"].astype(np.float64), GALLERY)
    arrays[f"{name}/gallery_idx"] = np.array(pick)
    for k, v in gallery_fields(name, d, pool_x, pool_y, pick).items():
        arrays[f"{name}/g_{k}"] = np.asarray(v, np.float32)
    return rec, arrays


def aircraft(root: Path) -> tuple[dict, dict]:
    spec = json.loads((SPLITS / "aircraft.json").read_text())
    geoms = spec["geometries"]
    files = sorted(p for p in root.glob("*.h5") if not p.name.endswith("_edge.h5"))
    table, cp = [], []
    for p in files:
        g, ma, al, be = p.stem.split("_")
        with h5py.File(p) as f:
            a = {k: float(v) for k, v in f.attrs.items()}
            v = f["values"][:, 0]
        table.append([int(g), float(ma), float(al), float(be), a.get("CN", np.nan), a.get("CA", np.nan),
                      a.get("CZ", np.nan), a.get("Cm", np.nan), a.get("Cn", np.nan), float(v.mean()), float(v.std()),
                      float(np.percentile(v, 1)), float(np.percentile(v, 99))])
    table = np.array(table)

    desc, plan, bbox = [], [], []
    rng = np.random.default_rng(0)
    for g in geoms:
        p = next(f for f in files if f.stem.startswith(f"{g}_"))
        with h5py.File(p) as f:
            pos = f["pos"][:]
        lo, hi = pos.min(0), pos.max(0)
        bbox.append(hi - lo)
        h, _ = np.histogramdd((pos - lo) / 5000.0, bins=(16, 16, 16), range=[[0, 1]] * 3)
        desc.append(h.ravel() / len(pos))
        plan.append(((pos - lo) / 5000.0)[rng.choice(len(pos), min(4000, len(pos)), replace=False)])
    desc = np.asarray(desc, np.float32)
    dg = np.sqrt(sqdist(desc, desc))
    np.fill_diagonal(dg, 0)

    # 2-D embedding of the shape distances (classical MDS)
    n = len(geoms)
    j = np.eye(n) - 1.0 / n
    b = -0.5 * j @ (dg ** 2) @ j
    w, v = np.linalg.eigh(b)
    mds = v[:, ::-1][:, :2] * np.sqrt(np.clip(w[::-1][:2], 0, None))

    gi = {g: i for i, g in enumerate(geoms)}
    split_rec = {}
    for name in spec["splits"]:
        tr, te = aircraft_split(root, name)
        trg = sorted({int(p.stem.split("_")[0]) for p in tr})
        teg = sorted({int(p.stem.split("_")[0]) for p in te})
        rec = {"n_train": len(tr), "n_test": len(te), "test_geometries": teg,
               "test_geometries_seen_in_train": sorted(set(teg) & set(trg))}
        unseen = [g for g in teg if g not in trg]
        if unseen:
            sub = dg[np.ix_([gi[g] for g in trg], [gi[g] for g in trg])] + np.diag(np.full(len(trg), np.inf))
            loo = sub.min(1)
            tnn = dg[np.ix_([gi[g] for g in unseen], [gi[g] for g in trg])].min(1)
            rec.update(shape_nn_test_median=float(np.median(tnn)), shape_nn_train_median=float(np.median(loo)),
                       shape_nn_ratio=float(np.median(tnn) / np.median(loo)),
                       test_shapes_beyond_train_p95=int(np.sum(tnn > np.percentile(loo, 95))))
        # are test coefficients inside the train range for the same condition?
        cond = lambda p: tuple(float(x) for x in p.stem.split("_")[1:])
        tr_rows = {cond(p): [] for p in tr}
        for p in tr:
            tr_rows[cond(p)].append(table[files.index(p), 4])
        inside = []
        for p in te:
            c = cond(p)
            if c in tr_rows:
                lo_, hi_ = min(tr_rows[c]), max(tr_rows[c])
                inside.append(lo_ <= table[files.index(p), 4] <= hi_)
        rec["test_CN_inside_train_range_same_condition"] = (float(np.mean(inside)) if inside else None)
        split_rec[name] = rec
        print("aircraft", name, json.dumps(rec), flush=True)

    arrays = {"aircraft/table": table, "aircraft/geoms": np.array(geoms), "aircraft/shape_dist": dg.astype(np.float32),
              "aircraft/mds": mds.astype(np.float32), "aircraft/bbox": np.array(bbox, np.float32),
              "aircraft/planform": np.array(plan, np.float16)}
    return split_rec, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--aircraft", required=True, type=Path)
    args = parser.parse_args()
    out = Path(os.environ.get("OUTPUT_DIR", "."))
    rng = np.random.default_rng(0)
    report, arrays = {}, {}
    for name, fn in LOADERS.items():
        d = fn(args.root)
        report[name], a = standard(name, d, rng)
        arrays.update(a)
        del d
        gc.collect()
    report["aircraft_splits"], a = aircraft(args.aircraft)
    arrays.update(a)
    np.savez_compressed(out / "viz.npz", **arrays)
    (out / "viz_report.json").write_text(json.dumps(report, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
