"""Verify the 45 fitted models, then save compact analysis inputs from each download."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "runs/recipe-scaling"
OUT = ROOT / "output/test-time-looping/recipe-scaling"
LEVELS = {"elasticity": ["elasticity"], "pipe33": ["pipe33"], "darcy8": ["c4_g33", "c32_g33"]}


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum failed for {path}")


def collect(name):
    src, dest = RAW / name, OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    manifest, digests = load(src / "manifest.json"), load(src / "summary.json")["sha256"]
    if manifest["dataset"] != name or manifest["source"] != load(RAW / f"bundle-{name}/source_manifest.json"):
        raise ValueError("Unexpected source or dataset")
    for file, digest in manifest["source"]["sha256"].items():
        verify(RAW / f"bundle-{name}" / file, digest)
    cfg = manifest["config"]
    counts, seeds = cfg["test_counts"], cfg["seeds"]
    records = {}
    values = {"traces": {}, "traces_noise": {}, "accuracy": {}}
    for arm, spec in cfg["arms"].items():
        for s in seeds:
            stem = f"{arm}_seed{s}"
            for folder, ext in [("checkpoints", "pt"), ("evals", "npz"), ("records", "json")]:
                rel = f"{folder}/{stem}.{ext}"
                verify(src / rel, digests[rel])
            rec = load(src / f"records/{stem}.json")
            assert (rec["arm"], rec["seed"], rec["spec"]) == (arm, s, spec)
            assert len(rec["history"]) == cfg["epochs"]
            assert rec["select_loops"] == (spec["loops"] if spec["sampling"] == "fixed" else max(spec["loops"]))
            losses = [(v["val_relative_l2"], v["epoch"]) for v in rec["history"] if "val_relative_l2" in v]
            assert min(losses) == (rec["best_val_relative_l2"], rec["best_epoch"])
            records[stem] = {k: v for k, v in rec.items() if k != "history"}
            records[stem]["reused"] = name == "darcy8" and arm != "LF8I"
            with np.load(src / f"evals/{stem}.npz", allow_pickle=False) as f:
                for key, entries in values.items():
                    for level in LEVELS[name]:
                        v = f[f"{key}/{level}"]
                        shape = (200, len(counts)) if key == "accuracy" else (32, 256, 5)
                        assert v.shape == shape and np.isfinite(v).all()
                        if key == "accuracy":
                            assert (v > 0).all()
                        else:
                            np.testing.assert_allclose(v[..., 1] / v[..., 0], v[..., 2], rtol=2e-6)
                        entries.setdefault(f"{arm}/{level}", []).append(v)
    for key, entries in values.items():
        np.savez_compressed(dest / f"{key}.npz", **{k: np.stack(v) for k, v in entries.items()})
        if key != "accuracy":
            save(dest / f"{key}.json", dict(seeds=seeds, cases=list(range(manifest["trace_cases"])),
                 batch_size=manifest["batch"], steps=manifest["steps"], fields=manifest["fields"],
                 dimensions=["seed", "case", "step", "field"], noise=key=="traces_noise",
                 draw=cfg["eval_seeds"][0] if key=="traces_noise" else None, device=manifest["device"]))
    job = (RAW / f"{name}-submit.txt").read_text().split()[0]
    save(dest / "manifest.json", dict(**manifest, job=job, records=records, sha256=digests))
    print(name, job, len(records), 'verified trials')


def compare_darcy():
    """Compare deterministic dynamics on MPS and CUDA. Stochastic RNG streams differ."""
    prior = [OUT / "darcy", OUT.parent / "scaling"]
    base = OUT / "darcy8"
    manifest = load(base / "manifest.json")
    checks = {}
    with np.load(base / "traces.npz") as gpu:
        for folder in prior:
            meta = load(folder / "traces.json")
            for name, digest in manifest["data"]["sha256"].items():
                if name != "val.npz":
                    assert meta["sha256"][name] == digest
            with np.load(folder / "traces.npz") as mps:
                for key in set(gpu.files) & set(mps.files):
                    arm = key.split("/")[0]
                    for s in meta["seeds"]:
                        file = f"{arm}_seed{s}.pt"
                        assert meta["sha256"][file] == manifest["sha256"][f"checkpoints/{file}"]
                    maximum = np.abs(gpu[key] - mps[key]).max(axis=(0, 1, 2))
                    checks[key] = dict(zip(manifest["fields"], maximum.tolist()))
    assert len(checks) == 8
    save(OUT / "darcy-device-check.json", {"max_absolute_difference": checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    for name in parser.parse_args().names or LEVELS:
        collect(name)
        if name == "darcy8":
            compare_darcy()
