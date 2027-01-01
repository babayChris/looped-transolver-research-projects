"""Compare five training recipes on elasticity, pipe flow and the original Darcy split.

Each task uses LT1's trainer and validation criterion. Reuse the four existing
Darcy checkpoints, training only the missing fixed-eight control on that split.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import benchmarks, contrast, looping, lt1, model, recipe_data
from .data import sha256
from .lt0 import device_name
from scripts.trace_loop_scaling import trace, STEPS, N, BATCH

LEVELS = ("c4_g33", "c32_g33")
FIELDS = ["state_norm_before_step", "update_norm", "relative_update", "relative_error", "cosine"]


def recipe(path):
    settings = json.loads(path.read_text())
    cfg = json.loads((path.parent / settings["recipe"]).read_text())
    shared = ("width", "heads", "slices", "mlp_ratio", "reference_depth", "seeds",
              "epochs", "batch_size", "lr", "eval_every", "eval_batch", "eval_seeds")
    cfg["arms"]["LF8I"] = settings["LF8I"]
    return {**{k: cfg[k] for k in shared}, "test_counts": settings["test_counts"],
            "val_fraction": settings["val_fraction"], "datasets": settings["datasets"],
            "arms": {a: cfg["arms"][a] for a in settings["arms_to_use"]}}


def prep(name, cfg, root, cache):
    if name != "darcy8":
        meta = recipe_data.prepare(name, root / "transolver", cache, cfg["val_fraction"])
        cfg["input_channels"], cfg["output_channels"] = benchmarks.channels(cache, name)
        return meta
    expected = json.loads(Path("configs/conditioning.json").read_text())["expected_sha256"]
    fresh = json.loads(Path("fresh/manifest.json").read_text())
    checks = {root / "darcy-contrast-lt0" / p: expected[p] for p in ("train.npz", "val.npz")}
    checks.update({Path(f"fresh/test_{level}.npz"): fresh["levels"][level]["sha256"] for level in LEVELS})
    for path, digest in checks.items():
        if sha256(path) != digest:
            raise ValueError(f"Incorrect Darcy input {path}")
    return {"sha256": {p.name: s for p, s in checks.items()}, "fresh_seed": fresh["seed"]}


def inputs(name, root, cache):
    if name != "darcy8":
        data, sets = benchmarks.load(cache, name)
        return data, {name: sets["test"]}
    d = root / "darcy-contrast-lt0"
    stats = contrast.normalization(d / "train.npz")
    data = {"stats": stats, **{s: contrast.tensors(d / f"{s}.npz", stats) for s in ("train", "val")}}
    return data, {l: contrast.tensors(Path(f"fresh/test_{l}.npz"), stats) for l in LEVELS}


@torch.inference_mode()
def evaluate(net, x, y, stats, cfg, device):
    """Common depth prefixes for each of four draws, plus the original 32-case probes."""
    if len(x) < N or len(y) != len(x) or (y.norm(dim=(1, 2)) == 0).any():
        raise ValueError("Insufficient cases or zero test target")
    on = lt1.noise_on(model.set_slice_noise(net, True), x, y, stats, device, cfg["test_counts"], cfg)
    values = {"accuracy": np.stack([on[k] for k in cfg["test_counts"]], axis=-1)}
    scales = {k: torch.as_tensor(stats[k], device=device) for k in ("u_std", "u_mean")}
    for noisy, key in [(False, "traces"), (True, "traces_noise")]:
        model.set_slice_noise(net.eval(), noisy)
        if noisy:
            torch.manual_seed(cfg["eval_seeds"][0])
        batches = zip(x[:N].split(BATCH), y[:N].split(BATCH))
        values[key] = np.concatenate([trace(net, a.to(device), b.to(device), scales) for a, b in batches])
        if values[key].shape != (N, STEPS, len(FIELDS)):
            raise ValueError("Unexpected probe shape")
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite result")
    return values


def task(args):
    name, arm, seed, cfg, root, cache, out = args
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, sets = inputs(name, root, cache)
    stem = f"{arm}_seed{seed}"
    spec = cfg["arms"][arm]
    ckpt = out / "checkpoints" / f"{stem}.pt"
    saved_record = out / "records" / f"{stem}.json"
    if name == "darcy8" and arm != "LF8I":
        shutil.copyfile(Path("baseline") / ckpt.name, ckpt)
        shutil.copyfile(Path("baseline") / saved_record.name, saved_record)
    if saved_record.exists() and ckpt.exists():
        record = json.loads(saved_record.read_text())
        if (record["arm"], record["seed"], record["spec"]) != (arm, seed, spec):
            raise ValueError(f"Wrong checkpoint {stem}")
        net = looping.build(spec, seed, cfg)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.to(device)
    else:
        net, record = lt1.train(arm, spec, seed, data, cfg, device, out)
        lt1.write_atomic(saved_record, lambda p: p.write_text(json.dumps(record, indent=2)))
    arrays = {}
    for level, (x, y) in sets.items():
        for k, v in evaluate(net, x, y, data["stats"], cfg, device).items():
            arrays[f"{k}/{level}"] = v

    def save(path):
        with path.open("wb") as f:
            np.savez_compressed(f, **arrays)
    lt1.write_atomic(out / "evals" / f"{stem}.npz", save)
    print(f"finished {name} {stem} epoch={record['best_epoch']}", flush=True)


def run(name, cfg, root, cache, out, parallel):
    torch.set_num_threads(1)
    for sub in ["records", "checkpoints", "evals"]:
        (out / sub).mkdir(exist_ok=True, parents=True)
    cfg = cfg.copy()
    metadata = prep(name, cfg, root, cache)
    manifest = dict(dataset=name, data=metadata, config=cfg, torch=str(torch.__version__),
                    device=device_name(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
                    fields=FIELDS, trace_cases=N, batch=BATCH, steps=STEPS)
    if Path("source_manifest.json").exists():
        manifest["source"] = json.loads(Path("source_manifest.json").read_text())
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Refusing to mix different runs")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(name, metadata, manifest["device"], flush=True)
    tasks = [(name, a, s, cfg, root, cache, out) for a in cfg["arms"] for s in cfg["seeds"]
             if not (out / f"evals/{a}_seed{s}.npz").exists()]
    if parallel > 1:
        with ProcessPoolExecutor(parallel, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(task, tasks))
    else:
        for item in tasks:
            task(item)
    hashes = {str(p.relative_to(out)): sha256(p) for d in ("checkpoints", "records", "evals")
              for p in sorted((out / d).glob("*")) if p.is_file()}
    (out / "summary.json").write_text(json.dumps({"sha256": hashes}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["elasticity", "pipe33", "darcy8"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/recipe_scaling.json"))
    parser.add_argument("--parallel", type=int, default=5)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.dataset, recipe(args.config), args.root, Path(tmp), args.output, args.parallel)
