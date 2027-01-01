"""Verify the single-seed sharing jobs, merge in plan order, and run paired analysis.

Use the sharing environment. Inputs retain the logs and weights. The output is
published only after all inputs, summaries, and plots have passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver import direct_sharing as shared
from scripts.analyze_direct_sharing import analyze
from scripts.train_direct_sharing import DEFAULT, audit, dump, sha


def load(path):
    return json.loads(path.read_text())


def verify_files(folder, names):
    digests = load(folder / "results_sha256.json")
    required = {"design.json", "source_manifest.json", "errors.npz"}
    for name in names:
        required.update((name + ".json", name + ".log", f"final/{name}.pt"))
    if not required.issubset(digests):
        raise ValueError(f"Missing checksums in {folder}: {required.difference(digests)}")
    for filename, digest in digests.items():
        path = (folder / filename).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Result checksum failed: {filename}")
    return digests


def check_design(design, sources, plan, config):
    if design["plan"] != plan:
        raise ValueError("Job plan differs from the local configuration")
    if design["release"] != shared.RELEASE or design["upstream"] != shared.HASHES:
        raise ValueError("Unexpected upstream release")
    local = [Path(__file__).with_name("train_direct_sharing.py"), Path(shared.__file__)]
    if design["implementation"] != {p.name: sha(p) for p in local}:
        raise ValueError("Unexpected training implementation")
    expected = {str(p.relative_to(ROOT)): sha(p) for p in local}
    expected.update({f"third_party/Transolver_plus/{k}": v for k, v in shared.HASHES.items()})
    expected["configs/direct_sharing.json"] = sha(config)
    for path, digest in expected.items():
        if sources.get(path) != digest:
            raise ValueError(f"Packed source mismatch: {path}")
    n = len(range(*plan["splits"]["fit"]))
    if design["hparam_steps"] != (n // plan["batch"] + 1) * plan["epochs"]:
        raise ValueError("OneCycle schedule differs from the public trainer")


def order_digest(plan, seed):
    """The mesh sampler uses an independent CPU generator on every platform."""
    rng = torch.Generator().manual_seed(seed)
    digest = hashlib.sha256()
    n = len(range(*plan["splits"]["fit"]))
    for _ in range(plan["epochs"]):
        digest.update(torch.randperm(n, generator=rng).numpy().tobytes())
    return digest.hexdigest()


def check_run(plan, seed, k, record, checkpoint, digest, permutation):
    model = shared.build_model(k, seed, "cpu", **plan["model"])
    expected = audit(model, k)
    n, batch = len(range(*plan["splits"]["fit"])), plan["batch"]
    expected.update(seed=seed, blocks=k, permutation_sha256=permutation, sha256=digest,
                    active_parameters=expected["unique"] - expected["condition_embedding"],
                    updates=((n + batch - 1) // batch) * plan["epochs"])
    for field, value in expected.items():
        if record[field] != value:
            raise ValueError(f"{checkpoint.name}: unexpected {field}")
    for key in ("init_sha256", "final_rng_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", record[key]):
            raise ValueError(f"{checkpoint.name}: invalid {key}")
    log = record["trainer_log"]
    hparams = dict(lr=plan["lr"], nb_epochs=plan["epochs"], batch_size=batch)
    if log["hparams"] != hparams or log["nb_parameters"] != expected["unique"]:
        raise ValueError(f"{checkpoint.name}: inconsistent trainer log")
    for value in (record["seconds"], log["time_elapsed"]):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{checkpoint.name}: invalid duration")
    for key in ("train_loss", "val_loss_mse", "val_loss_l2re"):
        if not np.isfinite(log[key]) or log[key] < 0:
            raise ValueError(f"{checkpoint.name}: invalid {key}")

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    if weights.keys() != params.keys():
        raise ValueError(f"{checkpoint.name}: wrong parameter names")
    for name, p in params.items():
        w = weights[name]
        if w.shape != p.shape or w.dtype != p.dtype or not torch.isfinite(w).all():
            raise ValueError(f"{checkpoint.name}: invalid weights for {name}")


def read_errors(folder, plan, seed):
    labels = dict(blocks=plan["blocks"], seeds=[seed], draws=plan["draws"],
                  cases=np.arange(*plan["splits"]["test"]))
    with np.load(folder / "errors.npz", allow_pickle=False) as data:
        for name, row in labels.items():
            if not np.array_equal(data[name], row):
                raise ValueError(f"{folder}: wrong {name} order")
        errors = data["errors"]
    if errors.shape != tuple(map(len, labels.values())) or errors.dtype.kind != "f":
        raise ValueError(f"{folder}: unexpected error tensor")
    if not np.isfinite(errors).all() or np.any(errors <= 0):
        raise ValueError(f"{folder}: invalid relative errors")
    return errors


def collect(inputs, dest, config):
    shared.verify_release()
    plan = load(config)
    seeds = plan["seeds"]
    arrays, workers, manifests = {}, {}, {}
    if len(inputs) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one job per planned seed")
    for folder in inputs:
        design = load(folder / "design.json")
        worker = {key: design.pop(key) for key in ("actual_worker_seed", "platform", "gpu")}
        seed = worker["actual_worker_seed"]
        if type(seed) is not int or seed not in seeds or seed in workers:
            raise ValueError(f"Duplicate or unexpected seed: {seed}")
        names = {k: f"k{k}_s{seed}" for k in plan["blocks"]}
        digests = verify_files(folder, names.values())
        manifests[seed] = load(folder / "source_manifest.json")
        sources = manifests[seed]["sha256"]
        check_design(design, sources, plan, config)
        if not workers:
            common, packed = design, sources
        elif design != common or sources != packed:
            raise ValueError("Workers differ in design or packed source files")
        workers[seed] = dict(**worker, results_sha256=digests)
        arrays[seed] = read_errors(folder, plan, seed)
        permutation = order_digest(plan, seed)
        for k, name in names.items():
            record = load(folder / f"{name}.json")
            checkpoint = f"final/{name}.pt"
            check_run(plan, seed, k, record, folder / checkpoint, digests[checkpoint], permutation)
            dump(dest / f"{name}.json", record)
    analysis = {p.name: sha(p) for p in (Path(__file__), ROOT / "scripts/analyze_direct_sharing.py")}
    dump(dest / "design.json", dict(**common, workers=[workers[s] for s in seeds], analysis=analysis))
    first = manifests[seeds[0]]
    dump(dest / "source_manifest.json",
         first if all(m == first for m in manifests.values()) else {"sha256": packed})
    np.savez_compressed(dest / "errors.npz", errors=np.concatenate([arrays[s] for s in seeds], 1),
                        blocks=plan["blocks"], seeds=seeds, draws=plan["draws"],
                        cases=np.arange(*plan["splits"]["test"]))
    # The paired analysis also checks matching RNG states across the arms of each seed.
    summary = analyze(dest)
    dump(dest / "results_sha256.json", {p.name: sha(p) for p in sorted(dest.iterdir())})
    return summary


def merge(inputs, output, config=DEFAULT):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, torch.random.fork_rng(devices=[]):
        stage = Path(temp) / "merged"
        stage.mkdir()
        summary = collect(inputs, stage, config)
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for row in merge(args.inputs, args.output, args.config)["rows"]:
        print(row["pattern"], row["unique"], row["error"], row["relative_change"], row["outcome"])


if __name__ == "__main__":
    main()
