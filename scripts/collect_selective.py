"""Validate selective-sharing jobs against the earlier untied fits and merge their errors.

Run from the repository root with the sharing environment. Training logs and compact
checkpoints stay in the input folders. No model or checkpoint is selected here.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver import direct_sharing as shared, selective
from scripts.merge_sharing import load, order_digest, read_errors, verify_files
from scripts.train_direct_sharing import dump, sha


CONFIG = ROOT / "configs/selective.json"
REFERENCE = ROOT / "output/test-time-looping/sharing/elasticity500"
CODE = ("scripts/train_direct_sharing.py", "scripts/train_selective.py",
        "looped_transolver/direct_sharing.py", "looped_transolver/selective.py")


def untied_records(reference, plan):
    """Verify the original merged reference without reusing its test errors."""
    expected = load(reference / "results_sha256.json")
    names = ["design.json"] + [f"k8_s{s}.json" for s in plan["seeds"]]
    digests = {name: sha(reference / name) for name in names}
    if any(expected.get(name) != digest for name, digest in digests.items()):
        raise ValueError("Untied reference checksum mismatch")
    original = load(reference / "design.json")
    if original["release"] != shared.RELEASE or original["upstream"] != shared.HASHES:
        raise ValueError("Untied reference uses another upstream release")
    previous = original["plan"]
    for field in ("dataset", "data", "model", "batch", "epochs", "lr", "val_iter", "seeds"):
        if previous[field] != plan[field]:
            raise ValueError(f"Untied training plan differs for {field}")
    for split in ("fit", "validation"):
        if previous["splits"][split] != plan["splits"][split]:
            raise ValueError(f"Untied split differs for {split}")
    records = {}
    for seed in plan["seeds"]:
        rec = load(reference / f"k8_s{seed}.json")
        if (rec["seed"] != seed or rec["blocks"] != 8 or rec["sequence"] != list(range(8))
                or rec["expanded"] != rec["unique"]):
            raise ValueError(f"Invalid untied reference for seed {seed}")
        if rec["permutation_sha256"] != order_digest(plan, seed):
            raise ValueError(f"CPU batch-order replay failed for seed {seed}")
        if not re.fullmatch("[0-9a-f]{64}", rec["final_rng_sha256"]):
            raise ValueError(f"Invalid reference RNG fingerprint for seed {seed}")
        records[seed] = rec
    return records, digests


def check_design(design, sources, plan, config):
    if design["plan"] != plan:
        raise ValueError("Unexpected selective training plan")
    if design["release"] != shared.RELEASE or design["upstream"] != shared.HASHES:
        raise ValueError("Unexpected upstream release")
    local = {name: sha(ROOT / name) for name in CODE}
    if design["implementation"] != {Path(p).name: h for p, h in local.items()}:
        raise ValueError("Training source differs from local implementation")
    local["configs/selective.json"] = sha(config)
    local.update({f"third_party/Transolver_plus/{p}": h for p, h in shared.HASHES.items()})
    for name, digest in local.items():
        if sources.get(name) != digest:
            raise ValueError(f"Packed source mismatch: {name}")
    n = len(range(*plan["splits"]["fit"]))
    if design["hparam_steps"] != (n // plan["batch"] + 1) * plan["epochs"]:
        raise ValueError("Incorrect OneCycle schedule")


def check_run(plan, seed, pattern, record, previous, checkpoint, digest):
    """Reconstruct CPU shapes and aliases. Initialization hashes are compared on the workers."""
    model = selective.build_model(pattern, seed, "cpu", **plan["model"])
    counts = selective.audit(model, pattern)
    sequence = [ord(c) - ord("A") for c in pattern]
    if counts["sequence"] != sequence:
        raise ValueError(f"Incorrect alias sequence for {pattern}")
    batch, n = plan["batch"], len(range(*plan["splits"]["fit"]))
    expected = dict(seed=seed, blocks=pattern, sequence=sequence, sha256=digest,
                    updates=((n + batch - 1) // batch) * plan["epochs"],
                    unique=counts["unique"], expanded=counts["expanded"],
                    condition_embedding=counts["condition_embedding"],
                    active_parameters=counts["unique"] - counts["condition_embedding"])
    for field, value in expected.items():
        if record[field] != value:
            raise ValueError(f"{checkpoint.name}: unexpected {field}")
    for field in ("updates", "expanded", "permutation_sha256", "final_rng_sha256"):
        if record[field] != previous[field]:
            raise ValueError(f"{checkpoint.name}: {field} differs from untied fit")
    if not re.fullmatch("[0-9a-f]{64}", record["init_sha256"]):
        raise ValueError(f"{checkpoint.name}: invalid initialization fingerprint")
    log = record["trainer_log"]
    hparams = dict(lr=plan["lr"], nb_epochs=plan["epochs"], batch_size=batch)
    if log["hparams"] != hparams or log["nb_parameters"] != counts["unique"]:
        raise ValueError(f"{checkpoint.name}: inconsistent trainer log")
    for value in (record["seconds"], log["time_elapsed"]):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{checkpoint.name}: invalid duration")
    for key in ("train_loss", "val_loss_mse", "val_loss_l2re"):
        if not np.isfinite(log[key]) or log[key] < 0:
            raise ValueError(f"{checkpoint.name}: invalid {key}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    if not isinstance(weights, dict) or weights.keys() != params.keys():
        raise ValueError(f"{checkpoint.name}: wrong compact parameter names")
    for key, p in params.items():
        w = weights[key]
        if (not torch.is_tensor(w) or w.shape != p.shape or w.dtype != p.dtype
                or not torch.isfinite(w).all()):
            raise ValueError(f"{checkpoint.name}: invalid tensor {key}")


def assemble(inputs, stage, config, reference):
    shared.verify_release()
    plan = load(config)
    seeds, patterns = plan["seeds"], plan["blocks"]
    if len(inputs) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one job per planned seed")
    baseline, reference_sha = untied_records(reference, plan)
    workers, errors, manifests = {}, {}, {}
    for folder in inputs:
        design = load(folder / "design.json")
        worker = {k: design.pop(k) for k in ("actual_worker_seed", "platform", "gpu")}
        seed = worker["actual_worker_seed"]
        if type(seed) is not int or seed not in seeds or seed in workers:
            raise ValueError(f"Duplicate or unexpected seed {seed}")
        names = {p: f"k{p}_s{seed}" for p in patterns}
        digests = verify_files(folder, names.values())
        manifests[seed] = load(folder / "source_manifest.json")
        sources = manifests[seed]["sha256"]
        check_design(design, sources, plan, config)
        if not workers:
            common, packed = design, sources
        elif design != common or sources != packed:
            raise ValueError("Workers differ in design or packed sources")
        workers[seed] = dict(**worker, results_sha256=digests)
        errors[seed] = read_errors(folder, plan, seed)
        # The first three patterns each start with the same three independent
        # parameter sets. Compare their worker digests within the same seed.
        init = {}
        for pattern, name in names.items():
            record = load(folder / f"{name}.json")
            checkpoint = f"final/{name}.pt"
            check_run(plan, seed, pattern, record, baseline[seed], folder / checkpoint,
                      digests[checkpoint])
            if init.setdefault(len(set(pattern)), record["init_sha256"]) != record["init_sha256"]:
                raise ValueError(f"{name}: unequal initialization at the same parameter count")
            dump(stage / f"{name}.json", record)
    analysis = {name: sha(ROOT / "scripts" / name)
                for name in ("collect_selective.py", "merge_sharing.py")}
    dump(stage / "design.json", dict(**common, workers=[workers[s] for s in seeds],
                                     reference_sha256=reference_sha, analysis=analysis))
    first = manifests[seeds[0]]
    dump(stage / "source_manifest.json",
         first if all(m == first for m in manifests.values()) else {"sha256": packed})
    tensor = np.concatenate([errors[s] for s in seeds], axis=1)
    np.savez_compressed(stage / "errors.npz", errors=tensor, blocks=patterns, seeds=seeds,
                        draws=plan["draws"], cases=np.arange(*plan["splits"]["test"]))
    dump(stage / "results_sha256.json", {p.name: sha(p) for p in sorted(stage.iterdir())})
    return tensor.shape


def collect(inputs, output, config=CONFIG, reference=REFERENCE):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, torch.random.fork_rng(devices=[]):
        stage = Path(temp) / "merged"
        stage.mkdir()
        shape = assemble(inputs, stage, config, reference)
        stage.rename(output)
    return shape


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("Verified selective errors", collect(args.inputs, args.output, args.config, args.reference))
