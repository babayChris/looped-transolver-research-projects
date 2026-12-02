"""Audit a completed local suite and record a post-hoc mean-predictor diagnostic."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from looped_transolver.data import load_dataset, sha256
from looped_transolver.experiment import write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(run):
    run = Path(run)
    results = json.loads((run / "results.json").read_text())
    config = json.loads((run / "config.json").read_text())
    expected = {(arm, seed) for arm in config["arms"] for seed in config["seeds"]}
    require(len(results) == len(expected), "Missing or duplicate trials")
    require({(r["arm"], r["seed"]) for r in results} == expected, "Unexpected trial identities")
    manifest = json.loads((run / "data-manifest.json").read_text())
    updates = config["epochs"] * (
        (len(manifest["splits"]["train"]) + config["batch_size"] - 1) // config["batch_size"]
    )
    for row in results:
        directory = run / f"{row['arm']}-seed{row['seed']}"
        history = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
        require(len(history) == config["epochs"], f"Incomplete history: {directory}")
        require(row["optimizer_updates"] == updates, f"Update mismatch: {directory}")
        trial_manifest = json.loads((directory / "manifest.json").read_text())
        require(trial_manifest["data"] == manifest, f"Data manifest mismatch: {directory}")
        weights = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        require(all(torch.isfinite(v).all() for v in weights.values()), f"Nonfinite weights: {directory}")
        # Files are locally generated trusted training states, containing version metadata.
        state = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        require(state["epoch"] == config["epochs"], f"Incomplete checkpoint: {directory}")
        require(state["scheduler"]["last_epoch"] == updates, f"Scheduler mismatch: {directory}")
        require(all(int(v["step"]) == updates for v in state["optimizer"]["state"].values()),
                f"Optimizer step mismatch: {directory}")
        validation = json.loads((directory / "validation.json").read_text())
        require(len(validation["per_draw_per_case"]) == len(config["eval_seeds"]),
                f"Evaluation draw mismatch: {directory}")
    identity = json.loads((run / "code-identity.json").read_text())
    for file, digest in identity["source_sha256"].items():
        require(sha256(run / "source" / file) == digest, f"Source snapshot hash mismatch: {file}")
    data = load_dataset(ROOT / config["data"], validation_cases=config["validation_cases"],
                        split_seed=config["split_seed"], stride=config["stride"],
                        train_cases=config.get("train_cases"))
    require(data["manifest"] == manifest, "Current data differs from training data")
    y = data["val"][1]
    errors = (data["normalization"]["u_mean"] - y).flatten(1).norm(dim=1)
    errors /= y.flatten(1).norm(dim=1).clamp_min(1e-12)
    diagnostic = {
        "status": "post hoc diagnostic; not used for checkpoint selection",
        "training_mean_validation_relative_l2": errors.mean().item(),
        "per_case": errors.tolist(), "infrastructure_exclusions": 0,
        "completed_trials": len(results), "optimizer_updates_per_trial": updates,
        "all_arms_improved_on_initial_validation": all(
            r["validation_relative_l2"] < r["initial_validation_relative_l2"] for r in results
        ),
        "total_training_seconds": sum(r["training_seconds"] for r in results),
        "total_timed_trial_wall_seconds": sum(r["wall_seconds"] for r in results),
        "protocol_sha256": sha256(run / "protocol.md") if (run / "protocol.md").exists()
                           else sha256(ROOT / "docs/local-pilot-protocol.md"),
        "config_sha256": sha256(run / "config.json"),
    }
    write_json(run / "diagnostics.json", diagnostic)
    print(json.dumps(diagnostic, indent=2))
    print(f"Evidence audit passed: {len(results)} trials, {updates * len(results)} updates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    audit(parser.parse_args().run)
