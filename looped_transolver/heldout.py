"""Evaluate every prespecified arm on public held-out cases after a suite completes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import load_dataset, sha256
from .experiment import ROOT, choose_device, paired_bootstrap, write_json
from .model import ModelConfig, Transolver


def require_complete(run, config):
    results = json.loads((run / "results.json").read_text())
    expected = {(a, s) for a in config["arms"] for s in config["seeds"]}
    if len(results) != len(expected) or {(r["arm"], r["seed"]) for r in results} != expected:
        raise ValueError("Every declared arm/seed must finish before test data can be opened")
    for arm, seed in expected:
        directory = run / f"{arm}-seed{seed}"
        if not all((directory / name).is_file() for name in ("best.pt", "last.pt", "result.json")):
            raise ValueError("Missing checkpoints or trial results; refusing test access")
    return results


def evaluate_heldout(run):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    require_complete(run, config)  # Must precede any call that reads test data.
    output = run / "heldout"
    if output.exists():
        raise FileExistsError("Held-out evaluation already exists; refusing to replace it")
    if not config["data"].endswith(".pt"):
        raise ValueError("This protocol is for the separate official public test file")
    torch.set_num_threads(config["threads"])
    device = choose_device(config["device"])
    dataset = load_dataset(ROOT / config["data"], validation_cases=config["validation_cases"],
                           split_seed=config["split_seed"], stride=config["stride"],
                           train_cases=config.get("train_cases"), include_test=True,
                           test_start=config.get("test_start", 0), test_cases=config.get("test_cases", 200))
    training_manifest = json.loads((run / "data-manifest.json").read_text())
    for name in ("train", "val"):
        if dataset["manifest"]["splits"][name] != training_manifest["splits"][name]:
            raise ValueError("Training/validation split changed")
    for path, digest in training_manifest["sha256"].items():
        if dataset["manifest"]["sha256"][path] != digest:
            raise ValueError("Training dataset changed")
    loader = DataLoader(TensorDataset(*dataset["test"]), batch_size=config["batch_size"])
    output.mkdir()
    write_json(output / "manifest.json", {
        "data": dataset["manifest"], "cases": len(dataset["test"][0]),
        "scope": "All declared arms, validation-selected checkpoints, prespecified official test window",
        "test_source_indices": dataset["manifest"]["test_source_indices"],
        "target_units": "archive target units after reversing our train-only normalization",
        "evaluation_seeds": config["eval_seeds"], "device": str(device),
        "training_registration": json.loads((run / "registration.json").read_text()),
        "analysis_source_sha256": sha256(__file__),
    })
    # Import late to keep the test-access guard easy to inspect.
    from .experiment import evaluate
    values = {arm: [] for arm in config["arms"]}
    for arm in config["arms"]:
        for seed in config["seeds"]:
            directory = run / f"{arm}-seed{seed}"
            manifest = json.loads((directory / "manifest.json").read_text())
            state = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
            for key, tensor in dataset["normalization"].items():
                torch.testing.assert_close(tensor, state["normalization"][key], rtol=0, atol=0)
            model = Transolver(ModelConfig(**manifest["model"])).to(device)
            model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=True))
            result = evaluate(model, loader, state["normalization"], device, config["eval_seeds"])
            result.update({"arm": arm, "seed": seed, "checkpoint_sha256": sha256(directory / "best.pt")})
            write_json(output / f"{arm}-seed{seed}.json", result)
            values[arm].append(result["per_case"])
            print(f"TEST {arm} seed={seed} relative_l2={result['mean_relative_l2']:.6f}", flush=True)
    summary = {"scope": "Held-out archive-unit relative L2; three training seeds; intervals exploratory",
               "seeds": config["seeds"], "cases": len(dataset["test"][0]), "arms": {},
               "comparisons": {}, "primary": "S1x8_vs_U1" if "S1x8" in values else None,
               "infrastructure_exclusions": 0}
    for arm, cases in values.items():
        cases = np.asarray(cases)
        summary["arms"][arm] = {"mean_test_relative_l2": float(cases.mean()),
                                "per_seed": cases.mean(axis=1).tolist()}
    pairs = [(arm, "U1") for arm in config["arms"] if arm != "U1"]
    pairs += [("S1x4", "U4"), ("S1x8", "U8"), ("S1x8", "S1x4"), ("S1x4", "S1x2")]
    for intervention, control in pairs:
        if intervention not in values or control not in values:
            continue
        comparison = paired_bootstrap(values[control], values[intervention])
        comparison["note"] = "Held-out cases; paired training seeds; three-seed interval remains exploratory"
        summary["comparisons"][f"{intervention}_vs_{control}"] = comparison
    primary = summary["comparisons"].get(summary["primary"])
    if primary:
        estimate = primary["relative_improvement"]
        low, high = primary["exploratory_95_interval"]
        summary["primary_decision"] = ("supports" if estimate >= 0.05 and low > 0 else
                                       "contradicts_target_magnitude" if high < 0.05 else "inconclusive")
    y = dataset["test"][1]
    baseline_errors = (dataset["normalization"]["u_mean"] - y).flatten(1).norm(dim=1)
    baseline_errors /= y.flatten(1).norm(dim=1).clamp_min(1e-12)
    summary["training_mean_baseline_relative_l2"] = baseline_errors.mean().item()
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    evaluate_heldout(parser.parse_args().run)
