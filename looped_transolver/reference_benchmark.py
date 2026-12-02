"""Local paired Darcy32 comparison with open research architectures."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import load_dataset, sha256
from .experiment import ROOT, benchmark, code_identity, evaluate, train_arm, write_json
from .model import ModelConfig, Transolver
from .research_models import Reference

WIDTHS = {"Transolver": 16, "FNO": 8, "U-Net": 8}
RUN = ROOT / "runs/research-pareto"
SWEEP = ROOT / "runs/darcy32-parameters"
CONFIG = json.loads((SWEEP / "w64/config.json").read_text())
DEVICE = torch.device("mps")


def smoke():
    x = torch.randn(2, 1024, 3, device=DEVICE)
    for model in [Transolver(ModelConfig(width=8, unique_blocks=1, evaluations=4)),
                  *(Reference(a, w) for a, w in WIDTHS.items())]:
        model.to(DEVICE)
        y = model(x)
        assert y.shape == (2, 1024, 1)
        y.square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        print(model.config, 'PASS', flush=True)


def run():
    torch.set_num_threads(4)
    RUN.mkdir(exist_ok=True, parents=True)
    options = dict(validation_cases=100, split_seed=42, train_cases=384, test_start=200, test_cases=200)
    data = load_dataset(ROOT / CONFIG["data"], **options)
    assert data["manifest"] == json.loads((SWEEP / "w64/data-manifest.json").read_text())
    identity = code_identity()
    identity["reference_source"] = {p.name: sha256(p) for p in (ROOT/"third_party/transolver_2024").glob("*.py")}
    for seed in CONFIG["seeds"]:
        for family, width in WIDTHS.items():
            path = RUN / f"{family}-{seed}"
            if (path/"result.json").exists():
                continue
            torch.manual_seed(seed)
            cfg = dict(CONFIG, arms=list(WIDTHS), width=width, output=str(RUN.relative_to(ROOT)),
                       protocol="docs/latency-pareto.md", checkpointing=False)
            train_arm(cfg, family, seed, data, DEVICE, path, identity, model=Reference(family, width))
    data = load_dataset(ROOT / CONFIG["data"], include_test=True, **options)
    assert data["manifest"]["test_source_indices"] == list(range(200,400))
    test = DataLoader(TensorDataset(*data["test"]), batch_size=8)
    groups = {}
    models = []
    for width in [4,8,16,32,64]:
        for arm in CONFIG["arms"]:
            name = f"{arm} w{width}"
            groups[name] = {"family":arm, "width":width, "errors":[], "timings":[]}
            for seed in CONFIG["seeds"]:
                path = SWEEP / f"w{width}"
                checkpoint = path / f"{arm}-seed{seed}/best.pt"
                held = json.loads((path / f"heldout/{arm}-seed{seed}.json").read_text())
                assert held["checkpoint_sha256"] == sha256(checkpoint)
                model = Transolver(ModelConfig(width=width, unique_blocks=4 if arm=="U4" else 1,
                                                evaluations=1 if arm=="U1" else 4))
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                models.append((name, seed, model.to(DEVICE)))
                groups[name]["errors"].append(held["mean_relative_l2"])
    for family, width in WIDTHS.items():
        row = groups[family] = {"family":family,"width":width,"errors":[],"timings":[]}
        for seed in CONFIG["seeds"]:
            path = RUN / f"{family}-{seed}"
            model = Reference(family,width).to(DEVICE)
            model.load_state_dict(torch.load(path/"best.pt",map_location=DEVICE,weights_only=True))
            held = evaluate(model,test,data["normalization"],DEVICE,CONFIG["eval_seeds"])
            held["checkpoint_sha256"] = sha256(path/"best.pt")
            write_json(path/"heldout.json",held)
            row["errors"].append(held["mean_relative_l2"])
            models.append((family, seed, model))
    rng = random.Random(91825)
    for round_id in range(3):
        rng.shuffle(models)
        for name,seed,model in models:
            t = benchmark(model,data["val"][0],DEVICE,repeats=35,warmup=10)
            groups[name]["timings"].append(dict(t,seed=seed,round=round_id))
            groups[name]["parameters"] = model.unique_parameters()
    for row in groups.values():
        row["ms"] = float(np.median([x["median_ms"] for x in row["timings"]]))
        row["error"] = float(np.mean(row["errors"]))
    for name,row in groups.items():
        row["frontier"] = not any(other["ms"] <= row["ms"] and other["error"] <= row["error"]
                                   and (other["ms"] < row["ms"] or other["error"] < row["error"])
                                   for other in groups.values())
    write_json(ROOT/"output/latency-pareto.json",groups)


if __name__ == "__main__":
    {"smoke": smoke, "run": run}[sys.argv[1]]()
