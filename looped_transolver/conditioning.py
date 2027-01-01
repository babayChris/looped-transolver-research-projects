"""Compare attention-only input conditioning (AC) with the frozen LT1 LRI checkpoints.

python -m looped_transolver.conditioning --config configs/conditioning.json \
    --data LT1_DATA --checkpoints LT1_CHECKPOINTS --fresh NEW_TESTS --output OUT --parallel 3

Only AC is trained. Both models use the original normalization, validation split, and
slicing-noise draws. Each process handles one paired seed on the same device.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import contrast, looping, lt1
from .data import sha256
from .lt0 import bootstrap, device_name
from .lt_analysis import ratio_gain


class AttentionConditioned(looping.Looped):
    """Feed e separately to attention at every step while the MLP sees the residual.

    In LRI, setting z = h + e gives z_next = block(z). Here the same substitution
    leaves an explicit -e inside the second layer norm, so the shift cannot remove
    the conditioning from both branches.
    """

    def step(self, h, e):
        block = self.core.blocks[0]
        h = h + block.Attn(block.ln_1(h + e))
        return h + block.mlp(block.ln_2(h))


def build_ac(spec, seed, cfg):
    reference = looping.build(spec, seed, cfg)
    model = AttentionConditioned(reference.core.config, True, spec["sampling"], spec["loops"])
    model.load_state_dict(reference.state_dict())
    return model


def load_config(path):
    study = json.loads(path.read_text())
    cfg = json.loads((path.parent / study["recipe"]).read_text())
    cfg.update(study)
    cfg["arms"] = {"LRI": cfg["arms"]["LRI"], "AC": dict(cfg["arms"]["LRI"], conditioning="attention_only")}
    return cfg


def input_hashes(cfg, data, checkpoints, fresh):
    paths = [data / "train.npz", data / "val.npz"]
    paths.extend(checkpoints / f"LRI_seed{s}.pt" for s in cfg["seeds"])
    phases = None
    for name, c, g in contrast.levels(cfg):
        path = fresh / f"test_{name}.npz"
        paths.append(path)
        with np.load(path) as d:
            coeff = d["coeff"]
            if not len(coeff) or coeff.shape[1:] != (g, g) or not np.all(d["contrast"] == c):
                raise ValueError(f"incorrect test level: {path}")
            current = coeff > contrast.GEOMETRIC_MEAN
            if phases is not None and not np.array_equal(current, phases):
                raise ValueError("test contrasts must share ordered phase fields")
            phases = current
        original = data / path.name
        if original.exists():
            with np.load(original) as d:
                if np.array_equal(coeff, d["coeff"]):
                    raise ValueError(f"test level is identical to LT1: {path}")
    digests = {p.name: sha256(p) for p in paths}
    for name, expected in cfg.get("expected_sha256", {}).items():
        if digests.get(name) != expected:
            raise ValueError(f"input differs from registered LT1 artifact: {name}")
    return digests


def run_seed(seed, cfg, data, checkpoints, fresh, out):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = contrast.normalization(data / "train.npz")
    train_data = {k: contrast.tensors(data / f"{k}.npz", stats) for k in ("train", "val")}
    train_data["stats"] = stats
    sets = {"val": train_data["val"]}
    for name, _, _ in contrast.levels(cfg):
        sets[name] = contrast.tensors(fresh / f"test_{name}.npz", stats)

    baseline = out / "evals" / f"LRI_seed{seed}.npz"
    if not baseline.exists():
        spec = cfg["arms"]["LRI"]
        model = looping.build(spec, seed, cfg)
        weights = torch.load(checkpoints / f"LRI_seed{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        arrays, _ = lt1.evaluate(model.to(device), spec, sets, stats, cfg, device)
        del model

        def save(path):
            with path.open("wb") as f:
                np.savez_compressed(f, **arrays)

        lt1.write_atomic(baseline, save)
        print(f"Evaluated LRI seed={seed}", flush=True)

    if not (out / "evals" / f"AC_seed{seed}.npz").exists():
        # LT1 has a module-level factory. Scope the substitution to training in this
        # seed's process so all optimization, evaluation and checkpoint logic is shared.
        with patch.object(lt1, "build", build_ac):
            lt1.train_and_save("AC", seed, cfg, train_data, sets, out, device)
        print(f"Finished AC seed={seed}", flush=True)


def analyze(out, cfg):
    """Paired ratios of means. Positive gains indicate lower relative L2 error."""
    names = [n for n, _, _ in contrast.levels(cfg)]
    counts = cfg["eval_loops"]
    errors = {}
    for arm in ("LRI", "AC"):
        rows = []
        for seed in cfg["seeds"]:
            with np.load(out / "evals" / f"{arm}_seed{seed}.npz") as d:
                rows.append(np.stack([[d[f"on/{n}/{k}"] for k in counts] for n in names]))
        errors[arm] = np.stack(rows).astype(np.float64)
        if not np.isfinite(errors[arm]).all():
            raise ValueError(f"nonfinite test errors for {arm}")

    def gain(a, b):
        return bootstrap(ratio_gain("a", "b"), {"a": a, "b": b}, reps=cfg["bootstrap_reps"])

    levels = {}
    for i, name in enumerate(names):
        by_arm = {arm: {k: e[:, i, j, :] for j, k in enumerate(counts)} for arm, e in errors.items()}
        levels[name] = {
            "n_cases": by_arm["AC"][counts[0]].shape[1],
            "mean_error": {arm: {k: float(x.mean()) for k, x in curve.items()} for arm, curve in by_arm.items()},
            "gain_AC_over_LRI": {k: gain(by_arm["LRI"][k], by_arm["AC"][k]) for k in counts},
            "within_arm_gain": {
                arm: {f"{a}_to_{b}": gain(curve[a], curve[b]) for a, b in cfg["gain_pairs"]}
                for arm, curve in by_arm.items()
            },
        }
    return {"seeds": cfg["seeds"], "levels": levels}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "data", "checkpoints", "fresh", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = args.output
    hashes = input_hashes(cfg, args.data, args.checkpoints, args.fresh)
    for sub in ("checkpoints", "evals", "records", "flops"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    inputs = {"config": cfg, "sha256": hashes}
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if any(previous[k] != v for k, v in inputs.items()):
            raise ValueError("output directory contains a different study or inputs")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env = dict(inputs, device=device_name(device), torch=torch.__version__)
        if Path("source_manifest.json").exists():
            env["source_manifest"] = json.loads(Path("source_manifest.json").read_text())
        lt1.write_atomic(manifest, lambda p: p.write_text(json.dumps(env, indent=2)))

    task_args = (cfg, args.data, args.checkpoints, args.fresh, out)
    if args.parallel == 1:
        for seed in cfg["seeds"]:
            run_seed(seed, *task_args)
    else:
        with ProcessPoolExecutor(args.parallel, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(run_seed, seed, *task_args) for seed in cfg["seeds"]]
            for future in futures:
                future.result()
    lt1.collect(out)
    summary = analyze(out, cfg)
    lt1.write_atomic(out / "summary.json", lambda p: p.write_text(json.dumps(summary, indent=2)))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
