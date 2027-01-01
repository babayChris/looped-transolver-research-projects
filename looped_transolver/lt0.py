"""LT0: is the contrast/grid difficulty scale real, and can an untied Transolver learn the easy setting?

Protocol: docs/test-time-looping/protocol.md, experiment LT0. One command runs every step:
generate data (if absent), train each arm x seed on the easy training set, select checkpoints
on validation only, evaluate every test level (four slicing-noise draws plus a noise-off pass),
and write the decision analysis. Usage:

    python -m looped_transolver.lt0 --config configs/lt0.json --data DIR --output DIR
"""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import contrast
from .model import make_arm, set_slice_noise


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def per_case_error(model, x, u, stats, device, seeds, batch):
    """Relative L2 per case, averaged over the given slicing-noise seeds (or noise off)."""
    model.eval()
    draws = []
    for seed in seeds:
        if seed is None:
            set_slice_noise(model, False)
        else:
            torch.manual_seed(seed)
        errors = []
        for i in range(0, len(x), batch):
            pred = model(x[i:i + batch].to(device)) * stats["u_std"] + stats["u_mean"]
            target = u[i:i + batch].to(device)
            errors.append((torch.linalg.vector_norm(pred - target, dim=(1, 2))
                           / torch.linalg.vector_norm(target, dim=(1, 2))).cpu())
        set_slice_noise(model, True)
        draws.append(torch.cat(errors))
    return torch.stack(draws).mean(0).numpy()


def train_one(arm, seed, data, cfg, device, out):
    model = make_arm(arm, seed, reference_depth=cfg["reference_depth"], width=cfg["width"], heads=cfg["heads"],
                     slices=cfg["slices"], mlp_ratio=cfg["mlp_ratio"], checkpointing=False).to(device)
    stats, (x, u), (vx, vu) = data["stats"], data["train"], data["val"]
    target = (u - stats["u_mean"]) / stats["u_std"]
    order = torch.Generator().manual_seed(seed)  # same batch order for every arm with this seed
    loader = DataLoader(TensorDataset(x, target), batch_size=cfg["batch_size"], shuffle=True, generator=order,
                        drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"],
                                                    total_steps=cfg["epochs"] * len(loader))
    torch.manual_seed(seed + 10_000)  # training slicing noise
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best, history, update_seconds = (math.inf, None, -1), [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        sync(device)
        started, total = time.perf_counter(), 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb.to(device)), yb.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: {arm} seed {seed} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(xb)
        sync(device)
        update_seconds.append((time.perf_counter() - started) / len(loader))
        row = {"epoch": epoch + 1, "train_mse": total / (len(loader) * cfg["batch_size"])}
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]:
            val = float(per_case_error(model, vx, vu, stats, device, cfg["eval_seeds"], cfg["eval_batch"]).mean())
            row["val_relative_l2"] = val
            if val < best[0]:
                best = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch + 1)
            print(f"{arm} seed={seed} epoch={epoch + 1} train_mse={row['train_mse']:.3e} val={val:.4f}", flush=True)
        history.append(row)
    model.load_state_dict(best[1])
    torch.save(best[1], out / f"{arm}_seed{seed}.pt")
    record = {"arm": arm, "seed": seed, "best_val_relative_l2": best[0], "best_epoch": best[2],
              "parameters": model.unique_parameters(), "history": history,
              "median_update_seconds": float(np.median(update_seconds[1:] or update_seconds)),
              "train_seconds": float(np.sum(update_seconds) * len(loader)),
              "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None}
    return model, record


def bootstrap(stat, errors, reps=5000, seed=0):
    """Hierarchical bootstrap over training seeds then test cases. errors: dict level ->
    array [seeds, cases]; every level shares seeds and cases, so ratios stay paired."""
    rng = np.random.default_rng(seed)
    first = next(iter(errors.values()))
    n_seeds, n_cases = first.shape
    out = np.empty(reps)
    for r in range(reps):
        s, c = rng.integers(0, n_seeds, n_seeds), rng.integers(0, n_cases, n_cases)
        out[r] = stat({k: v[np.ix_(s, c)] for k, v in errors.items()})
    point = stat(errors)
    return {"point": float(point), "low": float(np.percentile(out, 2.5)), "high": float(np.percentile(out, 97.5))}


def spearman(a, b):
    """Spearman correlation with tied values given their average rank. Loop counts and solver
    iterations are integers with many ties; ranking them by argsort broke ties in an arbitrary,
    platform-dependent order (LT4's DEQ correlation came out 0.507 on the cluster, 0.452 on a Mac)."""
    from scipy.stats import rankdata

    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def analyze(cfg, level_info, cg, errors):
    """errors[arm][level] = array [seeds, cases] of noise-on errors."""
    names = [name for name, _, _ in contrast.levels(cfg)]
    g0, c0 = cfg["test_grids"][0], cfg["test_contrasts"][0]
    contrast_steps = [f"c{c:g}_g{g0}" for c in cfg["test_contrasts"]]
    grid_steps = [f"c{c0:g}_g{g}" for g in cfg["test_grids"]]
    result = {"cg": {}, "learnability": {}, "neural_difficulty": {}, "decisions": {}}

    for name in names:
        it = cg[name]
        result["cg"][name] = {"median": float(np.median(it)), "q25": float(np.percentile(it, 25)),
                              "q75": float(np.percentile(it, 75))}
    ratios = lambda steps: [result["cg"][b]["median"] / result["cg"][a]["median"] for a, b in zip(steps, steps[1:])]
    result["cg"]["contrast_step_ratios"], result["cg"]["grid_step_ratios"] = ratios(contrast_steps), ratios(grid_steps)
    cg_ok = all(r >= 1.3 for r in result["cg"]["contrast_step_ratios"] + result["cg"]["grid_step_ratios"])
    cg_monotone = all(r > 1 for r in result["cg"]["contrast_step_ratios"] + result["cg"]["grid_step_ratios"])

    in_dist = contrast_steps[0]
    for arm, by_level in errors.items():
        result["learnability"][arm] = bootstrap(lambda e: e[in_dist].mean(), {in_dist: by_level[in_dist]})
    gate_arm = cfg["gate_arm"]
    gate = result["learnability"][gate_arm]["point"]

    e = errors[gate_arm]
    result["neural_difficulty"]["mean_error"] = {n: float(e[n].mean()) for n in names}
    step = lambda a, b: bootstrap(lambda d: d[b].mean() / d[a].mean(), {a: e[a], b: e[b]})
    result["neural_difficulty"]["contrast_steps"] = {f"{a}->{b}": step(a, b) for a, b in zip(contrast_steps, contrast_steps[1:])}
    result["neural_difficulty"]["grid_steps"] = {f"{a}->{b}": step(a, b) for a, b in zip(grid_steps, grid_steps[1:])}
    c64 = f"c{cfg['contradiction_contrast']:g}_g{g0}"
    span = step(contrast_steps[0], c64)
    result["neural_difficulty"]["base_to_contradiction_level"] = span
    pooled_err = np.concatenate([e[n].mean(0) for n in names])
    pooled_cg = np.concatenate([cg[n] for n in names])
    result["neural_difficulty"]["spearman_error_vs_cg"] = spearman(pooled_err, pooled_cg)

    d = result["decisions"]
    if not cg_monotone:
        d["difficulty_scale"] = "contradicted: CG iterations do not rise at every level"
    else:
        d["difficulty_scale"] = "supported" if cg_ok else "partial: monotone, but a step is below 1.3x"
    if gate <= cfg["gate_pass"]:
        d["learnability"] = f"supported: {gate_arm} in-distribution error {gate:.4f} <= {cfg['gate_pass']}"
    elif gate > cfg["gate_fail"]:
        d["learnability"] = f"contradicted (after extension) or extend once: {gate_arm} error {gate:.4f} > {cfg['gate_fail']}"
    else:
        d["learnability"] = f"inconclusive: {gate_arm} error {gate:.4f}; double the epochs once"
    steps_up = [s["low"] > 1 for s in result["neural_difficulty"]["contrast_steps"].values()]
    if all(steps_up):
        d["neural_difficulty"] = "supported: error rises at every contrast step"
    elif span["low"] <= 1:
        d["neural_difficulty"] = "contradicted: error ratio from base to contradiction level includes 1"
    else:
        d["neural_difficulty"] = "inconclusive: error rises overall but not at every step"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="dataset directory (generated if absent)")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "runs/lt0")))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    env = {"device": device_name(device), "torch": torch.__version__, "python": platform.python_version(),
           "host": platform.node(), "commit": commit, "config": cfg}
    if Path("source_manifest.json").exists():  # written by workloads/test-time-looping/snapshot.sh
        env["source_manifest"] = json.loads(Path("source_manifest.json").read_text())
    (args.output / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps({k: v for k, v in env.items() if k != "config"}), flush=True)

    if not (args.data / "manifest.json").exists():
        contrast.generate(args.data, cfg, workers=args.workers)
    manifest = json.loads((args.data / "manifest.json").read_text())
    (args.output / "data_manifest.json").write_text(json.dumps(manifest, indent=2))

    stats = contrast.normalization(args.data / "train.npz")
    data = {"stats": stats, "train": contrast.tensors(args.data / "train.npz", stats),
            "val": contrast.tensors(args.data / "val.npz", stats)}
    tests, cg = {}, {}
    for name, _, _ in contrast.levels(cfg):
        path = args.data / f"test_{name}.npz"
        tests[name] = contrast.tensors(path, stats)
        with np.load(path) as d:
            cg[name] = d["cg_iterations"]

    runs, noise_on, noise_off = [], {}, {}
    for arm in cfg["arms"]:
        noise_on[arm], noise_off[arm] = {n: [] for n in tests}, {n: [] for n in tests}
        for seed in cfg["seeds"]:
            model, record = train_one(arm, seed, data, cfg, device, args.output)
            for name, (x, u) in tests.items():
                noise_on[arm][name].append(per_case_error(model, x, u, stats, device, cfg["eval_seeds"], cfg["eval_batch"]))
                noise_off[arm][name].append(per_case_error(model, x, u, stats, device, [None], cfg["eval_batch"]))
            record["test_mean_error"] = {n: float(noise_on[arm][n][-1].mean()) for n in tests}
            runs.append(record)
            (args.output / "runs.json").write_text(json.dumps(runs, indent=2))
            del model
    errors = {a: {n: np.stack(v) for n, v in by.items()} for a, by in noise_on.items()}
    errors_off = {a: {n: np.stack(v) for n, v in by.items()} for a, by in noise_off.items()}
    np.savez_compressed(args.output / "per_case_errors.npz",
                        **{f"{a}/{n}/on": v for a, by in errors.items() for n, v in by.items()},
                        **{f"{a}/{n}/off": v for a, by in errors_off.items() for n, v in by.items()},
                        **{f"cg/{n}": v for n, v in cg.items()})
    result = analyze(cfg, manifest["levels"], cg, errors)
    result["noise_off_mean_error"] = {a: {n: float(v.mean()) for n, v in by.items()} for a, by in errors_off.items()}
    result["environment"] = {k: v for k, v in env.items() if k != "config"}
    result["profile"] = {r["arm"]: {"median_update_seconds": r["median_update_seconds"],
                                    "peak_memory_bytes": r["peak_memory_bytes"]} for r in runs}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["decisions"], indent=2), flush=True)


if __name__ == "__main__":
    main()
