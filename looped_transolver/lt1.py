"""LT1 to LT4: train every arm once on easy Darcy, then evaluate it everywhere.

Protocol: docs/test-time-looping/protocol.md, experiments LT1 to LT4. One command:

    python -m looped_transolver.lt1 --config configs/lt1.json --data DIR --output DIR [--parallel N]

Steps:
1. Make sure the dataset has every test level in the config (contrast.ensure adds missing
   levels to the LT0 dataset without touching existing files).
2. For each arm and seed: train with the LT0 recipe; a looped arm draws its loop count per
   batch. The checkpoint is chosen by validation error at the arm's training maximum
   (`select_loops`), never on test data.
3. Evaluate on validation and every test level: noise on (four fixed slicing-noise draws) at
   each count in `eval_loops`; noise off at every count from 1 to `trace_loops`, with the
   per-case hidden-state change at every loop for LT4.
4. Count forward FLOPs per arm and loop count.

With --parallel N, N arm-seed tasks train at once on the one GPU, each in its own process
(the models are small, so one task leaves most of a GPU idle). Each task writes only its own
files, atomically: checkpoints/, records/, flops/ and finally evals/<arm>_seed<seed>.npz,
whose presence marks the task done. Rerunning the same command with the same --output skips
finished tasks, so a preempted or timed-out job resumes. The decision analysis
(looped_transolver.lt_analysis) runs at the end and can be rerun on the output folder.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import math
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import contrast
from .looping import build, flops
from .lt0 import device_name, sync
from .model import PhysicsAttention, set_slice_noise


def counts_for(model, cfg, spec):
    if getattr(model, "fixed_depth", False):
        return [model.select_loops], [model.select_loops]
    on = spec.get("eval_loops", cfg["eval_loops"])
    return on, list(range(1, spec.get("trace_loops", cfg["trace_loops"]) + 1))


@torch.no_grad()
def loop_errors(model, x, u, stats, device, counts, seed, batch, trace=False):
    """Relative L2 per case after each loop count, for one noise draw (seed None = noise off).
    Returns ({count: [cases]}, [cases, max count] hidden-state changes or None)."""
    model.eval()
    if seed is None:
        set_slice_noise(model, False)
    else:
        torch.manual_seed(seed)
    errors, deltas = {k: [] for k in counts}, []
    # Scalars for Darcy; per-channel tensors for LT5's multi-channel benchmarks.
    u_mean, u_std = (torch.as_tensor(stats[k], device=device) for k in ("u_mean", "u_std"))
    try:
        for i in range(0, len(x), batch):
            preds, change = model.loop_outputs(x[i:i + batch].to(device), counts, trace)
            target = u[i:i + batch].to(device)
            norm = torch.linalg.vector_norm(target, dim=(1, 2))
            for k, p in preds.items():
                pred = p * u_std + u_mean
                errors[k].append((torch.linalg.vector_norm(pred - target, dim=(1, 2)) / norm).cpu())
            if trace and change is not None:
                deltas.append(change.cpu())
    finally:
        set_slice_noise(model, True)
    out = {k: torch.cat(v).numpy() for k, v in errors.items()}
    return out, (torch.cat(deltas).numpy() if deltas else None)


def stochastic(model):
    """True if the model has slicing noise; the FNO baselines have none, so their noise draws
    would repeat identical work."""
    return any(isinstance(m, PhysicsAttention) for m in model.modules())


def noise_on(model, x, u, stats, device, counts, cfg):
    seeds = cfg["eval_seeds"] if stochastic(model) else cfg["eval_seeds"][:1]
    draws = [loop_errors(model, x, u, stats, device, counts, s, cfg["eval_batch"])[0] for s in seeds]
    return {k: np.mean([d[k] for d in draws], 0) for k in counts}


def train(name, spec, seed, data, cfg, device, out):
    model = build(spec, seed, cfg).to(device)
    stats, (x, u), (vx, vu) = data["stats"], data["train"], data["val"]
    target = (u - stats["u_mean"]) / stats["u_std"]
    order = torch.Generator().manual_seed(seed)  # same batch order for every arm with this seed
    loops_rng = torch.Generator().manual_seed(seed + 20_000)  # same loop draws for every looped arm
    loader = DataLoader(TensorDataset(x, target), batch_size=cfg["batch_size"], shuffle=True, generator=order,
                        drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"],
                                                    total_steps=cfg["epochs"] * len(loader))
    torch.manual_seed(seed + 10_000)  # training slicing noise
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best, history, update_seconds, loops_used = (math.inf, None, -1), [], [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        sync(device)
        started, total = time.perf_counter(), 0.0
        for xb, yb in loader:
            loops = model.sample_train_loops(loops_rng)
            loops_used.append(loops)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb.to(device), loops=loops), yb.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: {name} seed {seed} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(xb)
        sync(device)
        update_seconds.append((time.perf_counter() - started) / len(loader))
        row = {"epoch": epoch + 1, "train_mse": total / (len(loader) * cfg["batch_size"])}
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]:
            val = float(noise_on(model, vx, vu, stats, device, [model.select_loops], cfg)[model.select_loops].mean())
            row["val_relative_l2"] = val
            if val < best[0]:
                best = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch + 1)
            print(f"{name} seed={seed} epoch={epoch + 1} train_mse={row['train_mse']:.3e} val={val:.4f}", flush=True)
        history.append(row)
    model.load_state_dict(best[1])
    path = out / "checkpoints" / f"{name}_seed{seed}.pt"
    torch.save(best[1], path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    record = {"arm": name, "seed": seed, "spec": spec, "select_loops": model.select_loops,
              "best_val_relative_l2": best[0], "best_epoch": best[2], "parameters": model.unique_parameters(),
              "mean_train_loops": float(np.mean(loops_used)), "history": history,
              "median_update_seconds": float(np.median(update_seconds[1:] or update_seconds)),
              "train_seconds": float(np.sum(update_seconds) * len(loader)),
              "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None}
    return model, record


def evaluate(model, spec, sets, stats, cfg, device):
    """Everything the analysis needs from one trained model, as flat npz arrays."""
    on_counts, off_counts = counts_for(model, cfg, spec)
    arrays = {"on_counts": np.array(on_counts), "off_counts": np.array(off_counts)}
    started = time.perf_counter()
    for level, (x, u) in sets.items():
        for k, err in noise_on(model, x, u, stats, device, on_counts, cfg).items():
            arrays[f"on/{level}/{k}"] = err.astype(np.float32)
        errs, deltas = loop_errors(model, x, u, stats, device, off_counts, None, cfg["eval_batch"],
                                   trace=not getattr(model, "fixed_depth", False))
        arrays[f"off/{level}"] = np.stack([errs[k] for k in off_counts], 1).astype(np.float32)
        if deltas is not None:
            arrays[f"delta/{level}"] = deltas.astype(np.float32)
    return arrays, time.perf_counter() - started


def load_sets(data_dir, cfg):
    stats = contrast.normalization(data_dir / "train.npz")
    data = {"stats": stats, "train": contrast.tensors(data_dir / "train.npz", stats),
            "val": contrast.tensors(data_dir / "val.npz", stats)}
    sets = {"val": data["val"]}
    for name, _, _ in contrast.levels(cfg):
        sets[name] = contrast.tensors(data_dir / f"test_{name}.npz", stats)
    return data, sets


def write_atomic(path, write):
    # Per-process temp name: seeds of one arm can race to write the shared flops/<arm>.json.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    tmp.replace(path)


def run_task(arm, seed, cfg, data_dir, out, threads):
    """Train, evaluate and save one arm and seed. Runs in its own process when --parallel > 1,
    so each task loads its own copy of the data and writes only its own files."""
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, sets = load_sets(data_dir, cfg)
    record, arrays = train_and_save(arm, seed, cfg, data, sets, out, device)
    in_dist = f"on/c{cfg['test_contrasts'][0]:g}_g{cfg['test_grids'][0]}/{record['select_loops']}"
    return f"done {arm} seed={seed}: val {record['best_val_relative_l2']:.4f} in-distribution {arrays[in_dist].mean():.4f}"


def train_and_save(arm, seed, cfg, data, sets, out, device):
    """Train one arm and seed, evaluate it on every set, and write its files under `out`.
    Shared by LT1 (Darcy contrast levels) and LT5 (standard benchmarks)."""
    spec = cfg["arms"][arm]
    for attempt in (1, 2):  # protocol: a nonfinite loss is rerun once with the same seed
        try:
            model, record = train(arm, spec, seed, data, cfg, device, out)
            break
        except RuntimeError as error:
            if "nonfinite" not in str(error) or attempt == 2:
                raise
            print(f"{arm} seed={seed}: {error}; rerunning once", flush=True)
    record["attempts"] = attempt
    arrays, record["eval_seconds"] = evaluate(model, spec, sets, data["stats"], cfg, device)
    flop_path = out / "flops" / f"{arm}.json"
    if not flop_path.exists():
        probe = sets["val"][0][:1].to(device)
        table = {str(k): flops(model, probe, k) for k in sorted(set(counts_for(model, cfg, spec)[0]))}
        write_atomic(flop_path, lambda p: p.write_text(json.dumps(table)))
    write_atomic(out / "records" / f"{arm}_seed{seed}.json", lambda p: p.write_text(json.dumps(record, indent=2)))
    # The evaluation file is written last: its presence marks the task as complete.
    def save(path):
        with open(path, "wb") as handle:
            np.savez_compressed(handle, **arrays)

    write_atomic(out / "evals" / f"{arm}_seed{seed}.npz", save)
    return record, arrays


def collect(out):
    """Merge per-task records and FLOP tables into runs.json and flops.json."""
    runs = [json.loads(p.read_text()) for p in sorted((out / "records").glob("*.json"))]
    (out / "runs.json").write_text(json.dumps(runs, indent=2))
    table = {p.stem: json.loads(p.read_text()) for p in sorted((out / "flops").glob("*.json"))}
    (out / "flops.json").write_text(json.dumps(table, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="dataset directory (generated or extended)")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "runs/lt1")))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for data generation")
    parser.add_argument("--arms", help="comma-separated subset of the config's arms (default: all)")
    parser.add_argument("--parallel", type=int, default=1, help="arm-seed tasks trained at once on the device")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads per task (default: cores / parallel)")
    parser.add_argument("--no-analysis", action="store_true", help="skip the decision analysis at the end")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    arms = args.arms.split(",") if args.arms else list(cfg["arms"])
    unknown = [a for a in arms if a not in cfg["arms"]]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}")
    for sub in ("checkpoints", "evals", "records", "flops"):
        (args.output / sub).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    env = {"device": device_name(device), "torch": torch.__version__, "python": platform.python_version(),
           "host": platform.node(), "commit": commit, "arms": arms, "parallel": args.parallel, "config": cfg}
    if Path("source_manifest.json").exists():  # written by workloads/test-time-looping/snapshot.sh
        env["source_manifest"] = json.loads(Path("source_manifest.json").read_text())
    (args.output / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps({k: v for k, v in env.items() if k != "config"}), flush=True)

    manifest = contrast.ensure(args.data, cfg, workers=args.workers)
    (args.output / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    cg = {}
    for name, _, _ in contrast.levels(cfg):
        with np.load(args.data / f"test_{name}.npz") as d:
            cg[name] = d["cg_iterations"]
    np.savez_compressed(args.output / "cg_iterations.npz", **cg)

    # Slowest arms first so the parallel slots stay busy to the end.
    order = cfg.get("launch_order", [])
    arms.sort(key=lambda a: order.index(a) if a in order else len(order))
    tasks = [(a, s) for a in arms for s in cfg["seeds"]
             if not (args.output / "evals" / f"{a}_seed{s}.npz").exists()]
    print(f"{len(tasks)} tasks to run, {args.parallel} at a time", flush=True)
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.parallel)
    failures = []
    if args.parallel <= 1:
        for arm, seed in tasks:
            print(run_task(arm, seed, cfg, args.data, args.output, threads), flush=True)
            collect(args.output)
    else:
        context = multiprocessing.get_context("spawn")  # CUDA cannot be forked
        with ProcessPoolExecutor(args.parallel, mp_context=context) as pool:
            futures = {pool.submit(run_task, a, s, cfg, args.data, args.output, threads): (a, s) for a, s in tasks}
            for future in as_completed(futures):
                arm, seed = futures[future]
                try:
                    print(future.result(), flush=True)
                except Exception:
                    failures.append(f"{arm} seed={seed}")
                    print(f"FAILED {arm} seed={seed}:\n{traceback.format_exc()}", flush=True)
                collect(args.output)
    collect(args.output)

    if failures:
        raise SystemExit(f"{len(failures)} tasks failed: {failures}. Rerun the same command to retry them.")
    if not args.no_analysis:
        from .lt_analysis import analyze_dir

        summary = analyze_dir(args.output, cfg)
        print(json.dumps(summary["decisions"], indent=2), flush=True)


if __name__ == "__main__":
    main()
