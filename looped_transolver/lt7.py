"""LT7: compare distinct and copied Plasticity cases on the same final U8 checkpoint.

    python -m looped_transolver.lt7 --config configs/lt7.json --root RAW --output RUN --parallel 6

The original 900-row training split is a separate reference only. Both arms
train on the full specified training rows, including the last partial batch.
No validation holdout or test-based checkpoint selection. The output layout
and channel order follow benchmarks.plasticity.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.io import loadmat
import torch

from .benchmarks import grid, _with_pos
from .data import sha256
from .looping import build
from .lt0 import device_name
from .lt1 import noise_on, write_atomic

TRAIN_END = {"U8": 808, "U8-legacy": 900}
TEST = {"clean": (808, 888), "copied": (907, 987)}


def save_json(path, obj):
    write_atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n"))


def prepare(path, cache, shape):
    """Decode the large .mat once for all workers. Verify copies before dtype conversion."""
    data = loadmat(path, variable_names=["input", "output"])
    inp, out = data["input"], data["output"]
    n, h, w, t, c = shape
    if n != 987 or inp.shape != (n, h) or out.shape != tuple(shape):
        raise ValueError(f"Unexpected Plasticity shapes: {inp.shape}, {out.shape}")
    if not np.array_equal(inp[888:], inp[:99]) or not np.array_equal(out[888:], out[:99]):
        raise ValueError("Plasticity input/output copies differ from the registered 888:987 mapping")
    if len(np.unique(inp[:888].astype(np.float32), axis=0)) != 888:
        raise ValueError("Expected distinct training and clean test profiles")
    field = np.repeat(inp.astype(np.float32)[:, :, None], w, axis=2).reshape(n, h * w, 1)
    x = _with_pos(grid(h, w), field)
    y = out.swapaxes(-2, -1).astype(np.float32, order="C").reshape(n, h * w, c * t)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite Plasticity data")
    np.save(cache / "x.npy", x)
    np.save(cache / "y.npy", y)


def tensors(cache, n, device):
    x, y = [torch.from_numpy(np.load(cache / f"{k}.npy", mmap_mode="c")).to(device) for k in ("x", "y")]
    sx, mx = torch.std_mean(x[:n], dim=(0, 1), correction=0)
    sy, my = torch.std_mean(y[:n], dim=(0, 1), correction=0)
    x, sy = (x - mx) / (sx + 1e-8), sy + 1e-8
    return x, y, (y[:n] - my) / sy, {"u_mean": my, "u_std": sy, "x_mean": mx, "x_std": sx + 1e-8}


def train(arm, seed, cfg, cache, output, threads):
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"{arm}_seed{seed}"
    n, bs = TRAIN_END[arm], cfg["batch_size"]
    x, y, target, stats = tensors(cache, n, device)
    model = build({"kind": "untied", "blocks": 8}, seed,
                  dict(cfg, input_channels=x.shape[-1], output_channels=y.shape[-1])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=cfg["epochs"] * math.ceil(n / bs))
    order = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)
    history = []
    resume = output / "progress" / f"{name}.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        order.set_state(state["order"])
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        history = state["history"]
        print(f"{name} resuming after epoch {len(history)}", flush=True)
        del state

    model.train()
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        started = time.perf_counter()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(n, generator=order).to(device).split(bs):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x.index_select(0, idx)), target.index_select(0, idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.detach() * idx.numel()
        mse = float(total) / n
        if not math.isfinite(mse):
            raise RuntimeError(f"nonfinite loss: {name} epoch {epoch}")
        elapsed = time.perf_counter() - started
        history.append({"epoch": epoch, "train_mse": mse, "seconds": elapsed})
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg["epochs"]:
            print(f"{name} epoch={epoch} train_mse={mse:.5g} seconds={elapsed:.2f}", flush=True)
        if epoch % 25 == 0:
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "order": order.get_state(),
                     "cpu": torch.get_rng_state(), "history": history}
            if device.type == "cuda":
                state["cuda"] = torch.cuda.get_rng_state()
            write_atomic(resume, lambda p: torch.save(state, p))
            del state

    weights = output / "checkpoints" / f"{name}.pt"
    write_atomic(weights, lambda p: torch.save(model.state_dict(), p))
    record = {"arm": arm, "seed": seed, "train_rows": n, "parameters": model.unique_parameters(),
              "history": history, "checkpoint_sha256": sha256(weights), "optimizer_steps": scheduler.last_epoch,
              "normalization": {key: val.cpu().tolist() for key, val in stats.items()},
              "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
    save_json(output / "records" / f"{name}.json", record)
    errors = {}
    for split, (lo, hi) in TEST.items():
        if arm == "U8-legacy" and split == "clean":
            continue  # These 80 rows were used in the legacy fit.
        err = noise_on(model, x[lo:hi], y[lo:hi], stats, device, [8], cfg)[8]
        if not np.isfinite(err).all():
            raise RuntimeError(f"Nonfinite errors for {name} {split}")
        errors[split] = err.tolist()
    save_json(output / "evals" / f"{name}.json", errors)
    resume.unlink(missing_ok=True)
    print(f"{name} completed", flush=True)


def compare(clean, copied, cfg):
    """Pair seeds across splits. Resample independent case IDs within each split, shared across seeds."""
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n, m = clean.shape
    if copied.shape != (n, m) or not np.isfinite([clean, copied]).all() or copied.mean() <= 0:
        raise ValueError("Invalid clean/copy measurements")
    ratios = np.empty(cfg["bootstrap_reps"])
    for i in range(len(ratios)):
        s = rng.integers(n, size=n)
        a, b = rng.integers(m, size=(2, m))
        ratios[i] = clean[np.ix_(s, a)].mean() / copied[np.ix_(s, b)].mean()
    low, high = np.percentile(ratios, [2.5, 97.5])
    point = clean.mean() / copied.mean()
    if point >= cfg["support_ratio"] and low > 1:
        decision = "supported"
    elif low <= 1 <= high or high < 1:
        decision = "contradicted"
    else:
        decision = "inconclusive"
    return {"point": float(point), "low": float(low), "high": float(high), "decision": decision}


def analyze(output, cfg):
    def read(arm, split):
        values = [json.loads((output / "evals" / f"{arm}_seed{s}.json").read_text())[split]
                  for s in cfg["seeds"]]
        errors = np.asarray(values)
        if errors.shape != (len(cfg["seeds"]), 80) or not np.isfinite(errors).all():
            raise ValueError(f"Incomplete errors for {arm} {split}")
        return errors

    clean, copied = read("U8", "clean"), read("U8", "copied")
    ratio = compare(clean, copied, cfg)
    summary = {"clean_to_copied": ratio, "decision": ratio["decision"],
               "seeds": cfg["seeds"], "published_reference": cfg["published_reference"]}
    for label, arr in (("clean", clean), ("copied", copied), ("legacy", read("U8-legacy", "copied"))):
        summary[label] = {"mean": float(arr.mean()), "per_seed": arr.mean(1).tolist(),
                          "case_quantiles_05_50_95": np.quantile(arr.mean(0), [.05, .5, .95]).tolist()}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lt7.json"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.output
    env = out / "environment.json"
    if env.exists() and json.loads(env.read_text())["config"] != cfg:
        raise ValueError("Refusing to mix results from different configurations")
    if args.analysis_only:
        analyze(out, cfg)
        return
    if not args.root:
        parser.error("--root is required when training")
    for sub in ("checkpoints", "records", "progress", "evals"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    raw = args.root / "plasticity/plas_N987_T20.mat"
    metadata = {"config": cfg, "train_end_exclusive": TRAIN_END, "test_ranges": TEST,
                "file_sha256": sha256(raw), "torch": torch.__version__, "python": platform.python_version(),
                "device": device_name(torch.device("cuda" if torch.cuda.is_available() else "cpu"))}
    if Path("source_manifest.json").exists():
        metadata["source_manifest"] = json.loads(Path("source_manifest.json").read_text())
    if env.exists() and json.loads(env.read_text())["file_sha256"] != metadata["file_sha256"]:
        raise ValueError("Raw data differs from previous run")
    tasks = [(a, s) for a in TRAIN_END for s in cfg["seeds"] if not (out / "evals" / f"{a}_seed{s}.json").exists()]
    if tasks:
        with TemporaryDirectory(prefix="lt7-") as tmp:
            cache = Path(tmp)
            prepare(raw, cache, cfg["data_shape"])
            if not env.exists():
                save_json(env, metadata)
            print(f"Verified all 99 duplicates. {len(tasks)} tasks on {metadata['device']}", flush=True)
            if args.parallel == 1:
                for a, s in tasks:
                    train(a, s, cfg, cache, out, args.threads)
            else:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(args.parallel, mp_context=ctx) as pool:
                    futures = [pool.submit(train, a, s, cfg, cache, out, args.threads) for a, s in tasks]
                    for item in as_completed(futures):
                        item.result()
    analyze(out, cfg)


if __name__ == "__main__":
    main()
