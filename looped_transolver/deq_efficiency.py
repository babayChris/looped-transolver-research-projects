"""Frozen FNO-DEQ policies on new Darcy cases, using LT1 training normalization.

python -m looped_transolver.deq_efficiency --data LT1 --fresh NEW \
    --checkpoints LT1_RUN/checkpoints --output RUN

For concurrent accuracy checks, use --phase accuracy --seed N once per seed.
Then run --phase timing alone on the same device, and --phase summarize --output RUN.
Latency is synchronized, warm, resident-input wall time for a whole batch.
"""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from . import contrast
from .baselines import _relative_change, anderson_iterates
from .data import sha256
from .looping import build
from .lt0 import device_name, sync
from .lt_analysis import first_settled

# Selected on the original LT1 validation set. Do not tune on the new geometries.
TAU = 0.012589254117941675
CAP = 64
POLICIES = ("fixed5", "adaptive", "fixed32")
FIXED = {"fixed5": 5, "fixed32": 32}


@torch.inference_mode()
def adaptive(model, x, tau=TAU, cap=CAP):
    """Freeze each first crossing, run the shared batch only until its last crossing.

    Anderson solves independently per row. Already-finished rows continue to occupy
    compute until the last row exits. The actual batch cost is max(steps), not mean.
    """
    if cap < 1:
        raise ValueError("cap must be positive")
    injection, grid = model.inject(x)
    previous = saved = torch.zeros_like(injection)
    steps = torch.full((len(x),), cap, dtype=torch.long, device=x.device)
    done = torch.zeros_like(steps, dtype=torch.bool)
    for t, z in anderson_iterates(lambda v: model.deq_block(v, injection),
                                  previous, cap, **model.anderson):
        crossed = _relative_change(z, previous) < tau
        saved = torch.where(done[:, None, None, None], saved, z)
        steps = torch.where(crossed & ~done, t, steps)
        done = done | crossed
        if done.all().item():
            break
        previous = z
    return model.readout(saved, grid), steps, done, t


@torch.inference_mode()
def checked_batch(model, x, target, stats):
    """Verify every online exit against a separate uninterrupted Anderson trajectory.

    That trajectory also supplies the two fixed predictions. Extend it to 64 if
    a case has not settled by 32. Comparisons use LT4's exact strict threshold.
    """
    pred, steps, done, iterations = adaptive(model, x)
    counts = set(steps.tolist()) | set(FIXED.values())
    if iterations >= 32:
        counts.add(CAP)
    outputs, delta = model.loop_outputs(x, sorted(counts), trace=True)
    changes = delta.cpu().numpy()
    if not np.isfinite(changes).all():
        raise ValueError("nonfinite hidden state change")
    expected = first_settled(changes, TAU)
    np.testing.assert_array_equal(steps.cpu().numpy(), expected)
    np.testing.assert_array_equal(done.cpu().numpy(), (changes < TAU).any(axis=1))
    if iterations != expected.max():
        raise AssertionError("did not exit at the final stop in the batch")
    reference = torch.stack([outputs[int(t)][i] for i, t in enumerate(expected)])
    torch.testing.assert_close(pred, reference, atol=1e-5, rtol=1e-4)
    norm = torch.linalg.vector_norm(target, dim=(1, 2))

    def error(y):
        diff = y * stats["u_std"] + stats["u_mean"] - target
        return (torch.linalg.vector_norm(diff, dim=(1, 2)) / norm).cpu().numpy()

    return {**{p: error(outputs[k]) for p, k in FIXED.items()}, "adaptive": error(pred),
            "steps": expected, "batch_steps": np.full(len(x), iterations),
            "settled": done.cpu().numpy(),
            "max_abs_trace_difference": (pred - reference).abs().flatten(1).amax(1).cpu().numpy()}


def accuracy(model, x, target, stats, batch):
    rows = [checked_batch(model, x[i:i + batch], target[i:i + batch], stats)
            for i in range(0, len(x), batch)]
    result = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    if not all(np.isfinite(result[p]).all() for p in POLICIES):
        raise ValueError("nonfinite relative error")
    return result


@torch.inference_mode()
def timing(model, x, batch, seed, warmup, repeats):
    """Shuffle the three policies within each paired input. Do no trace work here."""
    if len(x) < batch or min(warmup, repeats) < 1:
        raise ValueError("need enough examples and positive warmup and repeat counts")
    rng = np.random.default_rng(29011 + seed)
    result = {key: [] for key in (*POLICIES, "steps", "indices", "order")}
    for i in range(-warmup, repeats):
        indices = rng.choice(len(x), size=batch, replace=False)
        order = rng.permutation(len(POLICIES))
        xb = x[indices]
        for idx in order:
            policy = POLICIES[idx]
            sync(x.device)
            start = time.perf_counter_ns()
            if policy == "adaptive":
                y, _, _, steps = adaptive(model, xb)
            else:
                y = model(xb, loops=FIXED[policy])
            sync(x.device)
            ms = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                result[policy].append(ms)
            del y
        if i >= 0:
            result["indices"].append(indices)
            result["order"].append(order)
            result["steps"].append(steps)
    return {k: np.array(v) for k, v in result.items()}


def run_phase(args, cfg, phase):
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    if not set(seeds).issubset(cfg["seeds"]):
        raise ValueError("unknown DEQ seed")
    name = phase if args.seed is None else f"{phase}_seed{args.seed}"
    out = args.output / name
    if out.with_suffix(".npz").exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    device = torch.device(args.device)
    stats = contrast.normalization(args.data / "train.npz")
    manifest = dict(phase=phase, policy_order=POLICIES, tau=TAU, cap=CAP, seeds=seeds,
                    torch=torch.__version__, python=platform.python_version(),
                    device=device_name(device), threads=torch.get_num_threads(),
                    train_sha256=sha256(args.data / "train.npz"), normalization=stats,
                    config_sha256=sha256(args.config), fresh_sha256={}, checkpoint_sha256={},
                    batches={})
    if phase == "timing":
        manifest.update(warmup=args.warmup, repeats=args.repeats, unit="ms per whole batch",
                        scope="resident input through readout, including stopping and synchronization")
    models, arrays = {}, {}
    for seed in seeds:
        path = args.checkpoints / f"DEQ_seed{seed}.pt"
        manifest["checkpoint_sha256"][seed] = sha256(path)
        model = build(cfg["arms"]["DEQ"], seed, cfg)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[seed] = model.to(device).eval()
    for level, c, g in contrast.levels(cfg):
        if phase == "timing" and (g != cfg["train_grid"] or c not in (4, 32)):
            continue
        path = args.fresh / f"test_{level}.npz"
        manifest["fresh_sha256"][level] = sha256(path)
        with np.load(path) as f:
            if f["coeff"].shape != (cfg["n_test"], g, g) or not (f["contrast"] == c).all():
                raise ValueError(f"unexpected grid, contrast or case count in {path}")
        x, target = (v.to(device) for v in contrast.tensors(path, stats))
        # CPU FFT and Anderson history are memory-bound on the finer grids.
        batch = cfg["eval_batch"] if device.type == "cuda" else {33: 8, 65: 2, 129: 1}.get(g, 8)
        batches = [1, 16] if phase == "timing" else [batch]
        manifest["batches"][level] = batches
        for batch in batches:
            prefix = f"{level}/b{batch}" if phase == "timing" else level
            rows = []
            for seed, model in models.items():
                start = time.perf_counter()
                if phase == "accuracy":
                    result = accuracy(model, x, target, stats, batch)
                else:
                    result = timing(model, x, batch, seed, args.warmup, args.repeats)
                rows.append(result)
                print(f"{phase} {prefix} seed={seed} {time.perf_counter()-start:.1f}s "
                      f"mean steps={result['steps'].mean():.3f}", flush=True)
            for key in rows[0]:
                arrays[f"{prefix}/{key}"] = np.stack([row[key] for row in rows])
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2, allow_nan=False))


def load_phase(out, phase, cfg, config_hash):
    """Join shards only when settings, seeds and inputs agree."""
    paths = [out / phase] if (out / f"{phase}.json").exists() else [
        out / f"{phase}_seed{s}" for s in cfg["seeds"]]
    seeds, checkpoints, data, meta = [], {}, {}, None
    for path in paths:
        info = json.loads(path.with_suffix(".json").read_text())
        seeds.extend(info.pop("seeds"))
        checkpoints.update(info.pop("checkpoint_sha256"))
        if meta is not None and info != meta:
            raise ValueError(f"inconsistent settings in {path}")
        meta = info
        with np.load(path.with_suffix(".npz")) as f:
            for k in f.files:
                data.setdefault(k, []).append(f[k])
    if (seeds != cfg["seeds"] or meta["config_sha256"] != config_hash
            or meta["tau"] != TAU or meta["cap"] != CAP or meta["phase"] != phase):
        raise ValueError(f"unexpected seeds, policy, or configuration in {phase}")
    arrays = {k: np.concatenate(v, axis=0) for k, v in data.items()}
    if any(len(v) != len(seeds) for v in arrays.values()):
        raise ValueError(f"incomplete {phase} arrays")
    return dict(meta, seeds=seeds, checkpoint_sha256=checkpoints), arrays


COMPARISONS = (("fixed5", "fixed32"), ("adaptive", "fixed32"), ("adaptive", "fixed5"))


def paired_changes(errors, reps=5000):
    """Resample paired seeds and whole geometries, using the LT0 random index order.

    The tail metric is the 95th percentile over geometries of seed-mean errors.
    It does not treat predictions by different seeds as independent cases.
    """
    rng = np.random.default_rng(0)
    ns, nc = errors["fixed32"].shape
    draws = [(rng.integers(0, ns, ns), rng.integers(0, nc, nc)) for _ in range(reps)]
    seeds, cases = (np.stack(ix) for ix in zip(*draws))
    stats = {}
    for p in POLICIES:
        values = np.asarray(errors[p], dtype=np.float64)
        sampled = values[seeds[:, :, None], cases[:, None, :]].mean(1)
        grouped = np.vstack([values.mean(0), sampled])
        stats[p] = {"mean": grouped.mean(1), "p95_case": np.percentile(grouped, 95, axis=1)}
    result = {p: {stat: float(values[0]) for stat, values in row.items()}
              for p, row in stats.items()}
    for a, b in COMPARISONS:
        changes = {}
        for key in stats[a]:
            ratio = stats[a][key] / stats[b][key] - 1
            lo, hi = np.percentile(ratio[1:], [2.5, 97.5])
            changes[key] = {"point": float(ratio[0]), "low": float(lo), "high": float(hi)}
        result[f"{a}_vs_{b}"] = changes
    return result


def decision(bounds, tolerance):
    if all(v["high"] <= tolerance for v in bounds.values()):
        return "within margin"
    if any(v["low"] > tolerance for v in bounds.values()):
        return "exceeds margin"
    return "inconclusive"


def summarize(out, cfg, config_hash):
    accuracy_info, errors = load_phase(out, "accuracy", cfg, config_hash)
    timing_info, latencies = load_phase(out, "timing", cfg, config_hash)
    for key in ("train_sha256", "checkpoint_sha256", "device", "policy_order"):
        if accuracy_info[key] != timing_info[key]:
            raise ValueError(f"accuracy and timing disagree on {key}")
    for level, digest in timing_info["fresh_sha256"].items():
        if digest != accuracy_info["fresh_sha256"][level]:
            raise ValueError(f"accuracy and timing inputs disagree on {level}")
    levels, latency = {}, {}
    for level, _, _ in contrast.levels(cfg):
        by_policy = {p: errors[f"{level}/{p}"] for p in POLICIES}
        if any(v.shape != (len(cfg["seeds"]), cfg["n_test"]) for v in by_policy.values()):
            raise ValueError(f"incomplete case arrays for {level}")
        row = paired_changes(by_policy)
        row["adaptive"].update(
            mean_steps=float(errors[f"{level}/steps"].mean()),
            mean_executed_steps_per_case=float(errors[f"{level}/batch_steps"].mean()),
            unsettled=int((~errors[f"{level}/settled"]).sum()),
            max_abs_trace_difference=float(errors[f"{level}/max_abs_trace_difference"].max()))
        levels[level] = row
    for level, batches in timing_info["batches"].items():
        latency[level] = {}
        for batch in batches:
            prefix = f"{level}/b{batch}"
            row = {}
            for p in POLICIES:
                ms = latencies[f"{prefix}/{p}"]
                row[p] = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
                          "n": int(ms.size), "median_ms_by_seed": np.median(ms, axis=1).tolist()}
            row["adaptive"]["mean_batch_steps"] = float(latencies[f"{prefix}/steps"].mean())
            for a, b in COMPARISONS:
                row[f"{a}_vs_{b}"] = {
                    "median_change": row[a]["median_ms"] / row[b]["median_ms"] - 1,
                    "speedup": row[b]["median_ms"] / row[a]["median_ms"]}
            latency[level][f"b{batch}"] = row
    decisions = {}
    for a in ("fixed5", "adaptive"):
        key = f"{a}_vs_fixed32"
        bounds = {name: d[key]["mean"] for name, d in levels.items()}
        decisions[a] = {
            "mean_accuracy": decision(bounds, cfg["early_exit_tolerance"]),
            "worst_upper_bound": max(v["high"] for v in bounds.values()),
            "levels_above_upper_margin": [n for n, v in bounds.items()
                                          if v["high"] > cfg["early_exit_tolerance"]],
            "all_timed_medians_lower": bool(latency) and all(
                row[key]["median_change"] < 0 for by_batch in latency.values()
                for row in by_batch.values())}
    summary = dict(
        levels=levels, latency=latency, decisions=decisions,
        margin=cfg["early_exit_tolerance"], bootstrap_replicates=5000,
        method="Paired 95% percentile intervals over seeds and cases. Changes are A/B - 1. "
               "p95_case is the 95th percentile over seed-mean case errors. Latencies pool "
               "all timed forwards, without bootstrap. Speedup is baseline median / candidate median.",
        accuracy_info=accuracy_info, timing_info=timing_info)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(decisions, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lt1.json"))
    for arg in ("data", "fresh", "checkpoints"):
        parser.add_argument(f"--{arg}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("accuracy", "timing", "both", "summarize"), default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(args.threads)
    if args.phase != "summarize":
        if not all([args.data, args.fresh, args.checkpoints]):
            parser.error("running a benchmark requires --data, --fresh and --checkpoints")
        args.output.mkdir(parents=True, exist_ok=True)
        for phase in (["accuracy", "timing"] if args.phase == "both" else [args.phase]):
            run_phase(args, cfg, phase)
    if args.phase == "summarize" or (args.phase == "both" and args.seed is None):
        summarize(args.output, cfg, sha256(args.config))


if __name__ == "__main__":
    main()
