"""LT5: does the LT1 recipe carry over from Darcy to five standard benchmarks?

Protocol: docs/test-time-looping/protocol.md#lt5. Two arms per benchmark, three seeds each:
LT5-U8 (untied, 8 blocks) and LT5-LRI (one shared block, random 1 to 8 loops in training,
re-injection), trained with LT1's code path (lt1.train_and_save) at each benchmark's
published batch size and epoch count. One command per benchmark subset:

    python -m looped_transolver.lt5 --config configs/lt5.json --root RAW --cache DIR \
        --output DIR [--benchmarks darcy85,pipe] [--parallel N]

Each benchmark is cached once (benchmarks.prepare), then every arm-seed task trains in its
own process and writes <output>/<benchmark>/{checkpoints,records,flops,evals}. A finished
task's evals file marks it done, so rerunning the same command resumes. With
--analysis-only, the decision rule below runs on whatever is finished and writes
<output>/summary.json.

Decision rule, per benchmark, each judged by its paired hierarchical bootstrap interval:
- parity: LRI at 16 loops is within 2% of U8, i.e. the interval of mean(LRI16)/mean(U8) - 1
  lies below +0.02;
- loops help: 16 loops beat 4, i.e. the interval of 1 - mean(LRI16)/mean(LRI4) lies above 0.
Supported if both counts reach 3 of 5; contradicted if either is 1 or fewer; else inconclusive.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np
import torch

from . import benchmarks
from .lt0 import bootstrap, device_name
from .lt1 import collect, train_and_save, write_atomic
from .looping import build

SUBDIRS = ("checkpoints", "evals", "records", "flops")


def bench_config(cfg, name, cache):
    """The shared settings overlaid with one benchmark's batch size, epochs and channels."""
    inputs, outputs = benchmarks.channels(cache, name)
    out = {k: v for k, v in cfg.items() if k != "benchmarks"}
    out.update(cfg["benchmarks"][name], input_channels=inputs, output_channels=outputs, benchmark=name)
    return out


def run_task(name, arm, seed, cfg, cache, out, threads):
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, sets = benchmarks.load(cache, name)
    record, arrays = train_and_save(arm, seed, cfg, data, sets, out, device)
    test = arrays[f"on/test/{record['select_loops']}"].mean()
    return f"done {name} {arm} seed={seed}: val {record['best_val_relative_l2']:.4f} test {test:.4f}"


def block_parameters(model):
    """Parameters inside Transolver blocks only (embedding and head excluded)."""
    core = model.model if hasattr(model, "model") else model.core
    return sum(p.numel() for p in core.blocks.parameters())


def errors(run_dir, cfg):
    """on[arm][k] -> [seeds, cases] test errors (noise on), for arms with every seed done."""
    on, missing = {}, {}
    for arm in cfg["arms"]:
        paths = [run_dir / "evals" / f"{arm}_seed{s}.npz" for s in cfg["seeds"]]
        absent = [p.name for p in paths if not p.exists()]
        if absent:
            missing[arm] = absent
            continue
        files = [np.load(p) for p in paths]
        on[arm] = {int(k): np.stack([f[f"on/test/{k}"] for f in files]) for k in files[0]["on_counts"]}
    return on, missing


def analyze(output, cfg, cache):
    rule, per = cfg["decision"], {}
    for name in cfg["benchmarks"]:
        run_dir = output / name
        if not run_dir.exists():
            per[name] = {"status": "not run"}
            continue
        bcfg = bench_config(cfg, name, cache)
        on, missing = errors(run_dir, bcfg)
        row = {"missing_runs": missing,
               "mean_error": {a: {k: float(v.mean()) for k, v in by.items()} for a, by in on.items()},
               "published_untied": cfg.get("published_untied", {}).get(name)}
        models = {a: build(bcfg["arms"][a], 0, bcfg) for a in bcfg["arms"]}
        row["parameters"] = {a: {"total": m.unique_parameters(), "blocks": block_parameters(m)}
                             for a, m in models.items()}
        control, looped, k = rule["control"], rule["looped"], rule["loops"]
        if control in on and looped in on:
            gap = bootstrap(lambda d: d["l"].mean() / d["u"].mean() - 1, {"u": on[control][8], "l": on[looped][k]})
            gain = bootstrap(lambda d: 1 - d["b"].mean() / d["a"].mean(),
                             {"a": on[looped][rule["baseline_loops"]], "b": on[looped][k]})
            row.update(gap_to_untied=gap, gain_from_more_loops=gain,
                       parity=bool(gap["high"] < rule["parity_margin"]), loops_help=bool(gain["low"] > 0))
        else:
            row["status"] = "incomplete"
        per[name] = row
    judged = [r for r in per.values() if "parity" in r]
    counts = {"parity": sum(r["parity"] for r in judged), "loops_help": sum(r["loops_help"] for r in judged)}
    if len(judged) < len(cfg["benchmarks"]):
        decision = f"not evaluated: {len(judged)} of {len(cfg['benchmarks'])} benchmarks complete"
    elif min(counts.values()) >= rule["support_count"]:
        decision = "supported"
    elif min(counts.values()) <= rule["contradict_count"]:
        decision = "contradicted"
    else:
        decision = "inconclusive"
    summary = {"benchmarks": per, "counts": counts, "decision": decision}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="staged raw benchmarks (needed only to fill the cache)")
    parser.add_argument("--cache", type=Path, required=True, help="per-benchmark .npz cache")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "runs/lt5")))
    parser.add_argument("--benchmarks", help="comma-separated subset of the config's benchmarks (default: all)")
    parser.add_argument("--parallel", type=int, default=1, help="arm-seed tasks trained at once on the device")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads per task (default: cores / parallel)")
    parser.add_argument("--analysis-only", action="store_true", help="only run the decision analysis")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    names = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    unknown = [n for n in names if n not in cfg["benchmarks"]]
    if unknown:
        raise SystemExit(f"unknown benchmarks {unknown}")
    if args.analysis_only:
        print(json.dumps(analyze(args.output, cfg, args.cache)["counts"]), flush=True)
        return

    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    env = {"device": device_name(device), "torch": torch.__version__, "python": platform.python_version(),
           "host": platform.node(), "commit": commit, "parallel": args.parallel, "config": cfg}
    if Path("source_manifest.json").exists():  # written by workloads/test-time-looping/snapshot.sh
        env["source_manifest"] = json.loads(Path("source_manifest.json").read_text())
    tasks, configs = [], {}
    for name in names:
        out = args.output / name
        for sub in SUBDIRS:
            (out / sub).mkdir(parents=True, exist_ok=True)
        if not (args.cache / f"{name}.npz").exists() and args.root is None:
            raise SystemExit(f"{name} is not cached; pass --root to build it")
        manifest = benchmarks.prepare(name, args.root, args.cache, cfg["val_fraction"])
        write_atomic(out / "data_manifest.json", lambda p, m=manifest: p.write_text(json.dumps(m, indent=2)))
        write_atomic(out / "environment.json", lambda p: p.write_text(json.dumps(env, indent=2)))
        configs[name] = bench_config(cfg, name, args.cache)
        print(json.dumps({"benchmark": name, **manifest["shapes"]}), flush=True)
        order = cfg.get("launch_order", [])
        for arm in sorted(cfg["arms"], key=lambda a: order.index(a) if a in order else len(order)):
            tasks += [(name, arm, s) for s in cfg["seeds"] if not (out / "evals" / f"{arm}_seed{s}.npz").exists()]
    print(f"{len(tasks)} tasks to run, {args.parallel} at a time", flush=True)

    threads = args.threads or max(1, (os.cpu_count() or 1) // args.parallel)
    failures = []
    if args.parallel <= 1:
        for name, arm, seed in tasks:
            print(run_task(name, arm, seed, configs[name], args.cache, args.output / name, threads), flush=True)
            collect(args.output / name)
    else:
        context = multiprocessing.get_context("spawn")  # CUDA cannot be forked
        with ProcessPoolExecutor(args.parallel, mp_context=context) as pool:
            futures = {pool.submit(run_task, n, a, s, configs[n], args.cache, args.output / n, threads): (n, a, s)
                       for n, a, s in tasks}
            for future in as_completed(futures):
                name, arm, seed = futures[future]
                try:
                    print(future.result(), flush=True)
                except Exception:
                    failures.append(f"{name} {arm} seed={seed}")
                    print(f"FAILED {name} {arm} seed={seed}:\n{traceback.format_exc()}", flush=True)
                collect(args.output / name)
    for name in names:
        collect(args.output / name)
    if failures:
        raise SystemExit(f"{len(failures)} tasks failed: {failures}. Rerun the same command to retry them.")


if __name__ == "__main__":
    main()
