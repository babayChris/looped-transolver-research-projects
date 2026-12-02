"""Reproducible compact experiments. Run: python -m looped_transolver --help."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import generate, load_dataset, sha256
from .model import arm_shape, initialization_depth, make_arm

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "d5a23bc734a0ebac56384cf72049a26af9673452"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def code_identity():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", True
    files = sorted((ROOT / "looped_transolver").glob("*.py"))
    files += [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    return {"git_revision": revision, "dirty": dirty, "upstream_revision": UPSTREAM,
            "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in files if p.exists()}}


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available")
    if device.type not in {"cuda", "mps", "cpu"}:
        raise ValueError("Use cpu, mps, cuda, cuda:N or auto")
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@contextmanager
def evaluation_rng(seed, device):
    """Validation must not change the RNG stream used for training."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        torch.manual_seed(seed)
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)


@torch.no_grad()
def evaluate(model, loader, normalization, device, seeds):
    model.eval()
    mean, std = [normalization[key].to(device) for key in ("u_mean", "u_std")]
    draws = []
    for seed in seeds:
        errors = []
        with evaluation_rng(seed, device):
            for x, target in loader:
                x, target = x.to(device), target.to(device)
                prediction = model(x) * std + mean
                error = (prediction - target).flatten(1).norm(dim=1)
                error = error / target.flatten(1).norm(dim=1).clamp_min(1e-12)
                errors.extend(error.cpu().tolist())
        draws.append(errors)
    values = np.asarray(draws)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite evaluation error")
    return {"mean_relative_l2": float(values.mean()),
            "draw_means": values.mean(axis=1).tolist(),
            "per_case": values.mean(axis=0).tolist(),
            "per_draw_per_case": draws, "evaluation_seeds": list(seeds)}


@torch.no_grad()
def benchmark(model, x, device, repeats=15, warmup=3):
    model.eval()
    x = x[:1].to(device)
    with evaluation_rng(8128, device):
        for _ in range(warmup):
            model(x)
        synchronize(device)
        times = []
        for _ in range(repeats):
            synchronize(device)
            start = time.perf_counter()
            model(x)
            synchronize(device)
            times.append(time.perf_counter() - start)
    return {"batch_size": 1, "points": x.shape[1], "repeats": repeats, "warmup": warmup,
            "median_ms": float(np.median(times) * 1000),
            "p10_ms": float(np.quantile(times, 0.1) * 1000),
            "p90_ms": float(np.quantile(times, 0.9) * 1000),
            "scope": "one stochastic forward; excludes host-to-device transfer"}


def validate_config(config):
    expected = {"data", "output", "arms", "seeds", "epochs", "batch_size", "lr", "device",
                "threads", "eval_seeds", "stride", "validation_cases", "split_seed",
                "width", "heads", "slices", "mlp_ratio", "checkpointing"}
    optional = {"eval_every", "checkpoint_every", "protocol", "train_cases", "test_start", "test_cases"}
    if not expected <= set(config) or set(config) - expected - optional:
        raise ValueError(f"Invalid config keys: missing {expected - set(config)}, extra {set(config) - expected - optional}")
    for name in ("epochs", "batch_size", "threads", "stride", "validation_cases"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise ValueError("lr must be finite and positive")
    if not config["arms"]:
        raise ValueError("at least one arm is required")
    for arm in config["arms"]:
        arm_shape(arm)
    for key in ("eval_every", "checkpoint_every"):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    for name in ("seeds", "eval_seeds", "arms"):
        if not config[name] or len(set(config[name])) != len(config[name]):
            raise ValueError(f"{name} must be nonempty and unique")
    for name in ("seeds", "eval_seeds"):
        if any(type(seed) is not int or not 0 <= seed < 2**31 for seed in config[name]):
            raise ValueError(f"{name} must contain integers in [0, 2**31)")
    if type(config["checkpointing"]) is not bool:
        raise ValueError("checkpointing must be boolean")
    if "train_cases" in config and (type(config["train_cases"]) is not int or config["train_cases"] < 2):
        raise ValueError("train_cases must be an integer >=2")
    if "protocol" in config and not (ROOT / config["protocol"]).is_file():
        raise ValueError("protocol file does not exist")
    if "test_start" in config and (type(config["test_start"]) is not int or config["test_start"] < 0):
        raise ValueError("test_start must be a nonnegative integer")
    if "test_cases" in config and (type(config["test_cases"]) is not int or config["test_cases"] < 1):
        raise ValueError("test_cases must be a positive integer")


def train_arm(config, arm, seed, dataset, device, directory, identity, *, model=None):
    directory.mkdir(parents=True, exist_ok=False)
    reference_depth = None
    if model is None:
        model_kwargs = {key: config[key] for key in ("width", "heads", "slices", "mlp_ratio", "checkpointing")}
        reference_depth = initialization_depth(config["arms"])
        model = make_arm(arm, seed, reference_depth=reference_depth, **model_kwargs)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    generator = torch.Generator()
    train_loader = DataLoader(TensorDataset(*dataset["train"]), batch_size=config["batch_size"],
                              shuffle=True, generator=generator)
    val_loader = DataLoader(TensorDataset(*dataset["val"]), batch_size=config["batch_size"])
    # Exact number of optimizer updates, rather than upstream's batch-one loader assumption.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["lr"], total_steps=config["epochs"] * len(train_loader),
        final_div_factor=1000.0,
    )
    normalization = {key: value.to(device) for key, value in dataset["normalization"].items()}
    initial = evaluate(model, val_loader, normalization, device, config["eval_seeds"])
    best_error, best_epoch = float("inf"), None
    initial_state = io.BytesIO()
    torch.save(model.state_dict(), initial_state)
    manifest = {"arm": arm, "seed": seed, "configuration": config, "model": asdict(model.config),
                "initialization_reference_depth": reference_depth,
                "data": dataset["manifest"], "code": identity, "device": str(device),
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                "numpy": np.__version__, "platform": platform.platform()},
                "precision": "float32", "initial_validation": initial,
                "unique_trainable_parameters": model.unique_parameters(),
                "initial_state_dict_bytes": initial_state.tell()}
    write_json(directory / "manifest.json", manifest)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    update_times, training_seconds = [], 0.0
    wall_start = time.perf_counter()
    with (directory / "history.jsonl").open("x") as history:
        for epoch in range(config["epochs"]):
            # Match batch order and stochastic stream per epoch across arms.
            # U1 uses fewer draws, which is intentional and logged as a different compute arm.
            generator.manual_seed(100_000 + seed * 10_000 + epoch)
            torch.manual_seed(200_000 + seed * 10_000 + epoch)
            model.train()
            total_loss, examples = 0.0, 0
            synchronize(device)
            train_start = time.perf_counter()
            for x, target in train_loader:
                synchronize(device)
                step_start = time.perf_counter()
                x, target = x.to(device), target.to(device)
                normalized_target = (target - normalization["u_mean"]) / normalization["u_std"]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x)
                loss = torch.nn.functional.mse_loss(prediction, normalized_target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in {arm}, seed {seed}, epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                synchronize(device)
                update_times.append(time.perf_counter() - step_start)
                total_loss += float(loss.detach()) * len(x)
                examples += len(x)
            training_seconds += time.perf_counter() - train_start
            evaluate_now = (epoch == 0 or (epoch + 1) % config.get("eval_every", 1) == 0
                            or epoch + 1 == config["epochs"])
            validation = (evaluate(model, val_loader, normalization, device, config["eval_seeds"])
                          if evaluate_now else None)
            row = {"epoch": epoch + 1, "train_normalized_mse": total_loss / examples,
                   "val_relative_l2": validation["mean_relative_l2"] if validation else None,
                   "train_seconds_cumulative": training_seconds}
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            if validation and validation["mean_relative_l2"] < best_error:
                best_error, best_epoch = validation["mean_relative_l2"], epoch + 1
                # Weights only: optimizer storage is measured separately below.
                torch.save(model.state_dict(), directory / "best.pt")
                write_json(directory / "validation.json", validation)
            if (epoch + 1) % config.get("checkpoint_every", 1) == 0 or epoch + 1 == config["epochs"]:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                            "normalization": dataset["normalization"], "manifest": manifest},
                           directory / "last.pt")
            if validation and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == config["epochs"]):
                print(f"{arm} seed={seed} epoch={epoch + 1}/{config['epochs']} "
                      f"train_mse={row['train_normalized_mse']:.4f} "
                      f"val_l2={validation['mean_relative_l2']:.4f}", flush=True)
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=True))
    optimizer_bytes = sum(value.numel() * value.element_size() for state in optimizer.state.values()
                          for value in state.values() if isinstance(value, torch.Tensor))
    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None,
              "note": "CPU/MPS peak allocator memory unavailable; no memory-saving claim"}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    elif device.type == "mps":
        memory["current_allocated_bytes"] = torch.mps.current_allocated_memory()
    result = {"arm": arm, "seed": seed, "best_epoch": best_epoch,
              "validation_relative_l2": best_error,
              "initial_validation_relative_l2": initial["mean_relative_l2"],
              "unique_parameters": model.unique_parameters(),
              "checkpoint_bytes": (directory / "best.pt").stat().st_size,
              "optimizer_tensor_bytes": optimizer_bytes,
              "training_seconds": training_seconds,
              "wall_seconds": time.perf_counter() - wall_start,
              "optimizer_updates": len(update_times),
              "median_update_ms": float(np.median(update_times) * 1000),
              "latency": benchmark(model, dataset["val"][0], device), "memory": memory}
    write_json(directory / "result.json", result)
    return result


def run_suite(config_path):
    config = json.loads(Path(config_path).read_text())
    validate_config(config)
    # Configuration paths are relative to repository root, independent of caller cwd.
    data_path, output = [ROOT / config[key] for key in ("data", "output")]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment directory: {output}")
    torch.set_num_threads(config["threads"])
    device = choose_device(config["device"])
    dataset = load_dataset(data_path, validation_cases=config["validation_cases"],
                           split_seed=config["split_seed"], stride=config["stride"],
                           train_cases=config.get("train_cases"))
    # Validate model shapes before creating a run directory.
    make_arm(config["arms"][0], config["seeds"][0],
             reference_depth=initialization_depth(config["arms"]), **{key: config[key] for key in
             ("width", "heads", "slices", "mlp_ratio", "checkpointing")})
    output.mkdir(parents=True)
    identity = code_identity()
    write_json(output / "config.json", config)
    write_json(output / "data-manifest.json", dataset["manifest"])
    write_json(output / "code-identity.json", identity)
    if "protocol" in config:
        protocol = ROOT / config["protocol"]
        write_json(output / "registration.json", {"protocol": config["protocol"],
                   "protocol_sha256": sha256(protocol), "configuration_sha256": sha256(config_path)})
        (output / "protocol.md").write_text(protocol.read_text())
    # Copy executable source with the run, so a dirty working tree remains traceable.
    import shutil
    snapshot = output / "source"
    shutil.copytree(ROOT / "looped_transolver", snapshot / "looped_transolver",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(ROOT / name, snapshot / name)
    results = []
    # Alternate arm order between seeds to reduce drift from thermal/order effects.
    for index, seed in enumerate(config["seeds"]):
        order = config["arms"][index % len(config["arms"]):] + config["arms"][:index % len(config["arms"])]
        for arm in order:
            results.append(train_arm(config, arm, seed, dataset, device,
                                     output / f"{arm}-seed{seed}", identity))
            write_json(output / "results.json", results)
    analyze(output)


def paired_bootstrap(control, intervention, repetitions=5000):
    """Hierarchical paired bootstrap over training seeds and independent cases.

    Evaluation draws are averaged first. This does not create extra independent
    training seeds, and the interval is exploratory with only three seeds.
    """
    a, b = np.asarray(control), np.asarray(intervention)
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 1:
        raise ValueError("paired seed-by-case arrays of identical nonempty shape required")
    rng = np.random.default_rng(20261130)
    changes = []
    for _ in range(repetitions):
        seeds = rng.integers(a.shape[0], size=a.shape[0])
        cases = rng.integers(a.shape[1], size=a.shape[1])
        control_mean = a[seeds][:, cases].mean()
        changes.append(1 - b[seeds][:, cases].mean() / control_mean)
    return {"relative_improvement": float(1 - b.mean() / a.mean()),
            "exploratory_95_interval": np.quantile(changes, [0.025, 0.975]).tolist(),
            "replicates": repetitions, "independent_training_seeds": len(a),
            "note": "validation-selected checkpoints; exploratory, not confirmatory inference"}


def analyze(output):
    output = Path(output)
    results = json.loads((output / "results.json").read_text())
    arms = sorted({row["arm"] for row in results})
    grouped = {arm: sorted([row for row in results if row["arm"] == arm], key=lambda r: r["seed"])
               for arm in arms}
    summary = {"scope": "Exploratory validation screen; no test cases evaluated", "arms": {},
               "infrastructure_exclusions": 0, "comparisons": {}}
    for arm, rows in grouped.items():
        summary["arms"][arm] = {
            "seeds": [r["seed"] for r in rows], "unique_parameters": rows[0]["unique_parameters"],
            "mean_validation_relative_l2": float(np.mean([r["validation_relative_l2"] for r in rows])),
            "per_seed_validation_relative_l2": [r["validation_relative_l2"] for r in rows],
            "mean_training_seconds": float(np.mean([r["training_seconds"] for r in rows])),
            "mean_checkpoint_bytes": float(np.mean([r["checkpoint_bytes"] for r in rows])),
            "mean_optimizer_tensor_bytes": float(np.mean([r["optimizer_tensor_bytes"] for r in rows])),
            "median_inference_ms": float(np.median([r["latency"]["median_ms"] for r in rows])),
        }
    if "U4" in grouped:
        control_seeds = [r["seed"] for r in grouped["U4"]]
        control = [json.loads((output / f"U4-seed{s}" / "validation.json").read_text())["per_case"]
                   for s in control_seeds]
        for arm in arms:
            if arm == "U4":
                continue
            if [r["seed"] for r in grouped[arm]] != control_seeds:
                raise ValueError("Arms must have identical paired seeds")
            values = [json.loads((output / f"{arm}-seed{s}" / "validation.json").read_text())["per_case"]
                      for s in control_seeds]
            comparison = paired_bootstrap(control, values)
            comparison["parameter_reduction"] = 1 - summary["arms"][arm]["unique_parameters"] / summary["arms"]["U4"]["unique_parameters"]
            summary["comparisons"][f"{arm}_vs_U4"] = comparison
    if "U1" in grouped and "S1x4" in grouped:
        if [r["seed"] for r in grouped["U1"]] != [r["seed"] for r in grouped["S1x4"]]:
            raise ValueError("Arms must have identical paired seeds")
        cases = {arm: [json.loads((output / f"{arm}-seed{r['seed']}" / "validation.json").read_text())["per_case"]
                       for r in grouped[arm]] for arm in ("U1", "S1x4")}
        summary["comparisons"]["S1x4_vs_U1"] = paired_bootstrap(cases["U1"], cases["S1x4"])
    # Prespecified matched-depth and fixed-parameter depth comparisons for larger suites.
    pairs = [(arm, f"U{arm_shape(arm)[1]}") for arm in arms if arm.startswith("S")]
    pairs += [(arm, "U1") for arm in arms if arm.startswith("S1x")]
    pairs += [("S1x8", "S1x4"), ("S1x4", "S1x2"), ("S1x2", "U1")]
    for intervention, control in pairs:
        name = f"{intervention}_vs_{control}"
        if intervention not in grouped or control not in grouped or name in summary["comparisons"]:
            continue
        seeds = [r["seed"] for r in grouped[control]]
        if seeds != [r["seed"] for r in grouped[intervention]]:
            raise ValueError("Arms must have identical paired seeds")
        cases = {arm: [json.loads((output / f"{arm}-seed{s}" / "validation.json").read_text())["per_case"]
                       for s in seeds] for arm in (intervention, control)}
        comparison = paired_bootstrap(cases[control], cases[intervention])
        comparison["parameter_reduction"] = 1 - summary["arms"][intervention]["unique_parameters"] / summary["arms"][control]["unique_parameters"]
        summary["comparisons"][name] = comparison
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("generate", help="Generate a small Darcy dataset with a checked PDE solve")
    data.add_argument("--output", required=True, type=Path)
    for name, default in (("seed", 20261130), ("grid", 17), ("train", 64), ("val", 16), ("test", 16)):
        data.add_argument(f"--{name}", type=int, default=default)
    suite = commands.add_parser("run", help="Run exactly the declared training suite")
    suite.add_argument("--config", type=Path, required=True)
    analysis = commands.add_parser("analyze", help="Recompute paired validation comparisons")
    analysis.add_argument("--run", type=Path, required=True)
    count = commands.add_parser("count", help="Count instantiated unique parameters")
    count.add_argument("--seed", type=int, default=0)
    count.add_argument("--arms", nargs="+", default=["U4", "S1x4", "U1"])
    args = parser.parse_args()
    if args.command == "generate":
        print(json.dumps(generate(args.output, seed=args.seed, grid=args.grid, train=args.train,
                                  val=args.val, test=args.test), indent=2))
    elif args.command == "run":
        run_suite(args.config)
    elif args.command == "analyze":
        analyze(args.run)
    else:
        for arm in args.arms:
            model = make_arm(arm, args.seed, reference_depth=initialization_depth(args.arms))
            print(json.dumps({"arm": arm, "unique_parameters": model.unique_parameters(),
                              "evaluations": model.config.evaluations}))
