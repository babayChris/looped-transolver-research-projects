#!/usr/bin/env python3
"""Recompute the proposed budget. Standard library only; launches no jobs."""

import argparse
import json
import math
from pathlib import Path


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return value


def interval(values, label):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{label} must contain [low, high]")
    low, high = [positive(v, label) for v in values]
    if low > high:
        raise ValueError(f"{label}: low exceeds high")
    return low, high


def calculate(config, rate=None):
    price = config["gpu_hour_usd"] if rate is None else rate
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise ValueError("rate must be numeric")
    if not math.isfinite(price) or price < 0:
        raise ValueError("rate must be finite and nonnegative")
    fractions = []
    for key in ("runtime_overhead_fraction", "contingency_fraction"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        fractions.append(value)
    overhead, contingency = fractions
    rows = []
    cumulative = [0.0, 0.0]
    for stage in config["stages"]:
        updates = None
        if "fixed_gpu_hours" in stage:
            raw = interval(stage["fixed_gpu_hours"], "fixed_gpu_hours")
        else:
            keys = ("configurations", "seeds", "epochs", "training_cases_budget",
                    "global_batch_size", "gpus_per_run")
            for key in keys:
                value = positive(stage[key], key)
                if int(value) != value:
                    raise ValueError(f"{key} must be an integer")
            updates = math.ceil(stage["training_cases_budget"] /
                                stage["global_batch_size"]) * stage["epochs"]
            count = stage["configurations"] * stage["seeds"]
            seconds = interval(stage["optimizer_update_seconds"], "update seconds")
            raw = [updates * count * stage["gpus_per_run"] * s / 3600 *
                   (1 + overhead) for s in seconds]
        hours = [h * (1 + contingency) for h in raw]
        cumulative = [a + b for a, b in zip(cumulative, hours)]
        rows.append({
            "id": stage["id"], "name": stage["name"],
            "updates_per_run": updates,
            "gpu_hours": hours,
            "compute_usd": [h * price for h in hours],
            "cumulative_gpu_hours": cumulative[:],
            "cumulative_compute_usd": [h * price for h in cumulative],
        })
    return {"gpu": config["gpu"], "gpu_hour_usd": price, "stages": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]
                        / "budgets" / "scenarios.json")
    parser.add_argument("--rate", type=float, help="USD per GPU-hour; no speed conversion")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable output")
    args = parser.parse_args()
    try:
        result = calculate(json.loads(args.config.read_text()), args.rate)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"{result['gpu']} | ${result['gpu_hour_usd']:.2f}/GPU-hour")
    print("Includes runtime overhead and contingency from the configuration.")
    print("\n| Stage | GPU-hours | Compute USD | Cumulative GPU-hours |")
    print("|---|---:|---:|---:|")
    for row in result["stages"]:
        hours, cost, total = (row[k] for k in
                              ("gpu_hours", "compute_usd", "cumulative_gpu_hours"))
        print(f"| {row['id']} | {hours[0]:.1f}–{hours[1]:.1f} | "
              f"${cost[0]:.0f}–${cost[1]:.0f} | {total[0]:.1f}–{total[1]:.1f} |")


if __name__ == "__main__":
    main()
