"""Secondary training diagnostics for a verified merge_sharing.py result.

Only reads the trainer's epoch logs and records. Each metric averages batches
equally, including a smaller last validation batch. No checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np


METRICS = ("train_loss", "val_loss_mse", "val_loss_l2re")
COLUMNS = ("train_mse", "val_mse", "val_relative_l2")
COLORS = {8: "#3158a7", 4: "#467c92", 2: "#007e71", 1: "#a04820"}
LINE = re.compile(r"Epoch (\d+) train loss: ([^,\s]+)"
                  r"(?:, val loss mse: ([^,\s]+), val loss l2re: ([^,\s]+))?")


def parse_log(text, epochs, val_iter, final):
    """Extract full-precision prints, ignoring the rounded tqdm status before each one."""
    rows = np.full((epochs, len(METRICS)), np.nan)
    count = 0
    for line in text.splitlines():
        _, marker, tail = line.partition("Epoch ")
        if not marker:
            continue
        match = LINE.fullmatch(marker + tail.rstrip())
        if not match or count >= epochs or int(match[1]) != count:
            raise ValueError(f"Expected one complete epoch sequence, failed at epoch {count}")
        validate = count % val_iter == 0 or count == epochs - 1
        if (match[3] is not None) != validate:
            raise ValueError(f"Wrong validation schedule at epoch {count}")
        values = [float(v) for v in match.groups()[1:] if v is not None]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError(f"Invalid metric at epoch {count}")
        rows[count, :len(values)] = values
        count += 1
    if count != epochs:
        raise ValueError(f"Incomplete training log, found {count} of {epochs} epochs")
    if not np.array_equal(rows[-1], [final[key] for key in METRICS]):
        raise ValueError("Last epoch disagrees with the trainer JSON")
    return rows


def checked(path, digests):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digests.get(path.name):
        raise ValueError(f"Digest differs from validated merge for {path}")
    return data.decode()


def collect(inputs, output):
    """Use the merger's recorded input checksums to bind each log to its seed and arm."""
    digests = json.loads((output / "results_sha256.json").read_text())
    merged = json.loads(checked(output / "design.json", digests))
    plan = merged["plan"]
    seeds = plan["seeds"]
    workers = {w["actual_worker_seed"]: w["results_sha256"] for w in merged["workers"]}
    if set(workers) != set(seeds) or len(inputs) != len(seeds):
        raise ValueError("Expected one worker folder per training seed")
    results = {}
    for folder in inputs:
        seed = json.loads((folder / "design.json").read_text())["actual_worker_seed"]
        if seed not in workers or seed in results:
            raise ValueError(f"Unexpected or duplicate training seed {seed}")
        checksums = workers[seed]
        checked(folder / "design.json", checksums)
        arms = []
        for k in plan["blocks"]:
            name = f"k{k}_s{seed}"
            record = json.loads(checked(output / f"{name}.json", digests))
            if record != json.loads(checked(folder / f"{name}.json", checksums)):
                raise ValueError(f"{name} differs from merged record")
            log = checked(folder / f"{name}.log", checksums)
            try:
                arms.append(parse_log(log, plan["epochs"], plan["val_iter"], record["trainer_log"]))
            except ValueError as exc:
                raise ValueError(f"{name} {exc}") from exc
        results[seed] = arms
    return plan, np.stack([results[s] for s in seeds], axis=1)


def write_csv(path, plan, curves):
    # One row per arm and zero-based epoch. Empty fields mean no validation call.
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        suffixes = ["mean"] + [f"seed_{s}" for s in plan["seeds"]]
        writer.writerow(["blocks", "epoch"] + [f"{m}_{s}" for m in COLUMNS for s in suffixes])
        for k, arm in zip(plan["blocks"], curves):
            for epoch, row in enumerate(arm.transpose(1, 2, 0)):
                values = np.column_stack([row.mean(1), row]).ravel()
                writer.writerow([k, epoch] + [v if np.isfinite(v) else "" for v in values])


def plot(path, plan, curves):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ink, muted = "#18374b", "#4b6477"
    epochs = plan["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.2))
    fig.subplots_adjust(left=.086, right=.966, bottom=.224, top=.695, wspace=.243)
    fig.text(.039, .914, "Learning curves for eight Transolver++ block calls",
             size=19, color=ink, weight="bold")
    fig.text(.039, .852, f'Native Elasticity  /  {epochs} epochs  /  {len(plan["seeds"])} '
             'training seeds  /  lower is better for both metrics', color=muted, size=12)
    for ax, metric, title in zip(axes, (0, 2), ("Training normalized MSE", "Validation relative L₂ error")):
        measured = np.flatnonzero(np.isfinite(curves[0, 0, :, metric]))
        values = curves[:, :, :, metric][:, :, measured] * (100 if metric == 2 else 1)
        for k, seeds in zip(plan["blocks"], values):
            color = COLORS[k]
            ax.fill_between(measured, seeds.min(0), seeds.max(0), color=color, alpha=.13, lw=0)
            ax.plot(measured, seeds.mean(0), lw=1.75, color=color, marker="o" if metric == 2 else None,
                    ms=2.8, label=f"{k} unique block" + ("s" if k != 1 else ""))
        if values.min() > 0 and values.max() / values.min() > 5:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            title += "   ·   log scale"
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda y, _, unit="%" if metric == 2 else "": f"{y:g}{unit}"))
        ax.set_title(title, loc="left", weight="bold", color=ink, pad=12, size=12)
        ax.set_xlabel("Epoch (zero-based)", labelpad=7, color=muted)
        if epochs == 500:
            ax.set_xticks([0, 100, 200, 300, 400, 499])
        ax.margins(x=.015, y=.08)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bfd0da")
        ax.tick_params(which="both", colors=muted, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee8ef", linewidth=.85)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.03, .79),
               ncol=4, labelcolor=ink, frameon=False, fontsize=11)
    fig.text(.039, .083, "Lines show the mean across seeds. Shading spans the seed range. "
             "Dots mark validation measurements.", color=muted, size=10.5)
    fig.text(.039, .039, "The trainer averages batches equally. Held-out test errors are "
             "reported separately for the final epoch.", color=muted, size=10.5)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_curves(inputs, output):
    plan, curves = collect(inputs, output)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        csv_path, png_path = Path(tmp) / "curves.csv", Path(tmp) / "curves.png"
        write_csv(csv_path, plan, curves)
        plot(png_path, plan, curves)
        for path in (csv_path, png_path):
            path.replace(output / path.name)
    print(f"Validated {curves.shape[0] * curves.shape[1]} logs of {plan['epochs']} epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Existing merged result folder")
    args = parser.parse_args()
    write_curves(args.inputs, args.output)
