"""Analyze held-out errors from the sharing-only intervention."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/test-time-looping/sharing"
MARGIN = .02


def paired_draws(errors, reps, seed):
    """Cross pairs of training seeds and geometries, keeping draws together."""
    if (errors.ndim != 4 or not np.all(np.isfinite(errors)) or np.any(errors <= 0)
            or not all(errors.shape)):
        raise ValueError("Need positive finite arm × seed × draw × geometry errors")
    average = np.mean(errors, axis=2, dtype=np.float64)
    arms, seeds, n = average.shape
    rng = np.random.default_rng(seed)
    seed_counts = rng.multinomial(seeds, np.full(seeds, 1/seeds), size=reps)
    case_counts = rng.multinomial(n, np.full(n, 1/n), size=reps)
    weights = seed_counts[:, :, None]*case_counts[:, None, :]
    distribution = (weights.reshape(reps, -1) @ average.reshape(arms, -1).T)/(n*seeds)
    return np.vstack([average.mean((1, 2)), distribution])


def limits(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def summarize(errors, plan, records):
    blocks = plan["blocks"]
    if blocks != [8, 4, 2, 1]:
        raise ValueError("Arm order changed")
    expected = (len(blocks), len(plan["seeds"]), len(plan["draws"]),
                plan["splits"]["test"][1]-plan["splits"]["test"][0])
    if errors.shape != expected:
        raise ValueError(f"Missing cases or replicates: {errors.shape} vs {expected}")
    for s in plan["seeds"]:
        for field in ("permutation_sha256", "updates", "expanded", "final_rng_sha256"):
            if len({records[k, s][field] for k in blocks}) != 1:
                raise ValueError(f"Matching failed: {field} for {s}")
    samples = paired_draws(errors, plan["bootstrap"]["replicates"], plan["bootstrap"]["seed"])
    rows = []
    for j, k in enumerate(blocks):
        recs = [records[k, s] for s in plan["seeds"]]
        for field in ("unique", "expanded", "condition_embedding", "active_parameters"):
            if len({r[field] for r in recs}) != 1:
                raise ValueError(f"Parameter counts differ across seeds for k={k}")
        if any(r["sequence"] != [i % k for i in range(8)] for r in recs):
            raise ValueError("Unexpected sharing pattern")
        r = recs[0]
        if r["active_parameters"] + r["condition_embedding"] != r["unique"]:
            raise ValueError("Unexpected unused parameters")
        if j == 0 and r["expanded"] != r["unique"]:
            raise ValueError("Control already tied")
        loss, lo, hi = limits(samples[:, j])
        change, l, h = limits(samples[:, j]/samples[:, 0]-1)
        outcome = "reference" if j == 0 else (
            "retained" if h <= MARGIN else "exceeds margin" if l > MARGIN else "inconclusive")
        diffs = samples[:, j]-samples[:, 0]
        delta, dl, dh = limits(diffs)
        by_seed = np.mean(errors[j], axis=(1, 2), dtype=float)
        row = dict(blocks=k, pattern="".join("ABCDEFGH"[i % k] for i in range(8)),
                   expanded=r["expanded"], unique=r["unique"], active=r["active_parameters"],
                   reduction=1-r["unique"]/r["expanded"], error=loss, low=lo, high=hi,
                   relative_change=change, change_low=l, change_high=h, outcome=outcome,
                   difference=delta, difference_low=dl, difference_high=dh,
                   mean_seconds_per_fit=float(np.mean([x["seconds"] for x in recs])),
                   **{f"error_seed_{s}": val for s, val in zip(plan["seeds"], by_seed.tolist())})
        rows.append(row)
    return rows


def plot(rows, dest, plan):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    ink, muted = "#18374b", "#4b6477"
    colors = ["#3158a7", "#467c92", "#007e71", "#a04820"]
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.edgecolor":"#bfd0da",
                         "axes.axisbelow":True, "font.size":11, "text.color":ink,
                         "xtick.color":muted, "ytick.color":ink, "ytick.major.size":0})
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12.4, 5.65))
    fig.subplots_adjust(top=.71, bottom=.205, left=.19, right=.96, wspace=.2)
    pos = np.arange(4)[::-1]
    left.barh(pos, [r["unique"] for r in rows], color=colors, height=.46)
    for y, row, color in zip(pos, rows, colors):
        left.text(row["unique"]+10000, y, f'{row["unique"]:,}', va='center', size=10)
        right.hlines(y, 100*row["low"], 100*row["high"], color=color, lw=2.4)
        right.scatter(100*row["error"], y, s=95, c=color, edgecolor="white", zorder=3)
        for dy, seed in zip(np.linspace(-.22, -.1, len(plan["seeds"])), plan["seeds"]):
            right.scatter(100*row[f"error_seed_{seed}"], y+dy, s=12, c=muted, alpha=.66)
    left.set_xlim(0, rows[0]["expanded"]*1.36)
    left.set_yticks(pos, [row["pattern"] for row in rows], fontfamily="monospace", fontsize=14)
    left.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    right.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    for ax, title in zip((left, right), ("Unique parameters", "Mean relative L2 error")):
        ax.grid(axis="x", color="#dee8ef")
        ax.set_title(title, loc="left", color=ink, pad=12, weight="bold")
    right.axvline(rows[0]["error"]*100, color=colors[0], alpha=.52, ls="--")
    right.margins(x=.11)
    fig.text(.036,.91,"Transolver++ with eight block calls", weight="bold", fontsize=19)
    fig.text(.036,.842,f'Native Elasticity  /  {plan["epochs"]} epochs  /  {len(plan["seeds"])} training seeds  /  '
             'same model and trainer across all arms', fontsize=12)
    fig.text(.036,.090,"Each letter represents a block. Repeated letters share all block parameters. The prediction head runs once.", color=muted)
    fig.text(.036,.044,"Large dots show means with 95% paired bootstrap intervals. Small dots show seeds. The dashed line marks the untied mean.", color=muted)
    fig.savefig(dest / "sharing.png", dpi=170)
    plt.close(fig)


def analyze(dest):
    data = json.loads((dest / "design.json").read_text())
    plan = data["plan"]
    with np.load(dest / "errors.npz") as z:
        for k in ("blocks","seeds","draws"):
            if not np.array_equal(z[k], plan[k]):
                raise ValueError(f"Wrong {k} labels")
        if not np.array_equal(z["cases"], np.arange(*plan["splits"]["test"])):
            raise ValueError("Wrong native test IDs")
        errors = z["errors"].astype(np.float64)
    records = {}
    for k in plan["blocks"]:
        for s in plan["seeds"]:
            rec = json.loads((dest / f"k{k}_s{s}.json").read_text())
            if rec["seed"] != s or rec["blocks"] != k:
                raise ValueError("Mislabeled run")
            records[k,s] = rec
    rows = summarize(errors, plan, records)
    with (dest / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    result = dict(rows=rows, errors_sha256=hashlib.sha256((dest / "errors.npz").read_bytes()).hexdigest(),
                  train_seconds=sum(r["seconds"] for r in records.values()), margin=MARGIN,
                  primary="k=2 versus k=8. Primary outcome is the final-epoch mean of per-case relative L2.",
                  units="Fractions. Relative change = candidate error / untied error - 1. Smaller is better.",
                  uncertainty="Paired 95% bootstrap percentiles. Independently resample seeds and meshes "
                              "and take their Cartesian product across all arms. Average four draws per mesh first.")
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(rows, dest, plan)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=BASE / "elasticity500")
    args = parser.parse_args()
    for item in analyze(args.path)["rows"]:
        print(item["pattern"], item["unique"], item["error"], item["relative_change"], item["outcome"])
