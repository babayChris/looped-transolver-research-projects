"""Plot held-out depth results; requires matplotlib in the plotting environment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads((ROOT / "runs/darcy32-depth/heldout/summary.json").read_text())
    series = [
        ([1, 2, 4, 8], ["U1", "S1x2", "S1x4", "S1x8"], "#4b54a3", "Shared: 36,326 parameters"),
        ([1, 4, 8], ["U1", "U4", "U8"], "#b15e20", "Untied: 36,326 → 225,641 parameters"),
    ]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 5.1), layout="constrained")
    for xs, names, color, label in series:
        per_seed = np.array([summary["arms"][name]["per_seed"] for name in names])
        mean = per_seed.mean(axis=1)
        # Connected per-seed traces preserve the paired-seed comparison.
        for seed in range(per_seed.shape[1]):
            ax.plot(xs, per_seed[:, seed], color=color, alpha=0.25, linewidth=0.8)
        ax.plot(xs, mean, color=color, marker="o" if len(xs) == 4 else "s",
                markersize=6, linewidth=2.2, label=label)
        for x, y in zip(xs, mean):
            offset = (0, 9) if len(xs) == 4 else (0, -16)
            if x == 1 and len(xs) == 3:
                continue
            ax.annotate(f"{y:.4f}", (x, y), xytext=offset, textcoords="offset points",
                        ha="center", color=color, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlim(0.87, 9.2)
    ax.margins(y=0.2)
    ax.set_xlabel("Block applications per prediction")
    ax.set_ylabel("Mean per-case relative L2 error ↓")
    ax.set_title("Darcy32: held-out error versus execution depth", loc="left", pad=16)
    ax.grid(axis="y", color="#cccccc", linewidth=0.5, alpha=0.6)
    ax.legend(loc="best", frameon=False, fontsize=9)
    fig.supxlabel("Bold lines: mean of 3 training seeds · Faint lines: paired seed traces\n"
                  "384 training / 100 validation / 200 test cases · 40 epochs · Archive target units", fontsize=9)
    output = ROOT / "output/scaled-depth-results.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    (output.with_suffix(".plotting.json")).write_text(json.dumps(
        {"matplotlib": matplotlib.__version__, "numpy": np.__version__,
         "source": "runs/darcy32-depth/heldout/summary.json"}, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
