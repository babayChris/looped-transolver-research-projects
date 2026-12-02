"""Plot fresh-test accuracy against parameter count for the completed width sweep."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads((ROOT / "runs/darcy32-parameters/summary.json").read_text())
    widths = sorted(summary["all_widths"], key=int)
    styles = [("U1", "#28689a", "o", "Shallow: one application"),
              ("S1x4", "#7452a1", "D", "Shared: four applications"),
              ("U4", "#ae6527", "s", "Untied: four applications")]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5, 5.4), layout="constrained")
    for arm, color, marker, label in styles:
        items = [summary["all_widths"][width][arm] for width in widths]
        params = [item["unique_parameters"] for item in items]
        per_seed = np.asarray([item["per_seed"] for item in items])
        for seed in range(per_seed.shape[1]):
            ax.plot(params, per_seed[:, seed], color=color, alpha=0.18, linewidth=0.8)
        ax.plot(params, per_seed.mean(axis=1), color=color, marker=marker, markersize=5,
                linewidth=2, label=label)
        if arm == "S1x4":
            for width, x, y in zip(widths, params, per_seed.mean(axis=1)):
                ax.annotate(f"w{width}", (x, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", color=color, fontsize=8)
    baseline = summary["all_widths"][str(summary["baseline_width"])]["S1x4"]["mean_test_relative_l2"]
    ax.axhline(baseline * (1 + summary["tolerance"]), color="#666666", linestyle="--",
               linewidth=1, label="2% degradation limit vs shared width 64")
    selected = summary["selected"]["S1x4"]
    ax.scatter(selected["unique_parameters"], selected["mean_test_relative_l2"], marker="*",
               s=150, color="#7452a1", edgecolors="#303030", linewidths=0.7, zorder=5,
               label="Shared candidate selected on validation")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"))
    ax.margins(x=0.1, y=0.2)
    ax.set_xlabel("Unique trainable parameters (log scale)")
    ax.set_ylabel("Fresh-test mean per-case relative L2 error ↓")
    ax.set_title("Darcy32: how far can parameters shrink?", loc="left", pad=14)
    ax.grid(axis="y", alpha=0.35, linewidth=0.5)
    ax.legend(frameon=False, loc="best", fontsize=8)
    fig.supxlabel(f"Widths {', '.join(widths)} · 3 training seeds · Fixed 40 epochs per model\n"
                  "200 fresh test cases (indices 200–399) · Faint lines: seed traces · Archive target units\n"
                  "Trainable counts exclude fixed per-point normalization, retained in every model", fontsize=9)
    output = ROOT / "output/parameter-reduction-results.png"
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    output.with_suffix(".plotting.json").write_text(json.dumps(
        {"matplotlib": matplotlib.__version__, "numpy": np.__version__,
         "source": "runs/darcy32-parameters/summary.json"}, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
