"""Rebuild the allocation report figures from local analysis summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "output/test-time-looping/allocation"
BLUE, TEAL, ORANGE, GRAY, INK = "#305dac", "#007e71", "#b94a16", "#758193", "#162d40"
NAMES = {"ouro": "Ouro-1.4B", "huginn": "Huginn-0125",
         "qwen17": "Qwen3-1.7B", "qwen4": "Qwen3-4B"}
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#bbcad4",
                     "ytick.color": INK, "xtick.color": INK, "axes.titlecolor": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.axisbelow": True, "ytick.major.size": 0, "xtick.major.size": 3,
                     "grid.color": "#dbe4e8", "grid.linewidth": .8})


def save(fig, base, name, title, subtitle, footer):
    fig.text(.025, .95, title, fontsize=18, weight="bold", va="top")
    fig.text(.025, .878, subtitle, fontsize=11, va="top")
    fig.text(.025, .032, footer, fontsize=9.5, color="#435669", va="bottom")
    fig.savefig(base / f"{name}.png", dpi=170, facecolor="white")
    plt.close(fig)


def darcy(base):
    rows = json.loads((base / "darcy-baselines/summary.json").read_text())["rows"]
    lookup = {(r["dataset"], r["arm"], r["steps"]): r for r in rows}
    models = [("LF8I", 8, "Looped Transolver  ×8"), ("U8", 8, "Untied Transolver  ×8"),
              ("FNO", 0, "FNO"), ("IRNO", 6, "IRNO  ×6"),
              ("DEQ", 5, "FNO-DEQ  ×5"), ("DEQ", 65, "FNO-DEQ  ×65")]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 5.9), sharey=True)
    fig.subplots_adjust(top=.735, bottom=.19, left=.196, right=.968, wspace=.15)
    colors = [BLUE, GRAY, GRAY, GRAY, TEAL, TEAL]
    for j, (ax, field, title) in enumerate(zip(
            axs, ["c4_g33", "c32_g33", "flops"],
            ["Contrast 4", "Contrast 32", "Forward compute"])):
        entries = [lookup[field if j < 2 else "c4_g33", name, k] for name, k, _ in models]
        values = [100*r["error"] if j < 2 else r["flops"]/1e9 for r in entries]
        y = np.arange(len(values))[::-1]
        ax.barh(y, values, color=colors, height=.55)
        for pos, v in zip(y, values):
            label = f"{v:.2f}%" if j < 2 else f"{v:.3f}"
            ax.text(v+.023*max(values), pos, label, va="center", size=10)
        ax.set_yticks(y, [m[2] for m in models])
        ax.set_title(title, pad=10)
        ax.grid(axis="x")
        ax.set_xlim(0, max(values)*1.32)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel("Mean relative L2 error (%)" if j < 2 else "Estimated GFLOPs per case", labelpad=6)
    save(fig, base, "darcy", "Fourier solvers lead on both Darcy contrasts",
         "Same 200 fresh geometries at each contrast and three training seeds. Lower is better on all axes.",
         "FNO is the frozen base of IRNO. The 65-step FNO-DEQ fits under the eight-loop FLOP budget. The five-step solver already reaches similar error.")


def language(base):
    result = json.loads((base / "comparison/summary.json").read_text())
    lookup = {(r["pair"], r["task"], r["setting"]): r for r in result["scores"]}
    fig, axs = plt.subplots(2, 3, figsize=(13.8, 8.3), sharey=True)
    fig.subplots_adjust(top=.77, bottom=.16, left=.089, right=.969, wspace=.12, hspace=.38)
    depths = ["4", "8", "12", "16", "32"]
    x = np.arange(len(depths))
    for i, (name, pair) in enumerate(result["method"]["pairs"].items()):
        for j, task in enumerate(("addition", "relations", "pooled")):
            ax = axs[i, j]
            rows = [lookup[name, task, d] for d in depths]
            ax.grid(axis="y")
            ax.axhline(.25, ls=":", color=GRAY, lw=1.5, label="Chance")
            for key, color, style, label in [("once", TEAL, "-", "one pass"),
                                             ("rotated", ORANGE, "--", "four orders")]:
                ref = lookup[name, task, f"{pair}_{key}"]
                ax.axhline(ref["accuracy"], ls=style, color=color, lw=1.9, label=f"Qwen3  ·  {label}")
            ax.fill_between(x, [r["accuracy_low"] for r in rows],
                            [r["accuracy_high"] for r in rows], color=BLUE, alpha=.12, lw=0)
            ax.plot(x, [r["accuracy"] for r in rows], color=BLUE, marker="o", lw=2.5,
                    label="Looped checkpoint")
            ax.set_xticks(x, depths)
            ax.set_xlim(-.15, 4.15)
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            if j == 0:
                ax.set_ylabel(f"{NAMES[name]}\nvs {NAMES[pair]}", weight="bold", labelpad=14)
            if i == 0:
                ax.set_title(["Addition", "Following arrows", "Both tasks"][j], pad=10)
            if i == 1:
                ax.set_xlabel("Recurrent steps")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(.5, .846),
               ncol=4, frameon=False, fontsize=10)
    save(fig, base, "language", "Answer accuracy by checkpoint and depth",
         "512 balanced four-choice prompts per model. The blue band shows pointwise 95% bootstrap intervals for the looped checkpoint.",
         "Horizontal lines show Qwen3 Base on the same prompts. Four orders average probabilities after rotating the options. Depths are categorical and compute differs.")


def policies(base):
    pde = json.loads((base / "pde/summary.json").read_text())["depths"]["8"]["noise_off"]["pooled"]
    lm = json.loads((base / "language/summary.json").read_text())["models"]
    settings = [("Transolver  ·  three PDEs", pde)] + [(NAMES[k], lm[k]["states"]["8"]["pooled"])
                                                      for k in ["ouro", "huginn"]]
    keys = ["stop", "random", "current", "slopes", "entropy", "fixed", "double", "oracle"]
    labels = ["Stop at 8", "Random half", "Latest update", "Update + slopes",
              "Answer entropy", "Fixed 12", "Continue all to 16", "Oracle half"]
    colors = [BLUE, GRAY, GRAY, ORANGE, GRAY, BLUE, BLUE, TEAL]
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 6.25), sharey=True)
    fig.subplots_adjust(top=.725, bottom=.185, left=.155, right=.969, wspace=.195)
    for j, (ax, (title, group)) in enumerate(zip(axs, settings)):
        y = np.arange(len(keys))[::-1]
        ax.grid(axis="x")
        ax.axvline(group["loss"]["stop"]["point"], color=BLUE, alpha=.42, ls="--", lw=1.4)
        for step, key, color in zip(y, keys, colors):
            if key not in group["loss"]:
                ax.text(.52, step, "No answer options", ha="center", va="center", color=GRAY,
                        transform=ax.get_yaxis_transform(), size=10)
                continue
            r = group["loss"][key]
            ax.hlines(step, r["low"], r["high"], color=color, lw=2.1)
            ax.scatter(r["point"], step, color=color, edgecolor="white", s=85, zorder=3)
        ax.set_yticks(y, labels)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Relative to stopping at 8" if not j else "Answer loss (nats)", labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=.09, y=.10)
    save(fig, base, "policies", "Who should receive eight more loops?",
         "Lower loss is better. Half-allocation policies and fixed 12 spend the same mean loop budget. The dashed reference stops everyone at eight.",
         "Points show pooled means with 95% bootstrap intervals. The oracle sees true gains. Decisions use paired differences, which have separate intervals in the report.")


def dynamics(base):
    curves = []
    for task in ("darcy8", "elasticity", "pipe33"):
        with np.load(base.parent / "recipe-scaling" / task / "traces.npz") as archive:
            curves.extend(x[:, :, 16:32, 2].reshape(-1, 16) for x in archive.values())
    all_data = {"Transolver": np.concatenate(curves)}
    for folder in ("ouro", "huginn"):
        with np.load(base / folder / "traces.npz") as z:
            all_data[NAMES[folder]] = z["states"][:, 16:32, 2]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.9), sharey=True)
    fig.subplots_adjust(top=.712, bottom=.19, left=.084, right=.964, wspace=.15)
    t = np.arange(17, 33)
    log_t = np.log(t) - np.log(t).mean()
    for j, ((name, values), ax, color) in enumerate(zip(all_data.items(), axs, (BLUE, ORANGE, TEAL))):
        d = np.maximum(values.astype(float), 1e-12)
        beta = -np.log(d) @ log_t / (log_t @ log_t)
        lower, median, upper = np.percentile(d/d[:, :1], [25, 50, 75], axis=0)
        ax.set_title(f"{name}    β = {np.median(beta):.2f}", pad=12)
        ax.grid(axis="y")
        ax.axhline(1, color=GRAY, lw=1.3, ls="--")
        ax.fill_between(t, lower, upper, alpha=.15, color=color, lw=0)
        ax.plot(t, median, color=color, lw=2.3, marker="o", ms=4.0)
        ax.set_xticks([17, 20, 24, 28, 32])
        ax.set_xlabel("Recurrent step", labelpad=6)
        if j == 0:
            ax.set_ylabel("Relative update / value at step 17", labelpad=9)
    save(fig, base, "dynamics", "Late updates follow different paths",
         "Each curve tracks the median relative update after rescaling each trajectory to one at step 17. Shading covers the middle half of trajectories.",
         "β is the median negative log–log slope of update size relative to state size over steps 17–32. A positive value means decay. No late step enters the allocation rule.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--darcy-only", action="store_true")
    args = parser.parse_args()
    darcy(BASE)
    if not args.darcy_only:
        dynamics(BASE)
        policies(BASE)
        language(BASE)
