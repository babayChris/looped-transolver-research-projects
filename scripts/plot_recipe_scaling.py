"""Draw matched dynamics and error curves from the archived trajectories and four-draw results."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analyze_recipe_scaling import BASE


PANELS = [("darcy8", "c4_g33", "Darcy · contrast 4"), ("darcy8", "c32_g33", "Darcy · contrast 32"),
          ("elasticity", "elasticity", "Elasticity"), ("pipe33", "pipe33", "Pipe flow · 33×33")]
STYLES = {
    "LF4": ("Fixed 4", "#BB4925", "--"),
    "LF4I": ("Fixed 4 + input", "#BB4925", "-"),
    "LF8I": ("Fixed 8 + input", "#8554A7", "-"),
    "LR": ("Random 1–8", "#007678", "--"),
    "LRI": ("Random 1–8 + input", "#007678", "-"),
}
DARK, GRAY = "#122D43", "#516577"


def draw(base):
    accuracy = json.loads((base / "accuracy.json").read_text())
    counts = np.array(accuracy["metadata"]["counts"])
    plt.rcParams.update({"text.color": DARK, "font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#BDCAD1",
                         "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY})
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 8.2), gridspec_kw={"height_ratios": [1, 1.3]})
    fig.subplots_adjust(left=.062, right=.977, top=.737, bottom=.158, wspace=.25, hspace=.59)
    fig.text(.027, .927, "Looped Transolver across training recipes and PDEs", fontsize=21, weight="bold")
    handles = [Line2D([], [], color=c, ls=s, label=n, lw=2.5) for n, c, s in STYLES.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.021, .903), frameon=False,
               ncol=5, fontsize=11.2, columnspacing=2.5, handlelength=3.)
    fig.text(.027, .805, "Relative hidden-state change × loop count", fontsize=12, weight="bold")
    fig.text(.345, .805, "Exact 1/k would give a flat line at 1.   ·   32 cases, slicing noise off", color=GRAY)
    fig.text(.027, .469, "Prediction error (relative L2)", fontsize=12, weight="bold")
    fig.text(.303, .469, "Lower is better.   ·   200 test cases, four noise draws, logarithmic scales", color=GRAY)
    for j, (group, level, title) in enumerate(PANELS):
        top, bot = axes[:, j]
        top.set_title(title, weight="bold", fontsize=11, pad=8)
        for ax, ticks in [(top,[32,64,128,256]), (bot,[1,2,4,8,16,32,64,128,256])]:
            ax.set_xscale("log", base=2)
            ax.set_xlim(ticks[0], ticks[-1])
            ax.set_xticks(ticks, ticks)
            ax.tick_params(which="both", length=0, pad=4, labelsize=9.5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E2E9EE", lw=.8)
        top.axhline(1, color="#708493", lw=1.15, ls=":")
        bot.set_yscale("log")
        bot.axvspan(1,8,color="#F0F5F8",zorder=-2)
        k = np.arange(32, 257)
        with np.load(base/group/"traces.npz") as tr:
            for arm, (_, color, style) in STYLES.items():
                key = f"{arm}/{level}"
                delta = tr[key][:, :, 31:, 2].mean(axis=(0, 1), dtype=float)
                y = np.array([accuracy["cells"][key]["error"][str(t)] for t in counts]) * 100
                kwargs = dict(color=color, lw=2.05, ls=style, solid_capstyle="round")
                top.plot(k, k*delta, **kwargs)
                bot.plot(counts, y, **kwargs)
        lo, hi = bot.get_ylim()
        ticks = np.array([.1, .2, .5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500])
        ticks = ticks[(ticks >= lo) & (ticks <= hi)]
        if len(ticks) > 6:
            ticks = ticks[::2]
        bot.set_yticks(ticks, [f"{n:g}%" for n in ticks])
        bot.set_yticks([], minor=True)
        bot.set_xlabel("Inference loops", labelpad=7)
    min_y = min(ax.get_ylim()[0] for ax in axes[0])
    max_y = max(ax.get_ylim()[1] for ax in axes[0])
    for ax in axes[0]:
        ax.set_ylim(min(min_y, .95), max_y)
    fig.text(.027, .043, "All curves average three training seeds.   + input means the embedding is added at each loop.   Shading ends at the largest training depth tested.",
             color=GRAY, fontsize=10)
    fig.savefig(base/"recipes.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw(BASE)
