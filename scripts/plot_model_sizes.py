"""Render the five-width comparison as a figure and a self-contained browser table."""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
STYLES = [
    ("U1", "Shallow · 1 call", "#216686", "o"),
    ("S1x4", "Shared · 4 calls", "#823b76", "D"),
    ("U4", "Untied · 4 calls", "#ba591b", "s"),
]


def main():
    study = json.loads((OUT / "darcy32-parameters/five-widths.json").read_text())
    data = study["widths"]
    widths = sorted(data, key=int)
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#909aa1", "text.color": "#192c36"})
    fig, (ax, ci) = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.085, right=.976, bottom=.22, top=.74, wspace=.38)
    fig.text(.05, .93, "Model size and Darcy flow prediction error", fontsize=22, weight="bold")
    fig.text(.05, .865, f"{study['training_trials']} training runs   /   {len(widths)} hidden widths   /   200 shared test cases", color="#51656f")
    ax.set_title("Error at each model size", loc="left", weight="bold", pad=14)
    for arm, label, color, marker in STYLES:
        rows = [data[w][arm] for w in widths]
        ax.plot([r["parameters"] for r in rows], [r["mean_error"] for r in rows],
                label=label, color=color, marker=marker, linewidth=2.2, markersize=6)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([400, 1000, 3000, 10000, 30000, 100000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: str(int(v)) if v < 1000 else f"{v/1000:g}k"))
    ax.yaxis.set_major_locator(MultipleLocator(.005))
    ax.set_xlabel("Trainable parameters · logarithmic scale", labelpad=8)
    ax.set_ylabel("Mean relative L2 error · lower is better")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ci.set_title("Accuracy retention with sharing", loc="left", weight="bold", pad=14)
    smaller = [w for w in reversed(widths) if w != "64"]
    ci.axvline(2, color="#a43a3e", ls="--", lw=1.5)
    ci.axvline(0, color="#a7b2b7", lw=.9)
    for y, w in enumerate(smaller):
        row = data[w]["S1x4"]
        comp = row["vs_w64"]
        value = 100 * comp["relative_degradation"]
        lo, hi = [100 * v for v in comp["exploratory_95_interval"]]
        ci.errorbar(value, y, xerr=[[value-lo], [hi-value]], fmt="D", capsize=4, color="#823b76")
    ci.set_yticks(range(len(smaller)), [f'{data[w]["S1x4"]["parameters"]:,} params' for w in smaller])
    ci.set_ylim(len(smaller)-.5, -.5)
    ci.set_xlabel("Error increase vs shared 36,326-param model", labelpad=8)
    ci.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ci.axvspan(ci.get_xlim()[0], 2, color="#e9f3ec", zorder=-2)
    ci.text(2, 1.005, "  2% limit", ha="left", va="bottom", color="#a43a3e",
            transform=ci.get_xaxis_transform(), fontsize=9)
    fig.text(.05, .081, "Points average three training seeds. Bars show paired 95% bootstrap intervals across seeds and cases.", fontsize=10)
    fig.text(.05, .043, "Retention requires the entire interval to fall at or below 2%. Every model also uses 16 KiB of fixed normalization data.", fontsize=10)
    fig.savefig(OUT / "model-size-performance.png", dpi=180)
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    svg = buf.getvalue()
    (OUT / "model-size-performance.svg").write_text(svg)
    table = []
    for w in widths:
        cells = []
        for arm, *_ in STYLES:
            row = data[w][arm]
            cells.extend([f'{row["parameters"]:,}', f'{row["mean_error"]:.5f}'])
        table.append(f'<tr><th scope="row">{w}</th>' + ''.join(f"<td>{v}</td>" for v in cells) + "</tr>")
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Darcy32 model size and performance</title><style>
body{font:16px system-ui,sans-serif;color:#192c36;max-width:1200px;margin:24px auto;padding:0 16px}
figure{margin:0;overflow:auto}svg{width:100%;min-width:750px;height:auto}section{overflow:auto}
table{width:100%;max-width:960px;border-collapse:collapse;font-variant-numeric:tabular-nums}
caption{text-align:left;font-size:1.3em;font-weight:650;margin:24px 0 14px}
th,td{text-align:right;padding:8px 14px;border-bottom:1px solid #d5dfe0}
thead th{text-align:center;background:#eff4f5}tbody th{text-align:center}p{line-height:1.5;max-width:84ch}
</style><figure aria-label="Prediction error by trainable model size and accuracy retention for the shared model">"""
    html += svg[svg.index("<svg"):] + """</figure><section><table><caption>Exact model sizes and held-out errors</caption>
<thead><tr><th rowspan="2">Hidden width</th><th colspan="2">Shallow · 1 call</th><th colspan="2">Shared · 4 calls</th>
<th colspan="2">Untied · 4 calls</th></tr><tr>""" + "<th>Parameters</th><th>Error ↓</th>"*3 + "</tr></thead><tbody>"
    html += "".join(table) + """</tbody></table></section><p>Every point uses the same Darcy32 test cases (200–399).
Width 8 was completed after the four-width analysis. Its comparison is exploratory.
The original primary comparison used the width-32 shared model selected on validation.</p></html>"""
    (OUT / "model-size-performance.html").write_text(html)


if __name__ == "__main__":
    main()
