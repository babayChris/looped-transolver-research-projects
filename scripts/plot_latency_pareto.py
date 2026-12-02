"""Render the completed Darcy32 MPS comparison and export a standalone interactive figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import plotly.graph_objects as go
from adjustText import adjust_text

OUT = Path(__file__).resolve().parents[1] / "output"
STYLES = {
    "U1": ("Shallow Transolver++", "#326889", "o", "circle"),
    "S1x4": ("Looped Transolver++", "#8c4485", "D", "diamond"),
    "U4": ("Untied Transolver++", "#b46920", "s", "square"),
    "Transolver": ("Original Transolver", "#30846c", "^", "triangle-up"),
    "FNO": ("FNO", "#bf4547", "P", "cross"),
    "U-Net": ("U-Net", "#4554ad", "X", "x"),
}


def frontier(rows):
    return sorted(((n, r) for n, r in rows.items() if not any(
        s["ms"] <= r["ms"] and s["error"] <= r["error"]
        and (s["ms"] < r["ms"] or s["error"] < r["error"]) for s in rows.values())),
        key=lambda pair: pair[1]["ms"])


def main():
    rows = json.loads((OUT / "latency-pareto.json").read_text())
    sweep = {n:r for n,r in rows.items() if r["family"] in ("U1","S1x4","U4")}
    assert len(rows) == 18 and len(sweep) == 15
    front = frontier(rows)
    assert {n for n,r in front} == {n for n,r in rows.items() if r["frontier"]}
    plt.rcParams.update({"font.size":10, "axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#a2b0b6","text.color":"#21353f","svg.fonttype":"none"})
    fig, axes = plt.subplots(1,2,figsize=(12.5,6.1))
    fig.subplots_adjust(left=.074,right=.98,top=.735,bottom=.23,wspace=.27)
    fig.text(.045,.945,"Inference speed and Darcy flow prediction error",size=21,weight="bold")
    fig.text(.046,.893,"Apple M5 GPU   /   batch 1   /   32 × 32 grid   /   lower and further left is better",color="#48616c")
    handles = [Line2D([],[],color=c,marker=m,ms=7,linestyle="none",label=n) for n,c,m,_ in STYLES.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.04,.864),ncol=6,frameon=False,
               columnspacing=1.1,handletextpad=.25)
    np.random.seed(123)
    for ax,group,title in zip(axes,(rows,sweep),("All 18 measured configurations","Transolver++ detail · labels give hidden width")):
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        ax.set_xlabel("Median single-forward latency (ms)")
        ax.set_ylabel("Mean held-out relative L2 error")
        ax.grid(alpha=.19)
        subset = frontier(group)
        ax.step([r["ms"] for _,r in subset],[r["error"] for _,r in subset],where="post",
                lw=1.5,color="#354a51",zorder=1)
        ax.scatter([r["ms"] for _,r in subset], [r["error"] for _,r in subset],
                   s=130, facecolors="none", edgecolors="#354a51", linewidths=1.1, zorder=3)
        texts=[]
        for name,r in group.items():
            label,c,m,_=STYLES[r["family"]]
            ax.scatter(r["ms"],r["error"],s=55,c=c,marker=m,zorder=4,edgecolors="white",linewidths=.5)
            if group is sweep or name not in sweep:
                tag=str(r["width"]) if group is sweep else label
                texts.append(ax.text(r["ms"],r["error"],tag,fontsize=9,color=c))
        ax.margins(x=.18,y=.14)
        adjust_text(texts,ax=ax,iter_lim=250,arrowprops=dict(arrowstyle="-",color="#a1aaae",lw=.5),
                    expand=(1.2,1.35))
    fig.text(.045,.108,"Rings mark each panel’s empirical Pareto frontier. Each point represents three trained checkpoints and 200 common test cases.",fontsize=10)
    fig.text(.045,.061,"Latencies cover one synchronized forward on a resident input. Frontier membership can shift with timing noise, device and training budget.",fontsize=10)
    for ext in ["png","svg"]:
        fig.savefig(OUT/f"latency-pareto.{ext}",dpi=180)

    plot = go.Figure(go.Scatter(x=[r["ms"] for _,r in front],y=[r["error"] for _,r in front],
                                mode="lines+markers",marker=dict(size=18,symbol="circle-open",color="#354a51"),line=dict(shape="hv",color="#354a51"),name="Overall frontier"))
    for family,(label,color,_,symbol) in STYLES.items():
        points=[(n,r) for n,r in rows.items() if r["family"]==family]
        plot.add_scatter(name=label,x=[r["ms"] for _,r in points],y=[r["error"] for _,r in points],
                         mode="markers",marker=dict(size=11,color=color,symbol=symbol),
                         text=[f'{label} · width {r["width"]}<br>{r["parameters"]:,} parameters'
                               + ("<br>Overall frontier" if r["frontier"] else "") for _,r in points],
                         hovertemplate="%{text}<br>%{x:.3f} ms · error %{y:.5f}<extra></extra>")
    plot.update_layout(template="plotly_white",height=550,margin=dict(t=30,b=60),
                       legend=dict(orientation="h"),xaxis_title="Median single-forward latency (ms)",
                       yaxis_title="Mean held-out relative L2 error")
    table=[]
    for name,r in sorted(rows.items(),key=lambda pair:pair[1]["ms"]):
        times=[t["median_ms"] for t in r["timings"]]
        table.append(f'<tr><th>{STYLES[r["family"]][0]}</th><td>{r["width"]}</td><td>{r["parameters"]:,}</td>'
                     f'<td>{r["ms"]:.3f}</td><td>{min(times):.3f}–{max(times):.3f}</td>'
                     f'<td>{r["error"]:.5f}</td><td>{min(r["errors"]):.5f}–{max(r["errors"]):.5f}</td>'
                     f'<td>{"Yes" if r["frontier"] else "—"}</td></tr>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Darcy32 latency and accuracy</title><style>body{font:16px system-ui;color:#21353f;max-width:1250px;margin:30px auto;padding:0 18px}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:7px 12px;border-bottom:1px solid #dde4e8;text-align:right}th:first-child{text-align:left}section{overflow:auto}p{max-width:95ch}thead{background:#f1f6f7}</style>
<h1>Inference speed and Darcy flow prediction error</h1><p>Apple M5 GPU · 32 × 32 grid · batch one. Lower and further left is better. Hover for model size and drag to zoom.</p>"""
    html += plot.to_html(full_html=False,include_plotlyjs=True)
    html += """<h2>Measured configurations</h2><p>The frontier consists of configurations for which no measured alternative is both at least as fast and at least as accurate, with a strict advantage on one measure.
Latency ranges span nine timing medians across three rounds and three checkpoints. Error ranges span three training seeds on the same 200 Darcy cases.</p>
<section><table><thead><tr><th>Model</th><th>Width</th><th>Parameters</th><th>Latency (ms)</th><th>Timing range (ms)</th><th>Relative L2 ↓</th><th>Seed range</th><th>Frontier</th></tr></thead><tbody>"""
    html += "".join(table) + "</tbody></table></section><p>FNO and U-Net are compact local implementations. Original Transolver uses the published structured-grid model. Each family uses the same 40-epoch training budget.</p></html>"
    (OUT/"latency-pareto.html").write_text(html)


if __name__=="__main__":
    main()
