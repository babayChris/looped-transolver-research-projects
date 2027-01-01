"""Plots for measured block sensitivity, frozen probes and donor transfers."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

OUT=Path(__file__).resolve().parents[1]/"output/test-time-looping/sharing/layers"
INK="#16354a"
SUB="#495f73"
COLORS={8:"#3158a7",4:"#417584",2:"#007e71",1:"#a04820"}
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#b7cad7","axes.axisbelow":True,"font.size":10.5,
                     "text.color":INK,"xtick.color":SUB,"ytick.color":SUB,
                     "xtick.major.size":0,"ytick.major.size":0,"axes.titlecolor":INK})


def load(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows,k,**filters):
    match=sorted([r for r in rows if int(r["blocks"])==k and all(r[a]==b for a,b in filters.items())],
                 key=lambda r:int(r["call"]))
    if not match:
        raise ValueError((k,filters))
    return np.array([[float(r[x]) for r in match] for x in ("mean","low","high","seed0","seed1","seed2")])*100


def panel(title,sub,foot,titles,zero=False):
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.5))
    fig.subplots_adjust(left=.072,right=.976,bottom=.195,top=.685,wspace=.2)
    fig.text(.038,.91,title,size=19,weight="bold")
    fig.text(.038,.843,sub,size=11.5,color=SUB)
    fig.text(.038,.044,foot,size=10.3,color=SUB)
    for ax,label in zip(axes,titles):
        ax.set_title(label,loc="left",size=12.2,pad=11,weight="bold")
        ax.grid(axis="y",color="#dae6ec")
        ax.tick_params(pad=7)
        ax.set_xticks(range(0 if zero else 1,9))
        ax.set_xlim(-.17 if zero else .52,8.25 if zero else 8.48)
        ax.set_xlabel("Block position" if not zero else "Block position  ·  0 is the encoder",labelpad=8,color=SUB)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}%"))
    return fig,axes


def legend(fig,ax):
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc="center left",bbox_to_anchor=(.03,.779),
               frameon=False,fontsize=10.6,handlelength=2.1,columnspacing=2.35)


def error_bars(ax,vals,color,label,offset):
    x=np.arange(1,9)+offset
    y,l,h=vals[:3]
    ax.vlines(x,l,h,color=color,linewidth=2)
    ax.plot(x,y,color=color,lw=1.2,marker="o",markersize=6.7,markeredgecolor="white",label=label)


def sensitivity():
    rows=load("ablation")
    fig,axes=panel("Which block positions matter most for inference?",
        "Mean relative L₂ error on 200 test meshes  /  paired interventions on one block at a time",
        "Larger values indicate more damage. Vertical lines show 95% paired intervals over meshes and seeds. The readout stays intact.",
        ["Increase after weakening by 5% (percentage points)","Test error after skipping a block"])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
    for k,label,offset in [(8,"Eight independent blocks",-.075),(2,"Two alternating blocks",.075)]:
        for ax,action in zip(axes,["weaken_increase","skip_error"]):
            error_bars(ax,select(rows,k,metric="relative_l2",intervention=action),COLORS[k],label,offset)
    for ax in axes:
        ax.set_ylim(0,1.10*ax.dataLim.ymax)
    legend(fig,axes[0])
    fig.savefig(OUT/"sensitivity.png",dpi=170)
    plt.close(fig)


def probes():
    rows=load("probes")
    fig,axes=panel("How much information can a linear readout recover?",
        "Reduction in squared prediction error relative to each site's training mean  /  148 fixed locations",
        "Shading shows the range across three seeds. Coordinates at these sites are identical across all 1,200 training and test meshes.",
        ["Distance to the inner sampling ring","Stress variation at fixed sites"],True)
    for ax,target in zip(axes,["fixed_clearance","fixed_stress"]):
        for k,kind,name,style,color in [(8,"trained","Eight independent blocks","-",COLORS[8]),
                                       (2,"trained","Two alternating blocks","-",COLORS[2]),
                                       (8,"random","Untrained eight-block model","--","#98704e")]:
            v=select(rows,k,metric=target,source="state",model=kind)
            x=np.arange(9)
            ax.fill_between(x,v[3:].min(0),v[3:].max(0),color=color,alpha=.11,lw=0)
            ax.plot(x,v[0],style,marker="o",ms=5,lw=2,label=name,color=color)
        ax.set_ylim(-2,103)
    legend(fig,axes[0])
    fig.savefig(OUT/"probes.png",dpi=170)
    plt.close(fig)


def patching():
    rows=load("transfer")
    fig,axes=panel("Does moving a signal also move the stress prediction?",
        "Reduction in squared error against the donor's stress at 148 matching sites  /  100 pairs of different meshes",
        "Higher values mean a closer match to the donor. Vertical lines show paired 95% intervals. Transfers at different depths are separate tests.",
        ["Transfer the complete state after this block","Transfer only this block’s residual update"])
    for ax,source in zip(axes,["state","update"]):
        for k,label,offset in [(8,"Eight independent blocks",-.075),(2,"Two alternating blocks",.075)]:
            error_bars(ax,select(rows,k,source=source,metric="donor_mse_reduction"),COLORS[k],label,offset)
        ax.set_ylim(min(0,ax.get_ylim()[0]),103)
    legend(fig,axes[0])
    fig.savefig(OUT/"transfer.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    sensitivity()
    probes()
    patching()
