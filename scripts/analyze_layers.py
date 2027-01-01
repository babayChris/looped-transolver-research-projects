"""Summarize paired interventions, matched random controls and geometry transfers."""
from __future__ import annotations
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.layer_ablation import ORIGINAL, RESULTS, PLAN, METRICS, FACTORS, sha
from scripts.probe_elasticity import TARGETS

SEEDS = PLAN["seeds"]
REPLICATES = 5000
BOOT_SEED = 20261226


@lru_cache(None)
def weights(n):
    rng = np.random.default_rng(BOOT_SEED)
    sc = rng.multinomial(3,[1/3]*3,size=REPLICATES)
    mc = rng.multinomial(n,[1/n]*n,size=REPLICATES)
    return (sc[:,:,None] * mc[:,None,:]).reshape(REPLICATES,-1) / (3*n)


def summarize(a,b=None):
    """Seed x independent geometry (or pair) x measurements. Ratio of aggregate means."""
    if len(a)!=3 or not np.isfinite(a).all():
        raise ValueError("Need 3 complete seeds")
    w = weights(a.shape[1])
    def reduce(x):
        return np.vstack([x.mean((0,1)),x.mean(1),w@x.reshape(len(x)*x.shape[1],-1)])
    sims=reduce(a)
    if b is not None:
        sims=sims/reduce(b)
    lo,hi=np.percentile(sims[4:],[2.5,97.5],axis=0)
    return [dict(mean=m,low=l,high=h,seed0=u,seed1=v,seed2=w)
            for m,l,h,u,v,w in zip(sims[0],lo,hi,*sims[1:4])]


def read(folder,k,seed,suffix=""):
    path=RESULTS/folder/f"k{k}_s{seed}{suffix}.npz"
    with np.load(path,allow_pickle=False) as z:
        bundle=dict(z)
    if int(bundle["blocks"])!=k or int(bundle["seed"])!=seed:
        raise ValueError(path)
    if str(bundle["device"])!="mps":
        raise ValueError("Use the same inference backend for all comparisons")
    return bundle


def ablations(k):
    fits=[read("ablation",k,s) for s in SEEDS]
    for seed,fit in zip(SEEDS,fits):
        assert list(fit["metrics"])==METRICS and list(fit["factors"])==list(FACTORS)
        assert list(fit["draws"])==PLAN["draws"] and fit["checks"].max()==0
        assert str(fit["source"])==sha(Path(__file__).with_name("layer_ablation.py"))
        assert str(fit["checkpoint"])==json.loads((ORIGINAL/f"k{k}_s{seed}.json").read_text())["sha256"]
    scores=np.stack([x["scores"] for x in fits])
    assert scores.shape==(3,17,4,200,4)
    values=scores.mean(2).transpose(0,2,1,3)
    ref=np.load(ORIGINAL/"errors.npz")["errors"][PLAN["blocks"].index(k)]
    diff=values[:,:,0,0].mean(1)-ref.mean(axis=(1,2),dtype=float)
    rows=[]
    for i,metric in enumerate(METRICS):
        arm=values[:,:,:,i]
        rows.append(dict(blocks=k,metric=metric,intervention="intact",call=0,**summarize(arm[:,:,:1])[0]))
        for offset,action in [(1,"skip"),(9,"weaken")]:
            errs=arm[:,:,offset:offset+8]
            for kind,x in [("error",errs),("increase",errs-arm[:,:,:1])]:
                stats=summarize(x)
                for j,stat in enumerate(stats,1):
                    rows.append(dict(blocks=k,metric=metric,intervention=action+"_"+kind,call=j,**stat))
    return rows, diff.tolist()


def verify_sources(record,files):
    assert list(record["sources"])==[sha(Path(__file__).with_name(name+".py")) for name in files]


def probes(k):
    rows=[]
    for trained in [True,False]:
        label="trained" if trained else "random"
        data=[read("probes",k,s,"_"+label) for s in SEEDS]
        for case in data:
            verify_sources(case,["probe_elasticity","layer_probe","layer_ablation"])
            assert bool(case["trained"])==trained and list(case["targets"])==TARGETS
            assert np.array_equal(case["fixed"],data[0]["fixed"]) and case["peak_on_ring"].all()
            assert np.array_equal(case["denom"],data[0]["denom"])
        sse=np.stack([x["sse"] for x in data]).transpose(0,2,1,3)
        base=np.stack([x["denom"] for x in data])
        assert sse.shape==(3,200,17,3)
        for i,metric in enumerate(TARGETS):
            norm=base[:,:,i,None]
            for j,stat in enumerate(summarize(norm-sse[:,:,:,i],norm)):
                rows.append(dict(blocks=k,metric=metric,model=label,
                                 source="state" if j<9 else "update",call=j if j<9 else j-8,**stat))
    return rows


def patches(k):
    data=[read("patch",k,s) for s in SEEDS]
    for case in data:
        verify_sources(case,["patch_elasticity","probe_elasticity","layer_ablation"])
        assert (case["pairs"]==data[0]["pairs"]).all() and int(case["draw"])==1001
        assert np.array_equal(np.sort(case["pairs"].ravel()),np.arange(1800,2000))
        assert np.array_equal(case["norm2"],data[0]["norm2"])
    dot=np.stack([x["dot"].T for x in data])
    norm2=np.stack([x["norm2"] for x in data])[:,:,None]
    err=np.stack([x["error"].T for x in data])
    assert dot.shape==(3,100,16)
    rows=[]
    for metric,n,d in [("projection",dot,norm2),("donor_mse_reduction",err[:,:,:1]-err[:,:,1:],err[:,:,:1])]:
        for j,stat in enumerate(summarize(n,d)):
            rows.append(dict(blocks=k,metric=metric,source="state" if j<8 else "update",call=1+j%8,**stat))
    return rows


def transfer_contrasts(k):
    """Exploratory paired comparisons of donor MSE reductions, after inspecting curves."""
    records=[read("patch",k,s) for s in SEEDS]
    err=np.stack([z["error"].T for z in records])
    updates=err[:,:,9:]
    # The reduction relative to the clean recipient is larger when donor MSE is smaller.
    contrast=np.stack([(updates[:,:,::2]-updates[:,:,1::2]).mean(-1),
                       updates[:,:,7]-updates[:,:,1]],axis=2)
    return [dict(blocks=k,contrast=name,**stat) for name,stat in
            zip(["even_minus_odd","second_minus_eighth"],summarize(contrast,err[:,:,:1]))]


def save(name,rows):
    with (RESULTS/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    a,p,t=[],[],[]
    deltas={}
    for k in PLAN["blocks"]:
        rows,deltas[k]=ablations(k)
        a+=rows
        if k in [8,2]:
            p+=probes(k)
            t+=patches(k)
    save("ablation",a)
    save("probes",p)
    save("transfer",t)
    save("exploratory_contrasts",transfer_contrasts(8)+transfer_contrasts(2))
    info=dict(device="mps", original=sha(ORIGINAL/"design.json"), seeds=SEEDS,
              split=PLAN["splits"], calls=list(range(1,9)), factors=FACTORS,
              baseline_difference_vs_cuda=deltas, bootstrap_seed=BOOT_SEED,
              replicates=REPLICATES, units="Fractions. Increases are absolute differences.",
              intervention_draws=PLAN["draws"], probe_draws=dict(fit=2001,test=1001),transfer_draw=1001,
              estimator="Resample training seeds and whole geometries independently with replacement. "
                        "Keep both directions of each transfer pair together. Average routing draws first.",
              sha256={str(f.relative_to(RESULTS)):sha(f) for f in sorted(RESULTS.glob("*/*.npz"))},
              scripts={name:sha(Path(__file__).with_name(name+".py")) for name in
                       ("layer_ablation","layer_probe","probe_elasticity","patch_elasticity","analyze_layers")})
    (RESULTS/"analysis.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    main()
