"""Run selective schedules using the existing experiment driver and unmodified trainer."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looped_transolver import direct_sharing as original, selective
from scripts import train_direct_sharing as driver
from scripts.train_direct_sharing import ROOT, inputs, sha, dump, MeshBatches

DEFAULT = ROOT/"configs/selective.json"
PRIOR = ROOT/"runs/sharing/remote"


@torch.no_grad()
def reference_scores(plan, seed, data, old, dest, device):
    """Rescore original models and immediate substitutions using the same held-out IDs."""
    y=data["fit"][1]
    mu,sd=y.mean().to(device),y.std().to(device)
    names=["ABCDEFGH","ABCDABCD","ABABABAB","AAAAAAAA"]
    scores=[]
    for i,label in enumerate(names+plan["blocks"]):
        frozen=i>=len(names)
        k=8 if frozen else len(set(label))
        name=f"k{k}_s{seed}"
        file=old/(name+".pt")
        if sha(file)!=plan["previous"][name]:
            raise ValueError("Prior checkpoint digest mismatch")
        net=original.build_model(k,seed,device,**plan["model"])
        params=dict(net.named_parameters())
        weights=torch.load(file,map_location="cpu",weights_only=True)
        if weights.keys()!=params.keys():
            raise ValueError("Wrong checkpoint keys")
        for key,p in params.items():
            p.copy_(weights[key])
        if frozen:
            selective.tie(net,label)
            selective.audit(net,label)
        net.eval()
        draws=[]
        for draw in plan["draws"]:
            torch.manual_seed(draw)
            errors=[]
            for x,target,*_ in MeshBatches(data["test"],plan["batch"]):
                z=x.to(device)
                pred=(net((z,z,None))*sd+mu).cpu()
                errors.append(((pred-target).norm(dim=(1,2))/target.norm(dim=(1,2))).numpy())
            draws.append(np.concatenate(errors))
        scores.append(draws)
        print("SUBSTITUTION" if frozen else "REFERENCE",label,float(np.mean(draws)),flush=True)
    array=np.stack(scores)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite reference")
    np.savez_compressed(dest/"references.npz",errors=array,patterns=names+plan["blocks"],
                        cases=np.arange(*plan["splits"]["test"]),draws=plan["draws"],seed=seed,
                        device=str(device))


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--seed",required=True,type=int)
    arg.add_argument("--data",type=Path,default=driver.DATA)
    arg.add_argument("--device",choices=["mps","cuda","cpu"],required=True)
    arg.add_argument("--parallel",type=int,default=4,choices=range(1,5))
    arg.add_argument("--work",type=Path,required=True)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--references",type=Path,help="Directory containing the original per-seed compact checkpoints")
    arg.add_argument("--smoke",action="store_true",help="Two epochs and separate small mesh subsets")
    args=arg.parse_args()
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=="cuda" and torch.cuda.device_count()!=1:
        raise ValueError("Expected one CUDA GPU")
    if device.type=="mps" and args.parallel!=1:
        raise ValueError("Run sequentially on MPS")
    original.verify_release()
    plan=json.loads(DEFAULT.read_text())
    if args.seed not in plan["seeds"]:
        raise ValueError("Unplanned seed")
    selective.verify_selection(plan)
    if args.smoke:
        plan.update(tag="selective_smoke",epochs=2,splits=dict(fit=[0,64],validation=[1000,1016],test=[1100,1132]))
    data=inputs(plan,args.data)
    dest,work,seed=args.output,args.work,args.seed
    dest.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(driver.__file__),Path(original.__file__),Path(selective.__file__)]
    design=dict(plan=plan,release=original.RELEASE,upstream=original.HASHES,
                implementation={f.name:sha(f) for f in files},device=args.device,platform=platform.platform(),
                torch=str(torch.__version__),actual_worker_seed=seed,parallel=args.parallel,
                gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                hparam_steps=(len(data["fit"][0])//plan["batch"]+1)*plan["epochs"])
    file=dest/"design.json"
    if file.exists() and json.loads(file.read_text())!=design:
        raise ValueError("New configuration requires a separate run")
    dump(file,design)
    print(time.ctime(),plan["tag"],args.device,design["gpu"],"workers",args.parallel,"seed",seed,
          "verified source and data",flush=True)
    local=dict(plan,seeds=[seed])
    if args.parallel>1:
        driver.parallel_fit(local,args.data,seed,dest,work,device,args.parallel)
    else:
        with driver.backend(device):
            for pattern in plan["blocks"]:
                driver.train_one(local,data,seed,pattern,dest,work,device)
    with driver.backend(device):
        driver.score(local,data,dest,work,device)
        (dest/"final").mkdir(exist_ok=True)
        for pattern in plan["blocks"]:
            key=f"k{pattern}_s{seed}"
            shutil.copy2(work/key/"state.pt",dest/"final"/(key+".pt"))
        if args.references is not None:
            reference_scores(plan,seed,data,args.references,dest,device)


# Bind only the schedule constructor and alias checks inside this executable and
# its spawned training processes. The imported trainer and model files stay intact.
if __name__ in ("__main__", "__mp_main__"):
    driver.shared=selective
    driver.audit=selective.audit
if __name__=="__main__":
    main()
