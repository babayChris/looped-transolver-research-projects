"""Swap hidden signals between geometries at exactly colocated peripheral sites."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.layer_ablation import PLAN, RESULTS, model, capture, replay, backend, inputs, rng, sha
from scripts.probe_elasticity import geometry


def swap(states, donor, index, i, delta):
    """Return new state i+1 with the donor state or only its last residual update."""
    z = states[i+1].clone()
    values = donor[i+1].index_select(1,index)
    if delta:
        values = states[i].index_select(1,index) + (values - donor[i].index_select(1,index))
    z.index_copy_(1,index,values)
    return z


@torch.no_grad()
def transfer(net, data, device, draw=1001):
    train_x,train_y = data["fit"]
    x,y = data["test"]
    fixed,_,_ = geometry(train_x.numpy(),x.numpy())
    idx = torch.as_tensor(fixed,device=device)
    # The second half donates to the first and vice versa. Same noise in each pair.
    half = len(x)//2
    if 2*half!=len(x):
        raise ValueError("Need an even test set")
    pairs = np.stack((np.arange(half),np.arange(half,len(x))),1)
    pooled = []
    torch.manual_seed(draw)
    for start in range(0,half,PLAN["batch"]):
        cases = pairs[start:start+PLAN["batch"]]
        state = rng(device).get_rng_state()
        base = []
        for side in range(2):
            rng(device).set_rng_state(state)
            base.append(capture(net,x[cases[:,side]].to(device),save_rng=True))
        if not torch.equal(base[0][1][0].index_select(1,idx),base[1][1][0].index_select(1,idx)):
            raise ValueError("Fixed inputs differ")
        sides = []
        for j in range(2):
            clean,states,random=base[j]
            donor=base[1-j][1]
            preds=[clean]
            for delta in [False,True]:
                for i in range(8):
                    mixed=states.copy()
                    mixed[i+1]=swap(states,donor,idx,i,delta)
                    preds.append(replay(net,mixed,random,i,1.))
            z=torch.stack(preds).index_select(2,idx).squeeze(-1)
            sides.append(z.cpu().numpy().astype(float)*train_y.std().item()+train_y.mean().item())
        rng(device).set_rng_state(base[0][2][-1])
        pooled.append(np.stack(sides,axis=2))
    pred=np.concatenate(pooled,axis=1) # [condition,pair,side,site]
    # The final readout is pointwise. Its output must be exactly transferred.
    if not np.array_equal(pred[8],pred[0,:,::-1]):
        raise ValueError("Final donor transfer should be exact")
    true = y.numpy()[pairs][:,:,:,0][:,:,fixed].astype(float)
    change = pred[1:]-pred[0]
    desired=true[:,::-1]-true
    dot=(change*desired).sum(axis=(2,3))
    norm2=np.square(desired).sum(axis=(1,2))
    error=np.square(pred-true[:,::-1]).sum(axis=(2,3))
    return dict(dot=dot,norm2=norm2,error=error,pairs=pairs+PLAN["splits"]["test"][0],
                first_true=true[0],first_pred=pred[:,0],fixed=fixed,draw=draw)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",choices=["mps","cuda","cpu"],default="mps")
    a.add_argument("--output",default=RESULTS/"patch",type=Path)
    a.add_argument("--quick",action="store_true")
    args=a.parse_args()
    torch.set_num_threads(1)
    device=torch.device(args.device)
    data=inputs(PLAN)
    dest=args.output
    if args.quick:
        data["test"]=tuple(t[:16] for t in data["test"])
        dest/="quick"
    dest.mkdir(parents=True,exist_ok=True)
    hashes = [sha(Path(__file__)),sha(Path(__file__).with_name("probe_elasticity.py")),
              sha(Path(__file__).with_name("layer_ablation.py"))]
    with backend(device):
        for k in [8,2]:
            for s in PLAN["seeds"]:
                name = f"k{k}_s{s}"
                path=dest/f"{name}.npz"
                if path.exists():
                    with np.load(path) as p:
                        if list(p["sources"])!=hashes or str(p["device"])!=str(device):
                            raise ValueError("Existing patch results differ in setup")
                    continue
                start=time.monotonic()
                out=transfer(model(k,s,device),data,device)
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream,**out, sources=hashes,device=str(device),
                                        blocks=k,seed=s,torch_version=str(torch.__version__))
                path.with_suffix(".tmp").replace(path)
                print(name,round(time.monotonic()-start,1),np.round(out["dot"].sum(1)/out["norm2"].sum(),3),flush=True)
                if args.quick:
                    return


if __name__=="__main__":
    main()
