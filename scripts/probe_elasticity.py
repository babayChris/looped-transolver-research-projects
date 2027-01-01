"""Predict geometry-dependent deviations on unseen meshes from frozen residual states."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.layer_ablation import RESULTS, PLAN, model, capture, inputs, backend, sha
from scripts.layer_probe import RidgeMoments

TARGETS = ["fixed_stress", "fixed_clearance", "ring_stress"]


def geometry(xfit, xtest):
    """Find identical point indices and an inner sampling ring using training XY only."""
    fixed = np.flatnonzero((np.ptp(xfit, axis=0)==0).all(-1))
    if len(fixed)!=148 or not (xtest[:,fixed] == xfit[:1,fixed]).all():
        raise ValueError("Expected 148 fixed sites")
    x = np.concatenate([xfit, xtest]).astype(float) - .5
    angles = np.arctan2(x[...,1],x[...,0])
    radii = np.linalg.norm(x,axis=-1)
    ring = np.argsort(radii[:len(xfit)].mean(0))[:72]
    ring = ring[np.argsort(angles[0,ring])]
    if np.intersect1d(fixed,ring).size:
        raise ValueError("Overlapping probes")
    rest = np.setdiff1d(np.arange(x.shape[1]),ring)
    clear = []
    for angle, r in zip(angles,radii):
        # Each other sample should be radially beyond this piecewise-linear envelope.
        gap = r - np.interp(angle, angle[ring], r[ring], period=2*np.pi)
        if gap[rest].min() < .01:
            raise ValueError("Invalid inner ring")
        clear.append(gap[fixed])
    return fixed, ring, np.stack(clear)


@torch.no_grad()
def collect(net, data, sites, device):
    """Each state is taken before the readout, including state 8. No activations saved on disk."""
    n = sum(len(data[key][0]) for key in ("fit","test"))
    h = np.empty((9,n,len(sites),128), np.float32)
    idx = torch.as_tensor(sites,device=device)
    row = 0
    for key,draw in (("fit",2001),("test",1001)):
        torch.manual_seed(draw)
        for x in data[key][0].split(PLAN["batch"]):
            _, hidden, _ = capture(net, x.to(device))
            features = torch.stack([z.index_select(1,idx) for z in hidden])
            h[:,row:row+len(x)] = features.cpu().numpy()
            row += len(x)
    return h


def fit_probes(h, y, ntrain, *, step=32):
    """Subtract training means separately at every site. Evaluate against those same means."""
    center = h[:,:ntrain].mean(axis=1,keepdims=True,dtype=float)
    target = y - y[:ntrain].mean(axis=0,keepdims=True,dtype=float)
    def arrays(start,end):
        z = h[:,start:end] - center
        # State vectors and current block's additive update, considered separately.
        feat = np.concatenate((z, np.diff(z,axis=0))).reshape(17,-1,z.shape[-1])
        return feat, target[start:end].reshape(-1,y.shape[-1])
    stats = RidgeMoments()
    for i in range(0,ntrain,step):
        stats.add(*arrays(i,min(ntrain,i+step)))
    readout = stats.solve()
    preds = []
    for i in range(ntrain,len(y),step):
        features, _ = arrays(i,min(len(y),i+step))
        preds.append(readout.predict(features))
    truth = target[ntrain:]
    pred = np.concatenate(preds,axis=1).reshape(17,*truth.shape)
    sse = np.square(pred-truth).sum(2)
    denom = np.square(truth).sum(1)
    return sse, denom, pred[:,0], truth[0]


def run(data, net, device):
    xfit, xtest = [data[k][0].numpy() for k in ("fit","test")]
    fixed,ring,gap=geometry(xfit,xtest)
    y = np.concatenate([data[k][1].numpy()[...,0] for k in ("fit","test")]).astype(float)
    on_ring = np.isin(y.argmax(1),ring)
    h = collect(net,data,np.r_[fixed,ring],device)
    if not np.all(h[0,:, :len(fixed)] == h[0,:1, :len(fixed)]):
        raise ValueError("Coordinate-only activation varies at fixed locations")
    a,b,p,t = fit_probes(h[:,:,:len(fixed)],np.stack([y[:,fixed],gap],axis=-1),len(xfit))
    c,d,q,u = fit_probes(h[:,:,len(fixed):],y[:,ring,None],len(xfit))
    sse, denom = np.concatenate([a,c],-1),np.concatenate([b,d],-1)
    r2 = 1-sse.sum(1)/denom.sum(0)
    if not np.isfinite(r2).all() or np.abs(r2[0,:2]).max()>1e-8:
        raise ValueError("Invalid coordinate baseline")
    return dict(sse=sse, denom=denom, r2=r2, fixed=fixed,ring=ring,peak_on_ring=on_ring,
                fixed_pred=p, fixed_truth=t,ring_pred=q,ring_truth=u,example_xy=xtest[0])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",choices=["mps","cuda","cpu"],default="mps")
    a.add_argument("--output",default=RESULTS/"probes",type=Path)
    a.add_argument("--quick",action="store_true")
    args=a.parse_args()
    torch.set_num_threads(1)
    device=torch.device(args.device)
    data=inputs(PLAN)
    dest=args.output
    if args.quick:
        for key,count in [("fit",64),("test",16)]:
            data[key]=tuple(t[:count] for t in data[key])
        dest/="quick"
    dest.mkdir(parents=True,exist_ok=True)
    hashes = [sha(Path(__file__)),sha(Path(__file__).with_name("layer_probe.py")),
              sha(Path(__file__).with_name("layer_ablation.py"))]
    with backend(device):
        for k in [8,2]:
            for s in PLAN["seeds"]:
                for trained in [True,False]:
                    name = f"k{k}_s{s}_" + ("trained" if trained else "random")
                    path=dest/f"{name}.npz"
                    if path.exists():
                        with np.load(path) as p:
                            if list(p["sources"])!=hashes or str(p["device"])!=str(device):
                                raise ValueError("Existing probe from other sources")
                        continue
                    start=time.monotonic()
                    out=run(data, model(k,s,device,trained=trained),device)
                    with path.with_suffix(".tmp").open("wb") as stream:
                        np.savez_compressed(stream,**out,targets=TARGETS, sources=hashes,device=str(device),
                                            blocks=k,seed=s,trained=trained,torch_version=str(torch.__version__))
                    path.with_suffix(".tmp").replace(path)
                    print(name,round(time.monotonic()-start,1),np.round(out["r2"][:9].T,3),flush=True)
                    if args.quick:
                        return


if __name__=="__main__":
    main()
