"""Paired, inference-only interventions on the 12 direct-sharing Elasticity fits."""
from __future__ import annotations
from pathlib import Path
import sys
import argparse
import hashlib
import json
import time

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_direct_sharing import ROOT, backend, inputs, shared, sha

ORIGINAL = ROOT / "output/test-time-looping/sharing/elasticity500"
RESULTS = ORIGINAL.parent / "layers"
CONFIG = json.loads((ORIGINAL / "design.json").read_text())
PLAN = CONFIG["plan"]
METRICS = ["relative_l2", "highest_decile_l2", "remaining_l2", "relative_peak_error"]
FACTORS = (0., .95)
ORDER = [8, 2, 4, 1]


def model(k, seed, device, *, trained=True):
    net = shared.build_model(k, seed, device, **PLAN["model"])
    if trained:
        name = f"k{k}_s{seed}"
        file = ROOT / f"runs/sharing/remote/seed{seed}/final/{name}.pt"
        record = ORIGINAL / f"{name}.json"
        if sha(record) != json.loads((ORIGINAL/"results_sha256.json").read_text())[record.name]:
            raise ValueError("Record digest mismatch")
        if sha(file) != json.loads(record.read_text())["sha256"]:
            raise ValueError("Weight digest mismatch")
        state = torch.load(file, map_location="cpu", weights_only=True)
        params = dict(net.named_parameters())
        if params.keys() != state.keys():
            raise ValueError("Parameter names changed")
        with torch.no_grad():
            for label, p in params.items():
                p.copy_(state[label])
    return net.eval()


def rng(device):
    return {"cpu":torch, "mps":torch.mps, "cuda":torch.cuda}[device.type]


def capture(net, x, *, save_rng=False):
    """Save encoder and 8 residual states before the final readout. Eval adds in-place."""
    states, random = [], []
    def record(module, args):
        states.append(args[0].clone())
        if save_rng:
            random.append(rng(x.device).get_rng_state().clone())
    hooks = [b.register_forward_pre_hook(record) for b in net.blocks]
    hooks.append(net.blocks[-1].ln_3.register_forward_pre_hook(record))
    try:
        output = net((x, x, None))
    finally:
        for hook in hooks:
            hook.remove()
    if len(states) != 9:
        raise RuntimeError("Unexpected residual depth")
    return output, states, random


def replay(net, states, random, block, factor):
    """Replace the residual update for one call, then replay its actual downstream noise."""
    before, after = states[block:block+2]
    h = before.clone() if factor == 0 else after.clone() if factor == 1 else torch.lerp(before, after, factor)
    rng(h.device).set_rng_state(random[block+1])
    if block == 7:
        # The predictor belongs to the last upstream block. Keep it even for a full skip.
        head = net.blocks[-1]
        return head.mlp2(head.ln_3(h))
    for b in net.blocks[block+1:]:
        h = b(h)
    return h


def metrics(pred, y):
    # pred [condition, batch, node]. Define hot spots using only the reference field.
    hot = np.argsort(y, axis=-1)[:, -int(np.ceil(y.shape[-1]*.10)):]
    mask = np.zeros_like(y, dtype=bool)
    np.put_along_axis(mask, hot, True, axis=-1)
    error2 = np.square(pred - y)
    def region(weights):
        return np.sqrt((error2*weights).sum(-1) / (np.square(y)*weights).sum(-1))
    peak = y.max(-1)
    return np.stack([region(1.), region(mask), region(~mask),
                     abs(pred.max(-1)-peak)/peak],axis=-1)


@torch.no_grad()
def ablate(net, data, device, draws, batch=8):
    x, target = data["test"]
    mu, sd = data["fit"][1].mean().to(device), data["fit"][1].std().to(device)
    scores, checks = [], []
    for draw in draws:
        torch.manual_seed(draw)
        rows = []
        for start in range(0, len(x), batch):
            z = x[start:start+batch].to(device)
            out, states, random = capture(net, z, save_rng=True)
            if start == 0:
                controls = torch.stack([replay(net, states, random, i, 1.) for i in range(8)])
                check = float((controls-out).abs().max())
                if check > 1e-5:
                    raise ValueError(f"Unperturbed replay failed: {check}")
                checks.append(check)
            preds = [out] + [replay(net, states, random, i, f) for f in FACTORS for i in range(8)]
            rng(device).set_rng_state(random[-1])
            p = (torch.stack(preds).squeeze(-1)*sd+mu).cpu().numpy().astype(float)
            y = target[start:start+batch, :, 0].numpy().astype(float)
            rows.append(metrics(p, y))
        scores.append(np.concatenate(rows, axis=1))
    scores = np.stack(scores, axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite predictions")
    return scores, checks


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", default="mps", choices=["mps","cpu","cuda"])
    a.add_argument("--output", type=Path, default=RESULTS/"ablation")
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    data = inputs(PLAN)
    draws = PLAN["draws"]
    dest = args.output
    if args.quick:
        data["test"] = tuple(t[:16] for t in data["test"])
        draws = draws[:1]
        dest /= "quick"
    dest.mkdir(parents=True,exist_ok=True)
    with backend(device):
        for k in ORDER:
            for s in PLAN["seeds"]:
                name = f"k{k}_s{s}"
                path = dest / f"{name}.npz"
                if path.exists():
                    with np.load(path) as p:
                        if str(p["source"]) != sha(Path(__file__)) or str(p["device"]) != str(device):
                            raise ValueError("Results for another analysis exist")
                    continue
                start = time.monotonic()
                net = model(k,s,device)
                scores, checks = ablate(net,data,device,draws)
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, scores=scores, checks=checks, metrics=METRICS, factors=FACTORS,
                                        blocks=k, seed=s, draws=draws, device=str(device),
                                        source=sha(Path(__file__)), torch_version=str(torch.__version__),
                                        checkpoint=json.loads((ORIGINAL/f"{name}.json").read_text())["sha256"])
                path.with_suffix(".tmp").replace(path)
                print(name, round(time.monotonic()-start,1), np.round(scores[...,0].mean((1,2)),5),
                      "replay", max(checks),flush=True)
                if args.quick:
                    return


if __name__ == "__main__":
    main()
