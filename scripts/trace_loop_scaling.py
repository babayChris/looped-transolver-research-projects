"""Inference-only check of the late-loop scaling hypothesis on 32 fresh Darcy geometries."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver import conditioning, contrast, data, looping, model

OUT = ROOT / "output/test-time-looping/scaling"
OLD = ROOT / "runs/lt1-cluster-14f85589ea"
NEW = ROOT / "runs/followups/conditioning"
N, BATCH, STEPS = 32, 16, 256


@torch.inference_mode()
def trace(net, x, target, stats):
    def norm(a):
        return torch.linalg.vector_norm(a, dim=(1, 2))

    e = h = net.embed(x)
    values = []
    for i in range(STEPS):
        nxt = net.step(h, e)
        diff = nxt - h
        state_size, step_size = norm(h), norm(diff)
        cosine = (h * diff).sum((1, 2)) / (state_size * step_size).clamp_min(1e-20)
        pred = net.readout(nxt) * stats["u_std"] + stats["u_mean"]
        values.append(torch.stack([state_size, step_size, step_size / state_size,
                                   norm(pred-target) / norm(target), cosine], -1))
        h = nxt
    return torch.stack(values, 1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise', action='store_true', help='secondary sensitivity check with one slicing-noise draw')
    noise = parser.parse_args().noise
    suffix = '_noise' if noise else ''
    cfg = conditioning.load_config(ROOT / 'configs/conditioning.json')
    train = ROOT / 'runs/followups/input-check/train.npz'
    assert data.sha256(train) == cfg['expected_sha256']['train.npz']
    stats = contrast.normalization(train)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(4)
    test = ROOT / "data/darcy-fresh-20261225"
    fields = ['state_norm_before_step', 'update_norm', 'relative_update', 'relative_error', 'cosine']
    meta = dict(cases=list(range(N)), batch_size=BATCH, steps=STEPS, noise=noise, draw=1001 if noise else None,
                seeds=cfg['seeds'], torch=torch.__version__, device=str(device),
                fields=fields, dimensions=['seed','case','step','field'],
                sha256={'train.npz':data.sha256(train)}, max_diff_from_saved_64={})
    arrays = {}
    for a, run in (('LRI', OLD), ('AC', NEW)):
        for s in cfg['seeds']:
            path = run / f'checkpoints/{a}_seed{s}.pt'
            meta['sha256'][path.name] = data.sha256(path)
            factory = conditioning.build_ac if a == 'AC' else looping.build
            net = factory(cfg['arms'][a], s, cfg)
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            model.set_slice_noise(net.eval().to(device), noise)
            for level in ['c4_g33','c32_g33']:
                path = test / f'test_{level}.npz'
                meta['sha256'][path.name] = data.sha256(path)
                assert meta['sha256'][path.name] == json.loads((NEW/'manifest.json').read_text())['sha256'][path.name]
                x,y = (t[:N].to(device) for t in contrast.tensors(path, stats))
                if noise:
                    torch.manual_seed(1001)
                v = np.concatenate([trace(net, xx, yy, stats) for xx, yy in zip(x.split(BATCH),y.split(BATCH))])
                assert v.shape == (N,STEPS,len(fields)) and np.isfinite(v).all()
                diffs = {}
                if not noise:
                    with np.load(NEW / f'evals/{a}_seed{s}.npz') as old:
                        diffs = {k:float(np.abs(old[f'{k}/{level}'][:N] - v[:,:64,j]).max())
                             for k,j in [('delta',2),('off',3)]}
                    meta['max_diff_from_saved_64'][f'{a}_{s}_{level}'] = diffs
                arrays.setdefault(f'{a}/{level}', []).append(v)
                print(a,s,level,diffs,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/f'traces{suffix}.npz', **{k:np.stack(v) for k,v in arrays.items()})
    (OUT/f'traces{suffix}.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
