"""Generate held-out Darcy solutions for the two follow-ups. No retraining or CG study."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import contrast
from .data import sha256


def signatures(fields):
    return {np.packbits(p).tobytes() for p in fields}


def generate(dest, config, workers=4, original=None):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'manifest.json').exists():
        raise FileExistsError(dest)
    seed = 20261225
    base, grid, count = config['base_grid'], config['train_grid'], config['n_test']
    streams = np.random.SeedSequence(config['data_seed']).spawn(3)
    phases = contrast.phase_fields(np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2]), count, base)
    heldout = signatures(contrast.subsample(phases, grid))
    if len(heldout) != count:
        raise ValueError('duplicate test geometries')
    manifest = {'seed': seed, 'n_test': count, 'source_seed': config['data_seed'],
                'overlap_at_training_grid': {}, 'levels': {}}
    for name, stream in zip(('train', 'val', 'test'), streams):
        rng = np.random.default_rng(stream)
        n = config['n_' + name]
        old = contrast.subsample(contrast.phase_fields(rng, n, base), grid)
        manifest['overlap_at_training_grid'][name] = len(heldout.intersection(signatures(old)))
        if manifest['overlap_at_training_grid'][name]:
            raise ValueError(f'overlap with {name}')
        if original is not None and name != 'test':
            original.mkdir(parents=True, exist_ok=True)
            path = original / f'{name}.npz'
            if path.exists():
                raise FileExistsError(path)
            lo, hi = config['train_contrast']
            c = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
            coeff = np.stack([contrast.permeability(p, v) for p, v in zip(old, c)]).astype(np.float32)
            sol, residuals, _ = contrast._solve_all(coeff, False, workers)
            np.savez_compressed(path, coeff=coeff, sol=sol, contrast=c.astype(np.float32), residuals=residuals)
            print(name, sha256(path), flush=True)
    for name, c, g in contrast.levels(config):
        coeff = np.stack([contrast.permeability(p, c) for p in contrast.subsample(phases, g)]).astype(np.float32)
        sol, residuals, _ = contrast._solve_all(coeff, False, workers)
        path = dest / f'test_{name}.npz'
        np.savez_compressed(path, coeff=coeff, sol=sol, contrast=np.full(count, c, np.float32), residuals=residuals)
        manifest['levels'][name] = dict(contrast=c, grid=g, sha256=sha256(path), max_residual=float(max(residuals)))
        print(name, manifest['levels'][name], flush=True)
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path, help='also reconstruct original train/validation for local runs')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    generate(args.output, json.loads(Path('configs/lt1.json').read_text()), args.workers, args.original)
