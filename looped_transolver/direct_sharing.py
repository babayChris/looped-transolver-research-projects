"""Use the unedited THUML Transolver++ model and trainer with cyclic parameter sharing.

The public trainer is train_airplane.py. No official trainer for the standard
benchmarks is included in the release. The model's final readout stays unique.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from third_party.Transolver_plus import Transolver_plus as upstream
from third_party.Transolver_plus import train_airplane as trainer

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/Transolver_plus"
RELEASE = "d5a23bc734a0ebac56384cf72049a26af9673452"
HASHES = {
    "Transolver_plus.py": "b5b73c2b1f21f06397bd53d800bb70627033920e5c95d4ecb2b0527cfc225a24",
    "train_airplane.py": "d48d3f2d236e8edc4a135931e32ee0d34ca4ec29bf4b647e800c16aa95024399",
}
DEPTH = 8
TRUNK = ("ln_1", "Attn", "ln_2", "mlp")


def verify_release():
    for module in (upstream, trainer):
        path = Path(module.__file__).resolve()
        if path.parent != UPSTREAM or hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Source does not match pinned Transolver++ release: {path}")


def tie_blocks(model, unique):
    """Tie only the parameters, after placement, preserving eight separate module calls."""
    if len(model.blocks) != DEPTH or unique not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8 distinct blocks for 8 evaluations")
    if len({id(b.ln_1.weight) for b in model.blocks}) != DEPTH:
        raise ValueError("Start with a fresh untied model")
    for i in range(unique, DEPTH):
        dst, src = model.blocks[i], model.blocks[i % unique]
        for name in TRUNK:
            target = getattr(dst, name)
            for path, p in getattr(src, name).named_parameters():
                prefix, _, field = path.rpartition(".")
                setattr(target.get_submodule(prefix), field, p)
    return model


def build_model(unique, seed, device, *, width=128, heads=8, slices=64, mlp_ratio=2, channels=2):
    verify_release()
    torch.manual_seed(seed)
    model = upstream.Model(space_dim=channels, fun_dim=0, n_layers=DEPTH, n_hidden=width,
                           n_head=heads, slice_num=slices, mlp_ratio=mlp_ratio, out_dim=1,
                           dropout=0, unified_pos=False).to(device)
    return tie_blocks(model, unique)


@contextmanager
def one_shard(device):
    """On MPS, implement sum over a singleton locally. Gloo does not accept MPS tensors."""
    if torch.device(device).type != "mps":
        yield
        return
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise RuntimeError("Local reduction is invalid for multiple ranks")
    original = upstream.dist_nn

    def identity(x, op):
        if op != original.ReduceOp.SUM:
            raise ValueError("Only single-shard sums are supported")
        return x

    try:
        upstream.dist_nn = SimpleNamespace(ReduceOp=original.ReduceOp, all_reduce=identity)
        yield
    finally:
        upstream.dist_nn = original


class NoCondition:
    """The upstream trainer calls geom.to(device). These PDEs have no flight conditions."""
    def to(self, device):
        return None
