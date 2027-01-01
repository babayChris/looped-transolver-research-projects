"""Extend the Darcy scaling traces to the three LT3 controls on the same 32 inputs.

Run with no arguments for noise-free inference and with --noise for draw 1001.
Reuses the original trace function, ordered batches, training statistics and fields.
"""
import argparse
import json

import numpy as np
import torch

from trace_loop_scaling import BATCH, N, OLD, OUT as PREVIOUS, ROOT, STEPS, trace
from looped_transolver import contrast, data, looping, model

OUT = PREVIOUS.parent / "recipe-scaling/darcy"
ARMS = ("LF4", "LF4I", "LR")
LEVELS = ("c4_g33", "c32_g33")


@torch.inference_mode()
def check_first_batch(net, x, target, stats, values, draw):
    """Independently check the first 64 steps through the model's evaluation interface."""
    if draw is not None:
        torch.manual_seed(draw)
    outputs, delta = net.loop_outputs(x, range(1, 65), trace=True)
    norm = torch.linalg.vector_norm(target, dim=(1, 2))
    errors = torch.stack([
        torch.linalg.vector_norm(y * stats["u_std"] + stats["u_mean"] - target, dim=(1, 2)) / norm
        for y in outputs.values()
    ], 1)
    diffs = {}
    for key, j, tensor in (("delta", 2, delta), ("relative_error", 3, errors)):
        actual = values[:BATCH, :64, j]
        expected = tensor.cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
        diffs[key] = float(np.max(np.abs(actual - expected)))
    return diffs


def run(noise):
    torch.set_num_threads(1)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = json.loads((ROOT / "configs/lt1.json").read_text())
    stem = "traces_noise" if noise else "traces"
    earlier = json.loads((PREVIOUS / f"{stem}.json").read_text())
    draw = 1001 if noise else None
    meta = dict(cases=list(range(N)), batch_size=BATCH, steps=STEPS, noise=noise, draw=draw,
                seeds=cfg["seeds"], torch=torch.__version__, device=str(device), threads=1,
                fields=["state_norm_before_step", "update_norm", "relative_update", "relative_error", "cosine"],
                dimensions=["seed", "case", "step", "field"], sha256={},
                max_diff_from_saved_64={}, first_batch_max_diff_from_loop_outputs_64={})
    for key in ("cases", "batch_size", "steps", "noise", "draw", "seeds", "fields", "dimensions"):
        if meta[key] != earlier.get(key):
            raise ValueError(f"mismatched {key} in earlier scaling traces")

    def checked_input(path):
        digest = data.sha256(path)
        if digest != earlier["sha256"][path.name]:
            raise ValueError(f"wrong input for scaling comparison: {path}")
        meta["sha256"][path.name] = digest
        return path

    stats = contrast.normalization(checked_input(ROOT / "runs/followups/input-check/train.npz"))
    tests = {}
    for level in LEVELS:
        path = checked_input(ROOT / f"data/darcy-fresh-20261225/test_{level}.npz")
        tests[level] = tuple(a[:N].to(device) for a in contrast.tensors(path, stats))
    arrays = {}
    for arm in ARMS:
        for seed in cfg["seeds"]:
            record = json.loads((OLD / f"records/{arm}_seed{seed}.json").read_text())
            if (record["arm"], record["seed"], record["spec"]) != (arm, seed, cfg["arms"][arm]):
                raise ValueError(f"mismatched checkpoint recipe: {arm} seed {seed}")
            path = OLD / f"checkpoints/{arm}_seed{seed}.pt"
            meta["sha256"][path.name] = data.sha256(path)
            net = looping.build(record["spec"], seed, cfg)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.set_slice_noise(net.eval().to(device), noise)
            for level, (x, y) in tests.items():
                if noise:
                    torch.manual_seed(draw)
                values = np.concatenate([trace(net, xb, yb, stats)
                                         for xb, yb in zip(x.split(BATCH), y.split(BATCH))])
                if values.shape != (N, STEPS, len(meta["fields"])) or not np.isfinite(values).all():
                    raise ValueError(f"invalid trace: {arm} seed {seed} {level}")
                checks = check_first_batch(net, x[:BATCH], y[:BATCH], stats, values, draw)
                meta["first_batch_max_diff_from_loop_outputs_64"][f"{arm}_{seed}_{level}"] = checks
                arrays.setdefault(f"{arm}/{level}", []).append(values)
                print(arm, seed, level, "draw", draw, "max diff", checks, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{stem}.npz", **{k: np.stack(v) for k, v in arrays.items()})
    (OUT / f"{stem}.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", action="store_true")
    run(parser.parse_args().noise)
