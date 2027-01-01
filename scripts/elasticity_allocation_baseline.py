"""Evaluate the original HiPRL LinearNO checkpoint on the matched Elasticity cache.

Run with --fetch once to obtain the public checkpoint. The forward below implements
only the published temperature-scaled, pointwise Elasticity variant. It uses no
external source code at runtime and loads only the pinned tensor state dictionary.
"""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.data import sha256
from looped_transolver.looping import build, flops
from scripts.darcy_allocation_baselines import compare, REFERENCE, REPS, SEED
from scripts.recipe_accuracy import weights

REV = "3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269"
REPO = f"https://github.com/HiPRL/LinearNO/blob/{REV}"
CODE = f"{REPO}/Standard_PDE_Benchmark"
FILE_ID = "1C8pqtT9H1CgQgt0hIMOM1JUa_Ofd2335"
DIGEST = "09428b63667b4c6f469ab946cf993c941922bce2073094c125eb5d256072b7c4"
DATA = ROOT / "data/allocation"
CKPT = DATA / "linearno/elas_LinearAttnNeuralOperator.pt"
CACHE = DATA / "cache/elasticity.npz"
ARCHIVE = ROOT / "output/test-time-looping/recipe-scaling/elasticity"
OUT = ROOT / "output/test-time-looping/allocation/elasticity-linearno"


def load_weights(fetch):
    if fetch and not CKPT.exists():
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download"
        tmp = CKPT.with_suffix(".pt.partial")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != DIGEST:
            raise ValueError("Downloaded checkpoint changed")
        tmp.replace(CKPT)
    if sha256(CKPT) != DIGEST:
        raise ValueError("Unexpected checkpoint")
    p = torch.load(CKPT, weights_only=True, map_location="cpu")
    if (len(p) != 145 or sum(t.numel() for t in p.values()) != 585217
            or not all(t.isfinite().all() and t.dtype == torch.float32 for t in p.values())):
        raise ValueError("Unexpected tensor state")
    return p


def predict(coords, params):
    """Official LinearNO Elasticity architecture at the fixed published dimensions."""
    def linear(z, name):
        return F.linear(z, params[name + ".weight"], params.get(name + ".bias"))

    def norm(z, name):
        return F.layer_norm(z, (128,), params[name + ".weight"], params[name + ".bias"])

    def mlp(z, name):
        return linear(F.gelu(linear(z, name + ".linear_pre.0")), name + ".linear_post")

    state = mlp(coords, "preprocess") + params["placeholder"]
    for i in range(8):
        block = f"blocks.{i}"
        attn = block + ".Attn."
        z = linear(norm(state, block + ".ln_1"), attn + "in_project_x")
        z = z.unflatten(-1, (8, 16)).transpose(1, 2)
        q = linear(z, attn + "to_q") / params[attn + "temperature_q"].clamp(.01, 1)
        k = linear(z, attn + "to_k") / params[attn + "temperature_k"].clamp(.01, 1)
        values = linear(z, attn + "to_v")
        pooled = k.softmax(-2).transpose(-1, -2) @ values
        read = (q.softmax(-1) @ pooled).transpose(1, 2).flatten(-2)
        state = state + linear(read, attn + "to_out.0")
        state = state + mlp(norm(state, block + ".ln_2"), block + ".mlp")
    return linear(norm(state, "blocks.7.ln_3"), "blocks.7.mlp2")


def inputs():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    data, cfg = manifest["data"], manifest["config"]
    expected = {"train": [0, 900], "val": [900, 1000], "test": [1800, 2000]}
    if (data["splits"] != expected or sha256(CACHE) != data["sha256"]
            or cfg["seeds"] != [0, 1, 2] or cfg["eval_seeds"] != [1001, 1002, 1003, 1004]):
        raise ValueError("Mismatched archive or split")
    with np.load(CACHE) as z:
        # Official normalization spans all 1000 training responses, including the
        # 100 meshes our LT1 recipe held out for checkpoint selection.
        train = torch.from_numpy(np.concatenate([z["train_y"], z["val_y"]]))
        coords = torch.from_numpy(z["test_x"])
        target = torch.from_numpy(z["test_y"])
    if train.shape != (1000, 972, 1) or coords.shape != (200, 972, 2) or target.shape != (200, 972, 1):
        raise ValueError("Unexpected mesh dimensions")
    with np.load(ARCHIVE / "accuracy.npz") as z:
        tied = z["LF8I/elasticity"][..., cfg["test_counts"].index(8)].astype(np.float64)
    if tied.shape != (3, 200) or not np.isfinite(tied).all() or np.any(tied <= 0):
        raise ValueError("Unexpected LF8I errors")
    return manifest, coords, target, train.mean(), train.std() + 1e-8, tied


@torch.no_grad()
def evaluate(fetch=False):
    manifest, coords, target, mean, std, tied = inputs()
    cfg = manifest["config"]
    p = load_weights(fetch)
    with FlopCounterMode(display=False) as counter:
        singleton = predict(coords[:1], p)
    with torch.random.fork_rng(devices=[]):
        net = build(cfg["arms"]["LF8I"], 0, cfg).eval()
        tied_cost = flops(net, coords[:1], 8)
    out = torch.cat([predict(batch, p) for batch in coords.split(4)])
    torch.testing.assert_close(singleton, out[:1], rtol=5e-5, atol=5e-5)
    pred = out * std + mean
    errors = ((pred - target).norm(dim=(1, 2)) / target.norm(dim=(1, 2))).numpy()
    if errors.shape != (200,) or not np.isfinite(errors).all():
        raise ValueError("Nonfinite results or missing cases")
    # Repeating a single fixed baseline across seed indices resamples only its
    # geometries. It does not introduce additional LinearNO seed variation.
    ext = ("LinearNO", 8)
    results = compare({ext: np.broadcast_to(errors, tied.shape), REFERENCE: tied},
                      weights(3, 200, REPS, SEED))
    baseline = results[ext]
    baseline.pop("seed_errors")
    metadata = dict(
        paper="https://arxiv.org/abs/2511.06294", release=REPO + "/README.md#checkpoint",
        code={f: f"{CODE}/{f}" for f in ["model/LinearAttnNeuralOperator.py", "scripts/LinearNO_Elas.sh",
              "exp_elas.py", "utils/normalizer.py", "utils/testloss.py"]},
        checkpoint=f"https://drive.google.com/file/d/{FILE_ID}/view", checkpoint_sha256=DIGEST,
        checkpoint_hash_source="Pinned on first local download from the official public Drive folder.",
        device="cpu", torch=torch.__version__, cache=manifest["data"], archive=str(ARCHIVE.relative_to(ROOT)),
        accuracy_sha256=sha256(ARCHIVE / "accuracy.npz"), lf8i_device=manifest["device"],
        lf8i_training_seeds=cfg["seeds"], lf8i_eval_seeds=cfg["eval_seeds"],
        target_normalization=dict(mean=float(mean), std=float(std)),
        metric="Mean per-mesh relative L2 on 200 meshes in fractional units. Gain = 1 - LinearNO/LF8I8.",
        bootstrap=dict(seed=SEED, replicates=REPS, coverage=0.95,
                       method="Paired geometry resampling and independent LF8I seed resampling. "
                              "Conditional on one fixed LinearNO checkpoint."),
        flops="PyTorch forward count per mesh per draw. Excludes uncounted elementwise and other operations.",
        caveats=["Official training uses rows 0:1000. LF8I uses 0:900 for fitting and 900:1000 for validation. "
                 "Both evaluate the last 200 meshes, rows 1800:2000.",
                 "The authors' script checks test loss every epoch and saves periodically and at training end. "
                 "Run and seed selection for this public file are unknown. Different training protocols.",
                 "LinearNO is a single deterministic model. LF8I uses three seeds and four stochastic draws "
                 "per seed. This is not a controlled architectural comparison."])
    result = dict(metadata=metadata,
                  linearno=dict(parameters=sum(t.numel() for t in p.values()),
                                flops=int(counter.get_total_flops()), **baseline),
                  lf8i8=dict(parameters=net.unique_parameters(), flops=tied_cost, **results[REFERENCE]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "results.npz", indices=np.arange(1800, 2000), pred=pred.numpy(),
                        linearno=errors, lf8i8=tied)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["linearno"], result["lf8i8"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download the pinned official weights if absent")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.fetch)
