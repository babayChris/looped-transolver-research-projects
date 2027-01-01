"""Post-training sharing diagnostic on THUML's released Elasticity checkpoint.

This is an independent interpretation of the checkpoint. THUML's public AirCraft
forward has no in_project_fx and cannot load this state dict directly. Calibration
uses the first 32 original training cases only. No weights are optimized.
"""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "runs/sharing/elasticity.pt"
CACHE = ROOT / "data/allocation/cache/elasticity.npz"
OUT = ROOT / "output/test-time-looping/sharing/pretrained"
CHECKPOINT_HASH = "5e3b1c0052bb20acf64b378567c19a50f864dd0f980b52c16680cd36c3b02561"
CACHE_HASH = "fe2c9b1d7c4ecf7528f52f7012b77650e7d0e40efdf64bf3c3991deae544e78f"
PAPER_L2 = 0.0052
DRAWS = (1001, 1002, 1003, 1004)
BATCH = 8
TRAIN_CHECK = 32
DEPTH = 8


def load():
    for path, digest in [(CKPT, CHECKPOINT_HASH), (CACHE, CACHE_HASH)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input: {path}")
    p = torch.load(CKPT, map_location="cpu", weights_only=True)
    if (len(p) != 201 or sum(x.numel() for x in p.values()) != 722889
            or any(x.dtype != torch.float32 or not x.isfinite().all() for x in p.values())):
        raise ValueError("Unexpected checkpoint state")
    return p


def split_state(p):
    """Keep the final readout separate, even though it resides in the last block."""
    outer, layers = {}, [{} for _ in range(DEPTH)]
    for name, value in p.items():
        if name.startswith("blocks."):
            _, index, key = name.split(".", 2)
            if key.startswith(("ln_3.", "mlp2.")):
                if int(index) != DEPTH - 1:
                    raise ValueError("Misplaced readout")
                outer[key] = value
            else:
                layers[int(index)][key] = value
        else:
            outer[name] = value
    shapes = lambda d: {k: v.shape for k, v in d.items()}
    if any(shapes(x) != shapes(layers[0]) for x in layers[1:]):
        raise ValueError("Block schemas differ")
    return outer, layers


def shared_layers(layers, k, mode):
    """Return k blocks. Block i is used at positions i, i+k, ... in the full stack."""
    if k not in (1, 2, 4, 8) or len(layers) != DEPTH:
        raise ValueError("Expected one, two, four or eight unique blocks")
    if mode == "first":
        return layers[:k]
    if mode == "mean":
        return [{name: torch.stack([row[name] for row in layers[i::k]]).mean(0)
                 for name in layers[0]} for i in range(k)]
    raise ValueError("Unknown sharing rule")


def linear(x, params, name):
    return F.linear(x, params[name + ".weight"], params.get(name + ".bias"))


def norm(x, params, name):
    return F.layer_norm(x, (x.shape[-1],), params[name + ".weight"], params[name + ".bias"])


def mlp(x, params, name):
    return linear(F.gelu(linear(x, params, name + ".linear_pre.0")), params, name + ".linear_post")


def attention(x, p, projected, noisy):
    """Use the two separate feature maps present in the published .pt file."""
    def heads(name):
        return linear(x, p, "Attn.in_project_" + name).unflatten(-1, (8, 16)).transpose(1, 2).contiguous()

    routing = heads("x")
    features = heads("fx")
    tau = p["Attn.bias"]
    if projected:
        h = F.gelu(linear(routing, p, "Attn.proj_temperature.0"))
        tau = (tau + F.gelu(linear(h, p, "Attn.proj_temperature.2"))).clamp_min(0.01)
    else:
        # Scalar upper clipping inferred from 51/64 biases clustering just above one.
        tau = tau.clamp(0.01, 1.0)
    logits = linear(routing, p, "Attn.in_project_slice")
    if noisy:
        uniform = torch.rand_like(logits)
        logits = logits - torch.log(-torch.log(uniform + 1e-8) + 1e-8)
    weights = (logits / tau).softmax(-1)
    tokens = (weights.transpose(-1, -2) @ features) / (weights.sum(-2).unsqueeze(-1) + 1e-5)
    q, k, v = [linear(tokens, p, "Attn.to_" + key) for key in "qkv"]
    read = F.scaled_dot_product_attention(q, k, v)
    return linear((weights @ read).transpose(1, 2).flatten(-2), p, "Attn.to_out.0")


def forward(x, outer, layers, projected, noisy):
    z = mlp(x, outer, "preprocess") + outer["placeholder"]
    for index in range(DEPTH):
        layer = layers[index % len(layers)]
        z = z + attention(norm(z, layer, "ln_1"), layer, projected, noisy)
        z = z + mlp(norm(z, layer, "ln_2"), layer, "mlp")
    return linear(norm(z, outer, "ln_3"), outer, "mlp2")


def data(test):
    with np.load(CACHE) as z:
        # The authors use all first 1000 examples for training and global target normalization.
        train_y = torch.from_numpy(np.concatenate([z["train_y"], z["val_y"]]))
        split, n = ("test", 200) if test else ("train", TRAIN_CHECK)
        coords = torch.from_numpy(z[split + "_x"][:n])
        targets = torch.from_numpy(z[split + "_y"][:n])
    if coords.shape != (n, 972, 2) or targets.shape != (n, 972, 1) or train_y.shape != (1000, 972, 1):
        raise ValueError("Mismatched input dimensions")
    return coords, targets, train_y.mean(), train_y.std() + 1e-8


@torch.no_grad()
def score(dataset, outer, layers, *, projected, noisy):
    x, y, mean, std = dataset
    errors = []
    for seed in (DRAWS if noisy else DRAWS[:1]):
        torch.random.default_generator.manual_seed(seed)
        pred = torch.cat([forward(xb, outer, layers, projected, noisy) for xb in x.split(BATCH)])
        e = ((pred * std + mean - y).norm(dim=(1, 2)) / y.norm(dim=(1, 2))).numpy()
        if not np.isfinite(e).all():
            raise ValueError("Nonfinite relative error")
        errors.append(e)
    return np.stack(errors)


def diagnose(outer, layers):
    train = data(False)
    rows = []
    for projected in (False, True):
        for noisy in (False, True):
            e = score(train, outer, layers, projected=projected, noisy=noisy)
            row = dict(projected=projected, noisy=noisy, error=float(e.mean(dtype=np.float64)))
            print(row, flush=True)
            rows.append(row)
    return rows


MODES = {
    "static": dict(projected=False, noisy=False),
    "projected": dict(projected=True, noisy=False),
    "gumbel_control": dict(projected=True, noisy=True),
}


def variants(layers):
    yield "untied", layers
    for mode in ("first", "mean"):
        for k in (4, 2, 1):
            yield f"{mode}_{k}", shared_layers(layers, k, mode)


def check_schema(outer, layers):
    if len(outer) != 9 or len(layers[0]) != 24:
        raise ValueError("Unexpected tensor keys")
    for layer in layers:
        for key, shape in {
            "Attn.bias": (1, 8, 1, 1), "Attn.in_project_x.weight": (128, 128),
            "Attn.in_project_fx.weight": (128, 128), "Attn.in_project_slice.weight": (64, 16),
            "Attn.proj_temperature.0.weight": (64, 16), "Attn.proj_temperature.2.weight": (1, 64),
            "mlp.linear_pre.0.weight": (128, 128),
        }.items():
            if layer[key].shape != shape:
                raise ValueError(f"Unexpected {key} dimensions")
    return dict(
        scalar_temperatures_above_one=sum(int((p["Attn.bias"] > 1).sum()) for p in layers),
        projection_bias_values=sum(v.numel() for p in layers for k, v in p.items()
                                   if k.startswith("Attn.proj_temperature.") and k.endswith(".bias")),
        nonzero_projection_bias_values=sum(int(v.count_nonzero()) for p in layers for k, v in p.items()
                                           if k.startswith("Attn.proj_temperature.") and k.endswith(".bias")),
        fx_x_projections_differ=all(not torch.equal(p["Attn.in_project_x.weight"],
                                                  p["Attn.in_project_fx.weight"]) for p in layers))


def evaluate(mode):
    outer, layers = split_state(load())
    audit = check_schema(outer, layers)
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "diagnose":
        rows = diagnose(outer, layers)
        (OUT / "calibration.json").write_text(json.dumps(
            dict(train_range=[0, TRAIN_CHECK], schema=audit, rows=rows), indent=2) + "\n")
        return
    test = data(True)
    arrays = {}
    for arm, blocks in variants(layers):
        arrays[arm] = score(test, outer, blocks, **MODES[mode])
        print(mode, arm, arrays[arm].mean(dtype=np.float64), flush=True)
    np.savez_compressed(OUT / f"{mode}.npz", **arrays)


def summarize():
    outer, layers = split_state(load())
    calibration = json.loads((OUT / "calibration.json").read_text())
    if calibration["schema"] != check_schema(outer, layers):
        raise ValueError("Calibration state differs from the current checkpoint")
    pp = "https://github.com/thuml/Transolver_plus/blob/d5a23bc734a0ebac56384cf72049a26af9673452"
    vanilla = ("https://github.com/thuml/Transolver/blob/"
               "75e0f67643806a81cd1d3f6adc88dd8c02416fe7/PDE-Solving-StandardBenchmark")
    refs = dict(
        checkpoint="https://drive.google.com/file/d/1VqFxAEM-C83h5GEHEMw7Z7AnCWFrm-2F/view",
        release=pp + "/README.md#L31-L32",
        authors_reply="https://github.com/thuml/Transolver_plus/issues/8#issuecomment-4550999907",
        aircraft_attention=pp + "/models/Transolver_plus.py#L16-L81",
        original_attention=vanilla + "/model/Physics_Attention.py#L6-L56",
        original_model=vanilla + "/model/Transolver_Irregular_Mesh.py",
        original_elasticity=vanilla + "/exp_elas.py",
        paper="https://arxiv.org/html/2502.02414v2#A1.T5")
    metadata = dict(
        description="Exploratory inference-only sharing of THUML's public Elasticity checkpoint.",
        sources=refs, checkpoint_sha256=CHECKPOINT_HASH, cache_sha256=CACHE_HASH, torch=torch.__version__,
        device="cpu", test_indices=[1800, 2000], evaluation_batch=BATCH, gumbel_draws=DRAWS,
        loading="torch.load(weights_only=True, map_location='cpu'). No author scripts executed.",
        architecture="Eight pre-LN blocks, dimension 128, 8 heads, 64 slices, MLP ratio 1. "
                     "Independent routing and feature projections. Preserve the coordinate encoder, "
                     "placeholder and final LayerNorm plus scalar head for all variants.",
        rule="For k distinct blocks at 8 calls, first uses original block t mod k at zero-based call t. "
             "Mean uses the elementwise average of original blocks with the same index modulo k. "
             "All per-block parameters are included. No fitting, matching or recalibration.",
        counts="parameters counts stored scalar values including unused temperature MLP tensors. "
               "active_parameters excludes those only when projection is disabled.",
        primary="static", calibration=calibration,
        reconstruction="Chosen before evaluating the test set using checkpoint structure, source code and "
                       "training rows 0:32. Global output mean and sample SD from rows 0:1000. "
                       "Static uses headwise bias clamped to [0.01,1], deterministic softmax, two projections. "
                       "All 520 temperature-MLP biases are exactly zero and 51/64 head biases exceed one. "
                       "These are clues, not proof of how the release was trained.",
        sensitivities="Projected adds the publicly described temperature MLP to the head bias, lower bound "
                      "0.01. Gumbel control also adds the AirCraft slicing noise using the same random draws "
                      "across all arms. Both keep the two projections in the Elasticity weights. Deterministic "
                      "results are evaluated once because no random numbers are consumed.",
        caveat="The standard-benchmark forward is unavailable. The public AirCraft implementation has one "
               "feature projection and is incompatible with this checkpoint. The noisy control has poor "
               "unmodified accuracy even on training meshes. This tests immediate cyclic substitution in one "
               "trained model. It cannot estimate the performance of training with tied weights.",
        reference_error=PAPER_L2,
        metric="Mean per-case relative L2, in fractions. Changes are candidate minus untied on the same meshes.",
        bootstrap=dict(seed=20261225, reps=5000, method="Paired 95% percentile intervals over test cases only. "
                       "One checkpoint, averaging all draws before resampling. No training-seed uncertainty."))
    rng = np.random.default_rng(20261225)
    w = rng.multinomial(200, np.full(200, 1 / 200), size=5000) / 200
    rows = []
    for mode, opts in MODES.items():
        draws = len(DRAWS) if opts["noisy"] else 1
        with np.load(OUT / f"{mode}.npz") as z:
            baseline = z["untied"].mean(axis=0, dtype=np.float64)
            for name, unique in variants(layers):
                a = z[name]
                if a.shape != (draws, 200) or not np.isfinite(a).all():
                    raise ValueError(f"Invalid scores for {mode} {name}")
                means = a.mean(axis=0, dtype=np.float64)
                diff = means - baseline
                count = sum(t.numel() for d in [outer, *unique] for t in d.values())
                inactive = sum(t.numel() for d in unique for key, t in d.items()
                               if key.startswith("Attn.proj_temperature.") and not opts["projected"])
                rows.append(dict(mode=mode, arm=name, unique=len(unique), calls=DEPTH,
                                 parameters=count, active_parameters=count-inactive,
                                 error=float(means.mean()), median=float(np.median(means)),
                                 error_by_draw=a.mean(axis=1, dtype=np.float64).tolist(),
                                 ci95=np.percentile(w @ means, [2.5, 97.5]).tolist(),
                                 difference=float(diff.mean()),
                                 difference_ci95=np.percentile(w @ diff, [2.5, 97.5]).tolist(),
                                 cases_worse=int((diff > 0).sum())))
    (OUT / "summary.json").write_text(json.dumps(dict(metadata=metadata, rows=rows), indent=2,
                                                  allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("diagnose", *MODES, "summarize", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for phase in (("diagnose", *MODES, "summarize") if args.phase == "all" else [args.phase]):
        if phase == "summarize":
            summarize()
        else:
            evaluate(phase)


if __name__ == "__main__":
    main()
