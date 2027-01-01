"""Stage A of docs/test-time-looping/compute-allocation.md and frozen scoring for Stage B.

Run with `python -m looped_transolver.allocation` from the repository root.
Each score is a function of the carried state through the decision depth, within
a batch of comparable cases. Ground truth is used only for fitting and scoring outcomes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1] / "output/test-time-looping"
SOURCE = ROOT / "recipe-scaling"
DEST = ROOT / "allocation/pde"
FAMILIES = {"darcy8": ("c4_g33", "c32_g33"), "elasticity": ("elasticity",), "pipe33": ("pipe33",)}
ARMS = ("LF4", "LF4I", "LR", "LRI", "LF8I")
MODES = ("noise_off", "noise_on")
DEPTHS = (8, 4, 16)
COLUMNS = {"current": [0, 1], "slopes": [0, 1, 2, 3], "beta": [0, 1, 4]}
POLICIES = ("stop", "fixed", "double", "random", "current", "beta", "slopes", "oracle")
FIELDS = ["state_norm_before_step", "update_norm", "relative_update", "relative_error", "cosine"]
FLOOR = 1e-12
RIDGE = 0.01
BOOT_SEED = 20261225


def _slopes(traces, start, end):
    # Reductions over the original hidden vectors are float32 in the tracer.
    # Regress their logged, scalar summaries in float64.
    if not 1 <= start < end <= traces.shape[-2]:
        raise ValueError("insufficient observations for slope window")
    log_k = np.log(np.arange(start, end + 1))
    log_k -= log_k.mean()
    norms = np.asarray(traces[..., start - 1:end, :2], dtype=np.float64)
    if not np.isfinite(norms).all() or (norms < 0).any():
        raise ValueError("expected nonnegative finite state and update norms")
    return np.einsum("...tf,t->...f", np.log(np.maximum(norms, FLOOR)), log_k / (log_k @ log_k))


def beta_window(traces, start=17, end=32):
    """Descriptive beta over inclusive one-based endpoints, one value per case."""
    slopes = _slopes(traces, start, end)
    return slopes[..., 0] - slopes[..., 1]


def features(traces, k):
    """Map [..., cases, steps, 5] to [..., cases, 5] without accessing loss or future steps."""
    if k not in DEPTHS or traces.ndim < 3 or traces.shape[-1] != 5:
        raise ValueError("expected [..., cases, steps, 5] and k in {4, 8, 16}")
    slopes = _slopes(traces, k // 2, k)
    alpha, gamma = slopes[..., 0], slopes[..., 1]
    d = np.asarray(traces[..., k - 1, 2], dtype=np.float64)
    c = traces[..., k - 1, 4]
    if not np.isfinite(d).all() or (d < 0).any() or not np.isfinite(c).all():
        raise ValueError("invalid current update or alignment")
    return np.stack([np.log(np.maximum(d, FLOOR)), c, alpha, gamma, alpha - gamma], axis=-1)


def center_ranks(x, axis=-2):
    """Centered within-group midranks. Constant columns map to zero."""
    return (rankdata(x, axis=axis, method="average") - 0.5) / x.shape[axis] - 0.5


def _score(ranks, coefficients):
    return {p: np.einsum("...f,...f->...", ranks[..., cols], np.asarray(coefficients[p]))
            for p, cols in COLUMNS.items()}


def score_features(raw, k, frozen):
    """Rank the raw features within each batch, then apply the locked Stage A coefficients."""
    return _score(center_ranks(raw), frozen["coefficients"][str(k)])


def score_group(traces, k, frozen):
    """Return current, slopes and beta scores for one homogeneous group of traces."""
    return score_features(features(traces, k), k, frozen)


def case_hashes(case_ids):
    """Deterministic label-independent tiebreaker for each case ID."""
    return np.array([int.from_bytes(hashlib.sha256(str(i).encode("utf-8")).digest()[:8], "big")
                     for i in case_ids], dtype=np.uint64)


def select_half(scores, hashes):
    """Select higher scores first. Prefer the lower hash in a tie, including in bootstrap batches."""
    scores = np.asarray(scores)
    if scores.shape[-1] % 2 or not np.isfinite(scores).all():
        raise ValueError("finite scores and an even batch size are required")
    order = np.lexsort((np.broadcast_to(hashes, scores.shape), -scores), axis=-1)
    mask = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(mask, order[..., :scores.shape[-1] // 2], True, axis=-1)
    return mask


def top_half(scores, case_ids):
    return select_half(scores, case_hashes(case_ids))


def moments(ranks):
    """Family moments, averaging equally across settings, recipes, seeds and cases."""
    x = ranks.reshape(len(ranks), -1, 6)
    return x.swapaxes(1, 2) @ x / x.shape[1]


def fit(family_moments):
    """Solve three ridge objectives, once per paired bootstrap replicate."""
    if not family_moments:
        raise ValueError("empty training fold")
    m = np.mean(list(family_moments), axis=0)
    result = {}
    for p, cols in COLUMNS.items():
        lhs = m[:, cols][:, :, cols] + RIDGE * np.eye(len(cols))
        rhs = m[:, cols, 5]
        result[p] = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return result


def group_keys(family):
    return [f"{arm}/{level}" for level in FAMILIES[family] for arm in ARMS]


def read_traces(source):
    """Shape by family is [seed, case, mode, group, step, field]. Only 32 steps are needed."""
    traces, hashes = {}, {}
    for family in FAMILIES:
        pair = []
        for mode, filename in zip(MODES, ("traces.npz", "traces_noise.npz")):
            path = source / family / filename
            meta = json.loads(path.with_suffix(".json").read_text())
            expected = dict(fields=FIELDS, dimensions=["seed", "case", "step", "field"],
                            seeds=[0, 1, 2], cases=list(range(32)), noise=mode == "noise_on",
                            draw=1001 if mode == "noise_on" else None)
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError(f"trace metadata mismatch for {path}")
            hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as arrays:
                keys = group_keys(family)
                if set(arrays.files) != set(keys):
                    raise ValueError(f"unexpected groups in {path}")
                values = np.stack([arrays[key][:, :, :32] for key in keys], axis=2)
            if values.shape != (3, 32, len(keys), 32, 5) or not np.isfinite(values).all():
                raise ValueError(f"incomplete trace set in {path}")
            pair.append(values)
        traces[family] = np.stack(pair, axis=2)
    return traces, hashes


def prepare(traces, k):
    """Raw five features, gain, and losses at k, 1.5k and 2k. No pooling before resampling."""
    out = {}
    for family, x in traces.items():
        loss = x[..., [k - 1, 3*k//2 - 1, 2*k - 1], 3].astype(float)
        gain = loss[..., 0:1] - loss[..., 2:3]
        out[family] = np.concatenate((features(x, k), gain, loss), axis=-1)
    return out


def sample(data, indices):
    """Preserve pairing of a geometry across recipes, seeds, both modes and both Darcy contrasts."""
    groups = {}
    for name, values in data.items():
        seeds, cases = indices[name]
        # [bootstrap, mode, group, seed, case, feature]
        draws = values[seeds[:, :, None], cases[:, None, :]].transpose(0, 3, 4, 1, 2, 5)
        # Only the noise-free trajectory contributes to fitting.
        ranks = center_ranks(draws[..., :6])
        groups[name] = (moments(ranks[:, 0]), ranks[..., :5], draws[..., 6:], cases)
    return groups


def original_indices(seeds=(0, 1, 2)):
    return {name: (np.array([seeds]), np.arange(32)[None, :]) for name in FAMILIES}


def bootstrap_indices(reps):
    rng = np.random.default_rng(BOOT_SEED)
    return {name: (rng.integers(3, size=(reps, 3)), rng.integers(32, size=(reps, 32)))
            for name in FAMILIES}


def coefficients_for_transfer(data):
    """All-family fit uses only the clean training features and labels, never language outcomes."""
    groups = sample(data, original_indices())
    weights = fit([g[0] for g in groups.values()])
    return {key: vector[0].tolist() for key, vector in weights.items()}


def freeze(all_data, hashes):
    return {
        "protocol": "docs/test-time-looping/compute-allocation.md",
        "training": "Noise-free Transolver traces. Equal family weights, then equal groups.",
        "inputs_sha256": hashes, "ridge_penalty": RIDGE, "floor": FLOOR,
        "fields": FIELDS, "features": ["log_d", "cosine", "alpha", "gamma", "beta"],
        "columns": COLUMNS, "window": "inclusive k/2 through k, beta = alpha - gamma",
        "rank": "(average 1-based rank - 0.5) / group size - 0.5",
        "selection": "Highest half. Break ties by ascending first 8 bytes of SHA-256 of UTF-8 case ID.",
        "coefficients": {str(k): coefficients_for_transfer(all_data[k]) for k in DEPTHS},
    }


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def freeze_run(source, out):
    traces, hashes = read_traces(source)
    all_data = {k: prepare(traces, k) for k in DEPTHS}
    frozen = freeze(all_data, hashes)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "frozen.json"
    if path.exists():
        if frozen != json.loads(path.read_text()):
            raise ValueError(f"refusing to replace different frozen scores in {path}")
    else:
        write_json(path, frozen)
    print(f"Frozen coefficients: {path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
    return traces, all_data, frozen


def predict_fold(groups, family):
    """Train on the other families and evaluate on both modes of the excluded family."""
    coef = fit([g[0] for name, g in groups.items() if name != family])
    _, ranks, losses, ids = groups[family]
    scores = _score(ranks, {p: a[:, None, None, None, None, :] for p, a in coef.items()})
    return coef, scores, losses, ids


def evaluate(data, indices, save=None):
    """Return [replicate, mode, group, metric, policy] arrays by held-out family.

    Metric 0 is mean loss, metric 1 the fraction of inputs improving over stopping.
    Uniform allocation is evaluated in expectation. Ranking is per seed, never
    across checkpoints or across contrasts.
    """
    groups = sample(data, indices)
    heldout = {}
    for name in FAMILIES:
        coefs, scores, losses, ids = predict_fold(groups, name)
        stop, fixed, double = np.moveaxis(losses, -1, 0)
        tie = case_hashes(range(32))[ids][:, None, None, None, :]
        scores["oracle"] = stop - double
        chosen = {key: select_half(v, tie) for key, v in scores.items()}
        expected = (stop + double) / 2
        outcomes = {"stop": stop, "fixed": fixed, "double": double, "random": expected}
        outcomes.update({p: np.where(mask, double, stop) for p, mask in chosen.items()})
        mean_loss = np.stack([outcomes[p].mean((-1, -2)) for p in POLICIES], -1)
        better = np.stack([(outcomes[p] < stop).mean((-1, -2)) for p in POLICIES], -1)
        better[..., POLICIES.index("random")] = better[..., POLICIES.index("double")] / 2
        heldout[name] = np.stack([mean_loss, better], axis=-2)

        if save is not None:
            # Point estimates, with a single leading replicate. Keep the case-level
            # assignments for replay and paired differences against the candidate.
            save["coefficients"][name] = {p: a[0].tolist() for p, a in coefs.items()}
            store = save["arrays"]
            for i, key in enumerate(group_keys(name)):
                for j, mode in enumerate(MODES):
                    prefix = f"{mode}/{key}/"
                    for p in POLICIES:
                        raw = outcomes[p][0, j, i]
                        store[prefix + "loss/" + p] = raw
                        store[prefix + "reduction_vs_slopes/" + p] = raw - outcomes["slopes"][0, j, i]
                    for p in scores:
                        store[prefix + "score/" + p] = scores[p][0, j, i]
                        store[prefix + "continue/" + p] = chosen[p][0, j, i]
    return heldout


def pool(heldout):
    """Normalize loss per recipe and setting before averaging recipes, settings and PDEs."""
    families = []
    for a in heldout.values():
        denom = a[..., 0, :1]
        if (denom <= 0).any():
            raise ValueError("cannot normalize by nonpositive stop loss")
        normalized = np.stack([a[..., 0, :] / denom, a[..., 1, :]], axis=-2)
        families.append(normalized.mean(axis=2))
    return np.mean(families, axis=0)


def partition(heldout):
    """Return pooled normalized metrics and native metrics at each requested resolution."""
    out = {"pooled": pool(heldout)}
    for name, array in heldout.items():
        out[f"families/{name}"] = array.mean(axis=2)
        for index, level in enumerate(FAMILIES[name]):
            window = slice(index * len(ARMS), (index + 1) * len(ARMS))
            out[f"settings/{level}"] = array[:, :, window].mean(axis=2)
        for index, key in enumerate(group_keys(name)):
            out[f"cells/{key}"] = array[:, :, index]
    return out


def describe(values):
    """Combine the original sample and paired bootstrap replicates at one resolution."""
    losses = values[:, 0]
    slopes = losses[:, POLICIES.index("slopes")]
    oracle = losses[:, POLICIES.index("oracle")]
    stats = {
        "loss": losses,
        "reduction_vs_slopes": losses - slopes[:, None],
        "fraction_improved_vs_stop": values[:, 1],
    }
    out = {}
    for metric, draws in stats.items():
        ci = np.percentile(draws[1:], (2.5, 97.5), axis=0)
        out[metric] = {p: {"point": float(draws[0, i]), "low": float(ci[0, i]), "high": float(ci[1, i])}
                       for i, p in enumerate(POLICIES)}
    advantage = losses[:, POLICIES.index("random")] - oracle
    lo, hi = np.percentile(advantage[1:], [2.5, 97.5])
    out["oracle_advantage_over_random"] = dict(point=float(advantage[0]), low=float(lo), high=float(hi))
    out["fraction_benefiting_from_doubling"] = out["fraction_improved_vs_stop"]["double"]
    return out


def report(heldout):
    result = {mode: {} for mode in MODES}
    for key, values in partition(heldout).items():
        for i, mode in enumerate(MODES):
            stats = describe(values[:, i])
            if key == "pooled":
                result[mode][key] = stats
            else:
                scope, name = key.split("/", 1)
                result[mode].setdefault(scope, {})[name] = stats
    return result


def data_diagnostics(traces):
    out = {}
    for i, mode in enumerate(MODES):
        out[mode] = {}
        for name, values in traces.items():
            for j, key in enumerate(group_keys(name)):
                x = values[:, :, i, j]
                beta = beta_window(x)
                if not np.isfinite(x).all():
                    raise ValueError(f"nonfinite input for {key}")
                s, u, d = (x[..., a].astype(float) for a in range(3))
                out[mode][key] = {
                    "beta_17_32": dict(mean=float(beta.mean()), std=float(beta.std()),
                                       percentiles_5_25_50_75_95=np.percentile(beta, [5, 25, 50, 75, 95]).tolist()),
                    "floor_hits_steps_1_32": {k: int(np.count_nonzero(v < FLOOR))
                                            for k, v in (("s", s), ("u", u), ("d", d), ("s*u", s*u))},
                }
    return out


def overhead(traces, frozen):
    """CPU policy time on recorded state summaries. No backbone, tracing or transfer time."""
    times = []
    hashes = case_hashes(range(32))
    for views in traces.values():
        for group in range(views.shape[3]):
            for seed in range(3):
                batch = views[seed, :, 0, group, :8]
                for i in range(6):
                    start = time.perf_counter()
                    scores = score_group(batch, 8, frozen)
                    select_half(scores["slopes"], hashes)
                    if i:
                        times.append(1000 * (time.perf_counter() - start))
    return {
        "description": ("CPU time for slopes, ranks, all three frozen scores and one top-half selection "
                        "on precomputed state summaries. Excludes network, tracing, ID hashing and data transfer."),
        "cases_per_call": 32, "depth": 8, "timed_calls": len(times),
        "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
    }


def analyze_depth(data, k, reps, batch, out):
    save = {"coefficients": {}, "arrays": {}}
    t0 = time.perf_counter()
    point = evaluate(data, original_indices(), save)
    elapsed = time.perf_counter() - t0
    np.savez_compressed(out / f"decisions_{k}.npz", **save["arrays"])

    sensitivity = {}
    for seed in range(3):
        remaining = tuple(s for s in range(3) if s != seed)
        estimates = pool(evaluate(data, original_indices(remaining)))[0]
        sensitivity[str(seed)] = {}
        for j, mode in enumerate(MODES):
            losses = estimates[j, 0]
            sensitivity[str(seed)][mode] = {
                "loss": dict(zip(POLICIES, losses.tolist())),
                "reduction_vs_slopes": dict(zip(POLICIES, (losses - losses[POLICIES.index("slopes")]).tolist())),
            }

    indices = bootstrap_indices(reps)
    estimates = {family: [point[family]] for family in FAMILIES}
    for i in range(0, reps, batch):
        idx = {f: (seeds[i:i+batch], cases[i:i+batch]) for f, (seeds, cases) in indices.items()}
        for f, rows in evaluate(data, idx).items():
            estimates[f].append(rows)
    result = report({f: np.concatenate(rows) for f, rows in estimates.items()})
    result.update(fold_coefficients=save["coefficients"], drop_seed_pooled=sensitivity)
    reductions = result["noise_off"]["pooled"]["reduction_vs_slopes"]
    result["beats_random_and_current"] = all(reductions[p]["low"] > 0 for p in ("random", "current"))
    result["lower_mean_than_fixed_and_stop"] = all(reductions[p]["point"] > 0 for p in ("fixed", "stop"))
    print(f"k={k} point analysis {elapsed:.4f}s, total {time.perf_counter() - t0:.2f}s", flush=True)
    print(json.dumps(reductions), flush=True)
    return result


def run(source, out, reps=5000, batch=16):
    traces, all_data, frozen = freeze_run(source, out)
    write_json(out / "overhead.json", overhead(traces, frozen))
    summary = {
        "metadata": {
            "protocol": frozen["protocol"], "primary_depth": 8, "primary_mode": "noise_off",
            "trace_hashes": frozen["inputs_sha256"],
            "coefficients_sha256": hashlib.sha256((out / "frozen.json").read_bytes()).hexdigest(),
            "seeds": [0, 1, 2], "case_ids": list(range(32)),
            "folds": {name: {"fit": [d for d in FAMILIES if d != name], "heldout": group_keys(name)}
                      for name in FAMILIES},
            "bootstrap": {"replicates": reps, "rng_seed": BOOT_SEED, "coverage": 0.95,
                          "method": "Paired seed and geometry resampling within family, midranks and ridge refit "
                                    "in each replicate. Frozen noise-free folds scored on noise draw 1001."},
            "units": ("Native mean per-case relative L2 in cells, settings and families. Pooled losses divide "
                      "within each recipe and test setting by its mean stop loss over cases and seeds, then average "
                      "equally over recipes and settings within family, then families."),
            "reduction_vs_slopes": "Comparator loss minus slopes loss. Positive favors the slope model.",
            "fraction_improved_vs_stop": ("Fraction of all cases with strictly lower loss than stopping at k. "
                                          "Uniform half allocation uses its expected fraction."),
            "policy_depths": {"stop": "k", "fixed": "1.5k", "double": "2k",
                              "other": "k or 2k for exactly half the group each. Random is evaluated in expectation."},
            "decisions": ("decisions_K.npz arrays are [seed,case]. Keys mode/arm/setting/metric/policy. "
                          "Continue true means allocate the extra K steps."),
        },
        "diagnostics": data_diagnostics(traces),
        "depths": {str(k): analyze_depth(all_data[k], k, reps, batch, out) for k in DEPTHS},
    }
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    run(args.source, args.output, batch=args.batch)
