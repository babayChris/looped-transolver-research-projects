"""Evaluate frozen PDE allocation rules on locally saved four-option language traces.

Run from the project root after tracing with
    python -m looped_transolver.language_allocation --models ouro huginn

The first row of each sample array is the observed value. Other rows are
paired bootstrap replicates, including new within-sample ranks and allocations.
The transfer weights are never refitted on language data.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import log_softmax

from . import allocation as policy

BASE = Path(__file__).resolve().parents[1] / "output/test-time-looping/allocation"
MODELS = ("ouro", "huginn")
TASKS = ("addition", "relations")
DEPTHS = (4, 8, 12, 16, 32)
DECISIONS = (4, 8, 16)
METRICS = ("loss", "accuracy", "entropy", "wrong_to_right", "right_to_wrong",
           "improved", "worsened", "loops")
FLOOR = 1e-12


def load_traces(path, task_size=256):
    """Canonicalize row order so the same draw selects the same IDs across models."""
    n = len(TASKS) * task_size
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in ("states", "raw", "logits", "depths", "task", "id", "answer")}
    for key in ("task", "id"):
        data[key] = data[key].astype(str)
    if not np.array_equal(data.pop("depths"), DEPTHS):
        raise ValueError(f"{path}: unexpected readout depths")
    if any(data[k].shape != (n,) for k in ("id", "task", "answer")):
        raise ValueError(f"{path}: expected {n} prompt IDs, tasks and answers")
    if len(set(data["id"])) != n or any(not key for key in data["id"]):
        raise ValueError(f"{path}: duplicate or empty prompt IDs")
    if data["answer"].dtype.kind not in "iu" or task_size % 4:
        raise ValueError(f"{path}: expected integer answer labels and balanced tasks")
    for task in TASKS:
        labels = data["answer"][data["task"] == task]
        if any(np.count_nonzero(labels == j) != task_size // 4 for j in range(4)):
            raise ValueError(f"{path}: unexpected task sizes or unbalanced labels in {task}")
    if data["logits"].shape != (n, len(DEPTHS), 4) or not np.isfinite(data["logits"]).all():
        raise ValueError(f"{path}: invalid four-option logits")
    for key in ("states", "raw"):
        a = data[key]
        if a.shape != (n, 32, 5) or not np.isfinite(a[..., [0, 1, 2, 4]]).all() or (a[..., :3] < 0).any():
            raise ValueError(f"{path}: invalid {key} measurements")
    order = np.argsort(data["id"])
    return {k: v[order] for k, v in data.items()}


def readouts(logits, answer):
    """Per-prompt [NLL in nats, correctness, entropy in nats] at each depth."""
    logp = log_softmax(np.asarray(logits, dtype=np.float64), axis=-1)
    loss = -np.take_along_axis(logp, answer[:, None, None], axis=-1)[..., 0]
    correct = logp.argmax(-1) == answer[:, None]
    entropy = -(np.exp(logp) * logp).sum(-1)
    return dict(zip(DEPTHS, np.stack([loss, correct, entropy], -1).transpose(1, 0, 2)))


def resamples(size, reps, rng):
    if size % 2:
        raise ValueError("Half allocation requires even task sizes")
    draws = rng.integers(size, size=(reps + 1, size), dtype=np.int32)
    draws[0] = np.arange(size)
    return draws


def outcomes(start, end, loops):
    a, b = start[:, 1], end[:, 1]
    return np.column_stack([end, (1 - a) * b, a * (1 - b), end[:, 0] < start[:, 0],
                            end[:, 0] > start[:, 0], np.full(len(start), loops)])


def evaluate_group(trace, values, ids, k, frozen, draws, chunk=128):
    """Score one task at one boundary. Return paired metrics plus observed choices."""
    features = policy.features(trace[:, :k], k)
    hashes = policy.case_hashes(ids)
    start, end = values[k], values[2*k]
    base, extended = outcomes(start, start, k), outcomes(start, end, 2*k)
    delta = extended - base
    fixed = outcomes(start, values[12], 12) if k == 8 else None
    gain = start[:, 0] - end[:, 0]
    results, choices = {}, {}
    for begin in range(0, len(draws), chunk):
        ix = draws[begin:begin + chunk]
        # Scores for the three transfer policies use only early trajectory
        # measurements. True gains enter only the two oracle comparisons.
        scores = policy.score_features(features[ix], k, frozen)
        scores.update(entropy=start[ix, 2], oracle=gain[ix])
        masks = {name: policy.select_half(score, hashes[ix]) for name, score in scores.items()}
        masks["best_of"] = gain[ix] > 0
        n = ix.shape[1]
        if begin == 0:
            choices.update({f"{s}_score": x[0] for s, x in scores.items()})
            choices.update({s: x[0].astype(int) for s, x in masks.items()})
        stop = base[ix].mean(axis=1)
        extra = delta[ix]
        point = {"stop": stop, "double": extended[ix].mean(axis=1)}
        point["random"] = (point["stop"] + point["double"]) / 2
        if fixed is not None:
            point["fixed"] = fixed[ix].mean(axis=1)
        for key, mask in masks.items():
            point[key] = stop + np.einsum("bc,bcm->bm", mask, extra) / n
        for key, item in point.items():
            if key not in results:
                results[key] = np.empty((len(draws), len(METRICS)))
            results[key][begin:begin + len(ix)] = item
    return results, choices


def interval(samples):
    lo, hi = np.percentile(samples[1:], [2.5, 97.5])
    return {"point": float(samples[0]), "low": float(lo), "high": float(hi)}


def judge(changes):
    controls = [changes["random"], changes["current"]]
    if all(v["low"] > 0 for v in controls):
        return "supported"
    if any(v["high"] <= 0 for v in controls):
        return "contradicted"
    return "unresolved"


def summarize(samples):
    cell = {m: {name: interval(arr[:, j]) for name, arr in samples.items()}
            for j, m in enumerate(METRICS)}
    cell["change"] = {name: interval(arr[:, 0] - samples["slopes"][:, 0])
                      for name, arr in samples.items()}
    cell["gain_vs_stop"] = {name: interval(samples["stop"][:, 0] - arr[:, 0])
                            for name, arr in samples.items()}
    cell["decision"] = judge(cell["change"])
    cell["entropy_win_fraction_resamples"] = float(np.mean(
        samples["entropy"][1:, 0] < samples["slopes"][1:, 0]))
    if "fixed" in samples:
        cell["beats_fixed_and_stop"] = all(cell["change"][key]["point"] > 0 for key in ("fixed", "stop"))
    return cell


def pool(groups):
    """Task means use the same repetition index and equal weight at every draw."""
    return {key: np.mean([g[key] for g in groups], axis=0) for key in groups[0]}


def diagnostics(trace):
    """Distribution of per-prompt slopes, independent of all policy fitting and scoring."""
    beta = policy.beta_window(trace, start=17, end=32)
    s, u, d = (trace[..., j] for j in (0, 1, 2))
    return {"beta_17_32": dict(zip(("min", "p05", "q25", "median", "q75", "p95", "max"),
                                   np.percentile(beta, [0, 5, 25, 50, 75, 95, 100]).tolist())),
            "steps": int(s.size),
            "below_floor": {k: int(np.count_nonzero(v < FLOOR)) for k, v in
                            (("state", s), ("update", u), ("relative", d), ("cosine_denominator", s*u))}}


def overhead(trace, ids, frozen):
    """Time host-side postprocessing only, with measured norms already available."""
    hashes = policy.case_hashes(ids)
    times = []
    for repeat in range(31):
        start = perf_counter()
        scores = policy.score_features(policy.features(trace[:, :8], 8), 8, frozen)
        policy.select_half(scores["slopes"], hashes)
        if repeat:
            times.append(1000 * (perf_counter() - start))
    return float(np.median(times))


def analyze_model(name, data, frozen, draws):
    rows = []
    metrics = readouts(data["logits"], data["answer"])
    model = {"depths": {}, "diagnostics": {}, "states": {}, "raw": {}, "cpu_policy_ms_per_task": {}}
    groups = {t: np.flatnonzero(data["task"] == t) for t in TASKS}
    for task, ix in {**groups, "pooled": np.arange(len(data["id"]))}.items():
        model["depths"][task] = {
            "always_first_accuracy": float(np.mean(data["answer"][ix] == 0)),
            **{str(k): {m: float(arr[ix, j].mean()) for j, m in enumerate(METRICS[:3])}
               for k, arr in metrics.items()}}
        model["diagnostics"][task] = {mode: diagnostics(data[mode][ix]) for mode in ("states", "raw")}
        if task != "pooled":
            model["cpu_policy_ms_per_task"][task] = overhead(data["states"][ix], data["id"][ix], frozen)
    for mode in ("states", "raw"):
        for k in DECISIONS:
            paired, cells = [], {}
            for task, ix in groups.items():
                values = {s: a[ix] for s, a in metrics.items()}
                samples, choices = evaluate_group(data[mode][ix], values, data["id"][ix],
                                                   k, frozen, draws[task])
                paired.append(samples)
                cells[task] = summarize(samples)
                for j, i in enumerate(ix):
                    rows.append({"model": name, "boundary": mode, "k": k, "task": task,
                                 "id": data["id"][i], "answer": int(data["answer"][i]),
                                 "start_label": int(data["logits"][i, DEPTHS.index(k)].argmax()),
                                 "end_label": int(data["logits"][i, DEPTHS.index(2*k)].argmax()),
                                 "start_loss": values[k][j, 0], "end_loss": values[2*k][j, 0],
                                 **{a: scores[j] for a, scores in choices.items()}})
            cells["pooled"] = summarize(pool(paired))
            model[mode][str(k)] = cells
    primary = model["states"]["8"]
    model["decision"] = primary["pooled"]["decision"]
    model["beats_fixed_and_stop"] = primary["pooled"]["beats_fixed_and_stop"]
    model["entropy_task_wins_vs_slopes"] = sum(primary[t]["change"]["entropy"]["point"] < 0 for t in TASKS)
    return model, rows


def policy_rows(models):
    for name, model in models.items():
        for mode in ("states", "raw"):
            for k, groups in model[mode].items():
                for task, cell in groups.items():
                    for rule in cell["loss"]:
                        row = {"model": name, "boundary": mode, "k": k, "task": task, "policy": rule}
                        for m in (*METRICS, "change", "gain_vs_stop"):
                            for field, value in cell[m][rule].items():
                                row[m if field == "point" else f"{m}_{field}"] = value
                        yield row


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(base, models=MODELS, reps=5000, seed=20261225, task_size=256):
    frozen_path = base / "pde/frozen.json"
    frozen = json.loads(frozen_path.read_text())
    rng = np.random.default_rng(seed)
    draws = {t: resamples(task_size, reps, rng) for t in TASKS}
    output = base / "language"
    paths = {m: base / m / "traces.npz" for m in models}
    datasets = {m: load_traces(path, task_size) for m, path in paths.items()}
    first = next(iter(datasets.values()))
    for data in datasets.values():
        if not all(np.array_equal(data[k], first[k]) for k in ("id", "task", "answer")):
            raise ValueError("Models must use the same prompt IDs, tasks and answers")
    results, rows = {}, []
    for m, data in datasets.items():
        results[m], choices = analyze_model(m, data, frozen, draws)
        rows.extend(choices)
    if any(v["decision"] == "contradicted" for v in results.values()):
        decision = "contradicted"
    elif set(models) == set(MODELS) and all(v["decision"] == "supported" for v in results.values()):
        decision = "supported"
    else:
        decision = "unresolved"
    summary = {"models": results, "language_decision": decision,
               "metadata": {"bootstrap_reps": reps, "bootstrap_seed": seed, "task_size": task_size,
                            "sha256": {str(p.relative_to(base)): sha256(p.read_bytes()).hexdigest()
                                       for p in [frozen_path, *paths.values()]},
                            "primary": "states at 8 to 16, pooled equally across tasks",
                            "change": "mean loss of named policy minus slopes, positive favors slopes",
                            "gain_vs_stop": "mean loss at starting depth minus named policy",
                            "units": "natural-log loss and entropy, fractions of prompts, loops",
                            "intervals": "paired 95% percentile, task-stratified prompt resampling, "
                                         "ranks and selections recomputed with frozen coefficients",
                            "random": "expectation over uniform half allocation",
                            "oracle": "highest true loss reductions subject to the half budget",
                            "best_of": "lower per-prompt loss at either endpoint, no budget constraint",
                            "cpu_policy_ms_per_task": "median of 30 warmed host calls for all feature "
                                                      "and score calculations plus slopes selection, "
                                                      "excludes model tracing, readout and ID hashing"}}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "choices.csv", rows)
    write_csv(output / "policies.csv", list(policy_rows(results)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    summary = run(args.base, args.models)
    print("Language decision:", summary["language_decision"])
    for name, result in summary["models"].items():
        print(name, result["decision"], json.dumps(result["states"]["8"]["pooled"]["change"]))


if __name__ == "__main__":
    main()
