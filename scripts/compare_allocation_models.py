"""Paired frozen question comparisons, using the saved traces without model weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_softmax, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looped_transolver import language_allocation as lang

METRICS = ("loss", "accuracy", "entropy")


def block_gflops(cfg, steps):
    """Forward projections per input token, with a multiply and add counted separately."""
    d = cfg.get("hidden_size", cfg.get("n_embd"))
    heads = cfg.get("num_attention_heads", cfg.get("n_heads"))
    attention = 2 * d * cfg["head_dim"] * (heads + cfg["num_key_value_heads"])
    mlp = 3 * d * cfg["intermediate_size"]
    if "n_layers_in_recurrent_block" in cfg:  # Huginn prelude and coda execute once
        layers = (cfg["n_layers_in_prelude"] + cfg["n_layers_in_coda"]
                  + cfg["n_layers_in_recurrent_block"] * steps)
        adapter = 2 * d * d * steps
    else:
        layers = cfg["num_hidden_layers"] * steps
        adapter = 0
    return 2e-9 * ((attention + mlp) * layers + adapter)


def metrics(logp, labels):
    if logp.shape != (len(labels), 4) or not np.isfinite(logp).all():
        raise ValueError("Invalid log probabilities")
    return np.column_stack((-logp[np.arange(len(labels)), labels], logp.argmax(1) == labels,
                            -(np.exp(logp) * logp).sum(1)))


def tie_credit(lp, labels):
    winners = lp == lp.max(axis=-1, keepdims=True)
    counts = winners.sum(axis=-1)
    return counts > 1, winners[np.arange(len(labels)), labels] / counts


def dense_readouts(z):
    whole = z["rotated_logits"]
    if whole.shape != (len(z["answer"]), 4, 4) or not np.array_equal(whole[:, 0], z["logits"]):
        raise ValueError("Identity rotation must match single pass")
    lp = log_softmax(whole.astype(np.float64), axis=-1)
    avg = logsumexp(lp, axis=1) - np.log(4)
    return {"once": metrics(lp[:, 0], z["answer"]), "rotated": metrics(avg, z["answer"])}


def breakdown(name, data, reference):
    """Descriptive fixed-setting scores and answer position frequencies by difficulty."""
    scores = data["logits"].astype(np.float64)
    if scores.ndim == 3:
        settings = {str(k): log_softmax(scores[:, j], -1) for j, k in enumerate(lang.DEPTHS)}
    else:
        lp = log_softmax(data["rotated_logits"].astype(np.float64), axis=-1)
        settings = {"once": log_softmax(scores, -1), "rotated": logsumexp(lp, axis=1) - np.log(4)}
    for key, lp in settings.items():
        values = metrics(lp, reference["answer"])
        ties, credit = tie_credit(lp, reference["answer"])
        for task in lang.TASKS:
            mask = reference["task"] == task
            for bucket in ["all", *np.unique(reference["bucket"][mask])]:
                ix = mask if bucket == "all" else mask & (reference["bucket"] == bucket)
                counts = np.bincount(lp[ix].argmax(1), minlength=4)
                yield dict(model=name, setting=key, task=task, bucket=bucket, n=int(ix.sum()),
                           **dict(zip(METRICS, values[ix].mean(0))),
                           ties=int(ties[ix].sum()), fractional_accuracy=float(credit[ix].mean()),
                           **dict(zip("ABCD", counts)))


def verify_rows(z, reference):
    order = np.argsort(z["id"])
    for key in ("id", "task", "answer", "bucket"):
        if not np.array_equal(z[key][order], reference[key]):
            raise ValueError(f"Prompt mismatch: {key}")
    return order


def load(path, reference):
    manifest = json.loads((path / "manifest.json").read_text())
    file = path / "traces.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["trace_sha256"]:
        raise ValueError(f"Digest mismatch for {file}")
    with np.load(file) as z:
        order = verify_rows(z, reference)
        data = {k: z[k][order] for k in ("id", "task", "answer", "tokens", "logits",
                                        "rotated_logits", "rotated_tokens") if k in z}
    if np.any(data["tokens"] < 1):
        raise ValueError("Invalid lengths")
    return data, manifest


def verify_provenance(base, design, name, partner, manifest, other):
    expected = hashlib.sha256((base / "design.json").read_bytes()).hexdigest()
    if manifest["design"] != expected or manifest["model"] != design["revisions"][name]:
        raise ValueError(f"{name} used a different design or model revision")
    if other["frozen"] != design["frozen"] or other["model"] != [
            other["source"]["repo"], other["source"]["revision"]]:
        raise ValueError(f"{partner} used different frozen inputs or weights")
    pilot_file = base / name / "pilot.json"
    if hashlib.sha256(pilot_file.read_bytes()).hexdigest() != manifest["pilot_sha256"]:
        raise ValueError(f"Changed pilot for {name}")
    for m, pilot in [(name, json.loads(pilot_file.read_text())), (partner, other["pilot"])]:
        selected = pilot["selected"]
        if selected["mismatches"] or not 0 <= selected["max_abs_probability_diff"] <= .001:
            raise ValueError(f"Failed pilot for {m}")


def task_samples(z, configs, partner, task, draws, frozen):
    """Re-rank every bootstrap sample with the same draws as the policy analysis."""
    recurrent, dense = z
    ix = np.flatnonzero(recurrent["task"] == task)
    recur = {k: v[ix] for k, v in recurrent.items()}
    other = {k: v[ix] for k, v in dense.items()}
    values = lang.readouts(recur["logits"], recur["answer"])
    allocations, choices = lang.evaluate_group(recur["states"], values, recur["id"], 8,
                                                 frozen, draws)
    samples = {str(k): v[draws].mean(1) for k, v in values.items()}
    samples["slopes"] = allocations["slopes"][:, :3]
    costs = {str(k): block_gflops(configs[0], k) * recur["tokens"].mean() for k in values}
    costs["slopes"] = np.mean(recur["tokens"] * block_gflops(configs[0], 8+8*choices["slopes"]))
    for mode, v in dense_readouts(other).items():
        key = partner + "_" + mode
        samples[key] = v[draws].mean(1)
        lengths = other["tokens"] if mode == "once" else other["rotated_tokens"].sum(1)
        costs[key] = block_gflops(configs[1], 1) * lengths.mean()
    return samples, costs


def evaluate(base=lang.BASE):
    plan = json.loads((base / "comparison-design.json").read_text())
    design = json.loads((base / "design.json").read_text())
    for key, sha in design["frozen"].items():
        if hashlib.sha256((base / key).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Frozen input has changed: {key}")
    prompts = sorted(json.loads((base / "prompts.json").read_text()), key=lambda r: r["id"])
    reference = {k: np.array([r[k] for r in prompts]) for k in ("id", "task", "answer", "bucket")}
    if len(set(reference["id"])) != 512:
        raise ValueError("Duplicate or missing prompt")
    rng = np.random.default_rng(design["bootstrap"]["seed"])
    draws = {t: lang.resamples(256, design["bootstrap"]["replicates"], rng) for t in lang.TASKS}
    frozen = json.loads((base / "pde/frozen.json").read_text())
    summary = json.loads((base / "language/summary.json").read_text())["models"]
    rows, contrasts, audit, buckets = [], [], {}, []
    for name, partner in plan["pairs"].items():
        lm, manifest = load(base / name, reference)
        lm.update(lang.load_traces(base / name / "traces.npz"))
        dense, other = load(base / "dense" / partner, reference)
        verify_provenance(base, design, name, partner, manifest, other)
        cfg = [plan["blocks"][name], other["config"]]
        for n, meta, data in [(name, manifest, lm), (partner, other, dense)]:
            buckets.extend(breakdown(n, data, reference))
            audit[n] = {k: meta[k] for k in ("parameters", "model", "trace_sha256")}
            audit[n]["tokens"] = int(data["tokens"].sum())
            if "rotated_tokens" in data:
                audit[n]["four_pass_tokens"] = int(data["rotated_tokens"].sum())
        groups, costs = {}, {}
        for t in lang.TASKS:
            groups[t], costs[t] = task_samples((lm, dense), cfg, partner, t, draws[t], frozen)
        groups["pooled"] = lang.pool(list(groups.values()))
        costs["pooled"] = {k: float(np.mean([v[k] for v in costs.values()]))
                           for k in groups["pooled"]}
        for t, sample in groups.items():
            for j, m in enumerate(METRICS):
                from_main = summary[name]["states"]["8"][t][m]["slopes"]
                paired = lang.interval(sample["slopes"][:, j])
                if any(abs(paired[k] - v) > 1e-10 for k, v in from_main.items()):
                    raise ValueError(f"Policy mismatch: {name}, {t}, {m}")
            for setting, stats in sample.items():
                row = dict(pair=name, task=t, setting=setting, gflops_per_question=float(costs[t][setting]))
                for j, metric in enumerate(METRICS):
                    for k, v in lang.interval(stats[:, j]).items():
                        row[metric if k == "point" else f"{metric}_{k}"] = v
                rows.append(row)
                if setting.startswith(partner):
                    continue
                for mode in ("once", "rotated"):
                    key = partner + "_" + mode
                    diff = stats - sample[key]
                    contrast = dict(pair=name, task=t, setting=setting, baseline=key,
                                    primary=setting == str(plan["defaults"][name]) and mode == "once",
                                    compute_ratio=float(costs[t][setting] / costs[t][key]))
                    for j, metric in enumerate(METRICS[:2]):
                        for k, v in lang.interval(diff[:, j]).items():
                            contrast[metric if k == "point" else f"{metric}_{k}"] = v
                    contrasts.append(contrast)
    dest = base / "comparison"
    dest.mkdir(exist_ok=True)
    lang.write_csv(dest / "scores.csv", rows)
    lang.write_csv(dest / "differences.csv", contrasts)
    lang.write_csv(dest / "difficulty.csv", buckets)
    result = dict(method=plan, checkpoints=audit, scores=rows, differences=contrasts)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    for row in evaluate()["differences"]:
        if row["primary"] and row["task"] == "pooled":
            print(row)
