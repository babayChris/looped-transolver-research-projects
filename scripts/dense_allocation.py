"""Pinned dense LM references for the frozen allocation questions.

Run using runs/compute-allocation/env/bin/python scripts/dense_allocation.py
with --fetch first, then --model qwen17 or --model qwen4. No generation,
instruction templates, fine tuning, or external model Python modules are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from fetch_allocation_models import fetch, sha
from looped_transolver.allocation_prompts import render

DATA = ROOT / "output/test-time-looping/allocation"
MODELS = ROOT / "runs/compute-allocation/dense"
REVISIONS = {
    "qwen17": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "qwen4": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
}
WEIGHTS = {
    "qwen17": {
        "model.safetensors": "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841",
    },
    "qwen4": {
        "model-00001-of-00003.safetensors": "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
        "model-00002-of-00003.safetensors": "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
        "model-00003-of-00003.safetensors": "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
    },
}


def download(name):
    """One curl transfer at a time. Check both LFS and versioned metadata."""
    repo, revision = REVISIONS[name]
    directory = MODELS / name
    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    files = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
    if files["sha"] != revision:
        raise ValueError("Unexpected upstream revision")
    entries = {f["rfilename"]: f for f in files["siblings"]}
    required = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
    if len(WEIGHTS[name]) > 1:
        required.append("model.safetensors.index.json")
    digests = {}
    for fn in required + list(WEIGHTS[name]):
        file = entries[fn]
        if fn in WEIGHTS[name] and file["lfs"]["sha256"] != WEIGHTS[name][fn]:
            raise ValueError(f"Unexpected weight digest for {fn}")
        _, digests[fn] = fetch((f"dense/{name}", repo, revision, file))
        if fn not in WEIGHTS[name]:
            content = (directory / fn).read_bytes()
            digest = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
            if digest != file["blobId"]:
                raise ValueError(f"Bad Git blob for {fn}")
    info = dict(repo=repo, revision=revision, sha256=digests, safetensors=files["safetensors"])
    (directory / "verified.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Verified", name, info["safetensors"], flush=True)


def verify(name):
    info = json.loads((MODELS / name / "verified.json").read_text())
    if (info["repo"], info["revision"]) != REVISIONS[name]:
        raise ValueError("Checkpoint revision changed")
    for fn, checksum in WEIGHTS[name].items():
        if info["sha256"][fn] != checksum:
            raise ValueError(f"Incorrect weight hash for {fn}")
    for fn, checksum in info["sha256"].items():
        if sha(MODELS / name / fn) != checksum:
            raise ValueError(f"Checkpoint file changed: {fn}")
    design = json.loads((DATA / "design.json").read_text())
    for fn in ("prompts.json", "pilot.json"):
        if sha(DATA / fn) != design["frozen"][fn]:
            raise ValueError(f"Prompt file changed: {fn}")
    return info, design["frozen"]


def questions(rows, tokenizer, shift):
    """Rotate options left without consulting answers. A single label token must follow each prefix."""
    labels = [tokenizer.encode(" " + ch, add_special_tokens=False).ids for ch in "ABCD"]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 4:
        raise ValueError("Invalid label tokenization")
    result = []
    for row in rows:
        options = row["choices"]
        text = render(dict(row, choices=options[shift:] + options[:shift]))
        if shift == 0 and text != row["prompt"]:
            raise ValueError(f"Prompt rendering changed: {row['id']}")
        ids = tokenizer.encode(text).ids
        for ch, label in zip("ABCD", labels):
            if tokenizer.encode(text + " " + ch).ids != ids + label:
                raise ValueError(f"Invalid label continuation for {row['id']}")
        result.append({"id": row["id"], "task": row["task"], "tokens": ids})
    return result, [x[0] for x in labels]


def align(scores, shift):
    """After a left rotation, original choice j appeared at position j - shift."""
    return np.roll(scores, shift, axis=-1)


def readouts(rotated, answers):
    """Each rotated distribution is in the original order. Average probabilities, not logits."""
    from scipy.special import log_softmax, logsumexp

    if rotated.shape != (len(answers), 4, 4) or not np.isfinite(rotated).all():
        raise ValueError("Expected four valid four-option evaluations per prompt")
    logp = log_softmax(rotated.astype(np.float64), axis=-1)
    result = {}
    for key, p in (("", logp[:, 0, :]), ("ensemble_", logsumexp(logp, axis=1) - np.log(4))):
        result[key + "probabilities"] = np.exp(p)
        result[key + "loss"] = -p[np.arange(len(p)), answers]
        result[key + "correct"] = np.argmax(p, axis=-1) == answers
        result[key + "entropy"] = -(np.exp(p) * p).sum(1)
    return result


def batch_scores(net, rows, width, labels, device):
    """Causal right padding, picking the last unpadded position for each question.

    Only compute the vocabulary projection once per prompt. Pilot references
    instead use the ordinary unpadded CausalLM forward from Transformers.
    """
    import torch

    pad = net.config.eos_token_id
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row["tokens"])] = torch.tensor(row["tokens"])
    ids = ids.to(device)
    if len(rows) == 1 and width == len(rows[0]["tokens"]):
        # Exact unpadded fallback if changing the GEMM dimensions affects BF16 logits.
        logits = net(input_ids=ids, use_cache=False).logits[:, -1]
    else:
        states = net.model(input_ids=ids, use_cache=False).last_hidden_state
        last = torch.stack([states[i, len(r["tokens"]) - 1] for i, r in enumerate(rows)])
        logits = net.lm_head(last[:, None, :])[:, 0]
    return logits.index_select(1, torch.tensor(labels, device=device)).float().cpu().numpy()


def predict(net, rows, labels, device, batch, policy, repeat_pilot=False):
    """Per-batch wall times include tensor packing, model forward, readout and transfer."""
    from trace_allocation import groups, sync

    scores = np.full((len(rows), 4), np.nan, dtype=np.float32)
    timing = []
    for task, width, idx in groups(rows, batch, policy):
        subset = [rows[i] for i in idx]
        # Exercise the target batch size even with only one pilot question of this length.
        if repeat_pilot:
            subset = [subset[i % len(subset)] for i in range(batch)]
        sync(device)
        start = time.perf_counter()
        scores[idx] = batch_scores(net, subset, width, labels, device)[:len(idx)]
        sync(device)
        timing.append(dict(task=task, width=width, n=len(idx), seconds=time.perf_counter() - start))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite or incomplete scores")
    return scores, timing


def pilot(net, rows, labels, device):
    import torch
    from trace_allocation import probs

    if len(rows) != 8:
        raise ValueError("Expected eight pilot prompts")
    references = []
    columns = torch.tensor(labels, device=device)
    for row in rows:
        ids = torch.tensor([row["tokens"]], device=device)
        result = net(input_ids=ids, use_cache=False)
        references.append(result.logits[0, -1].index_select(0, columns).float().cpu().numpy())
        del result
    native = np.stack(references)
    trials = []
    for batch, policy in [(8, "pad"), (8, "exact"), (4, "exact"), (1, "exact")]:
        scores, _ = predict(net, rows, labels, device, batch, policy, repeat_pilot=True)
        diff = np.max(np.abs(probs(scores) - probs(native)), axis=1)
        mismatches = np.sum(scores.argmax(1) != native.argmax(1))
        trial = dict(batch=batch, policy=policy, max_abs_probability_diff=float(max(diff)),
                     mismatches=int(mismatches), diff_by_prompt=diff.tolist())
        trials.append(trial)
        print("Pilot", trial, flush=True)
        if not mismatches and max(diff) <= 0.001:
            return dict(trials=trials, selected=trial, ids=[r["id"] for r in rows])
    raise ValueError("Failed direct unpadded parity check")


def summary(arrays, timings):
    out = {}
    for task in ("addition", "relations", "pooled"):
        mask = (arrays["task"] == task) if task != "pooled" else np.ones(len(arrays["id"]), bool)
        out[task] = dict(n=int(mask.sum()), lengths=dict(min=int(arrays["tokens"][mask].min()),
                         max=int(arrays["tokens"][mask].max())), rotations=[])
        for prefix in ("", "ensemble_"):
            out[task][prefix + "accuracy"] = float(arrays[prefix + "correct"][mask].mean())
            out[task][prefix + "loss"] = float(arrays[prefix + "loss"][mask].mean())
            out[task][prefix + "entropy"] = float(arrays[prefix + "entropy"][mask].mean())
        for shift, timing in enumerate(timings):
            batches = [b for b in timing if task == "pooled" or task == b["task"]]
            out[task]["rotations"].append(dict(
                shift=shift, tokens=int(arrays["rotated_tokens"][mask, shift].sum()),
                padded_tokens=sum(b["width"] * b["n"] for b in batches), batches=len(batches),
                seconds=sum(b["seconds"] for b in batches),
                median_batch_seconds=float(np.median([b["seconds"] for b in batches]))))
    return out


def evaluate(name):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from trace_allocation import save_json, save_npz, sync
    from transformers import Qwen3ForCausalLM

    torch.set_num_threads(1)
    device = torch.device("mps")
    dest = DATA / "dense" / name
    if (dest / "manifest.json").exists():
        raise FileExistsError(dest / "manifest.json")
    source, frozen = verify(name)
    tokenizer = Tokenizer.from_file(str(MODELS / name / "tokenizer.json"))
    rows = json.loads((DATA / "prompts.json").read_text())
    pilots = json.loads((DATA / "pilot.json").read_text())
    if len(rows) != 512 or len({r["id"] for r in rows + pilots}) != 520:
        raise ValueError("Invalid prompt IDs")
    small, labels = questions(pilots, tokenizer, 0)
    encoded = []
    for shift in range(4):
        q, ids = questions(rows, tokenizer, shift)
        if ids != labels:
            raise ValueError("Labels differ")
        encoded.append(q)
    start = time.perf_counter()
    print("Loading verified weights", name, flush=True)
    net, info = Qwen3ForCausalLM.from_pretrained(
        str(MODELS / name), local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Unclean checkpoint load: {info}")
    net.eval().requires_grad_(False).to(device)
    sync(device)
    parameters = sum(p.numel() for p in net.parameters())
    if parameters != source["safetensors"]["total"] or any(p.dtype != torch.bfloat16 for p in net.parameters()):
        raise ValueError("Wrong model size or dtype")
    config = {k: getattr(net.config, k) for k in (
        "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings")}
    meta = dict(model=REVISIONS[name], source=source, frozen=frozen, script=sha(Path(__file__)),
                parameters=parameters, config=config, setup_seconds=time.perf_counter() - start,
                device=str(device), weight_mps_bytes=torch.mps.current_allocated_memory(),
                platform=platform.platform(), torch=torch.__version__, transformers=transformers.__version__,
                precision="bfloat16", attention="causal SDPA, use_cache=False", label_ids=labels,
                scoring="Direct logits at last unpadded position for A-D prefixed with one space.",
                rotations="Columns 0..3 are aligned to original choices after each left-shift of the options. "
                          "Average probabilities over all four shifts, including identity.",
                timing="Synchronized elapsed time from batch packing to four logits per prompt on CPU.")
    dest.mkdir(parents=True, exist_ok=True)
    print("Loaded", name, parameters, "parameters", flush=True)
    with torch.inference_mode():
        check = pilot(net, small, labels, device)
        save_json(dest / "pilot.json", check)
        selected = check["selected"]
        logits, timings = [], []
        for shift, items in enumerate(encoded):
            values, times = predict(net, items, labels, device, selected["batch"], selected["policy"])
            logits.append(align(values, shift))
            timings.append(times)
            print(name, "completed rotation", shift, sum(b["seconds"] for b in times), "s", flush=True)
    arrays = {k: np.array([r[k] for r in rows]) for k in ("id", "task", "answer", "bucket")}
    lengths = np.array([[len(r["tokens"]) for r in items] for items in encoded]).T
    arrays.update(logits=logits[0], rotated_logits=np.stack(logits, axis=1),
                  tokens=lengths[:, 0], lengths=lengths[:, 0], rotated_tokens=lengths)
    arrays.update(readouts(arrays["rotated_logits"], arrays["answer"]))
    stats = summary(arrays, timings)
    save_npz(dest / "traces.npz", **arrays)
    save_json(dest / "manifest.json", dict(**meta, pilot=check,
              trace_sha256=sha(dest / "traces.npz"), tasks=stats))
    print(name, "complete", json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REVISIONS)
    parser.add_argument("--fetch", action="store_true", help="only fetch and verify pinned files")
    args = parser.parse_args()
    if args.fetch:
        for name in ([args.model] if args.model else REVISIONS):
            download(name)
    elif args.model:
        evaluate(args.model)
    else:
        parser.error("Specify --fetch and/or --model")


if __name__ == "__main__":
    main()
