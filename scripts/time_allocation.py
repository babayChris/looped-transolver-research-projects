"""Supplementary single-question latency check on the eight disjoint pilot IDs only."""
from __future__ import annotations
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import trace_allocation as tracer
from scripts import dense_allocation as dense

DEVICE = torch.device("mps")


def prepare(name):
    if name in ("ouro", "huginn"):
        tracer.verify_inputs(name)
        net = tracer.load_model(name, DEVICE)
        rows, labels = tracer.tokenize(name, "pilot.json")
        def query(i, depth):
            row = rows[i]
            ids, _, state = tracer.encode_batch([row], len(row["tokens"]), net, name, DEVICE)
            logits = tracer.forward(net, name, ids, state, depth)
            return tracer.select(logits, [row], torch.tensor(labels, device=DEVICE)).cpu().numpy()
        return query, ([4, 8] if name == "ouro" else [8, 32])

    from tokenizers import Tokenizer
    from transformers import Qwen3ForCausalLM
    dense.verify(name)
    directory = dense.MODELS / name
    net = Qwen3ForCausalLM.from_pretrained(
        str(directory), local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True).eval().requires_grad_(False).to(DEVICE)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    prompts = json.loads((tracer.OUT / "pilot.json").read_text())
    orders = [dense.questions(prompts, tokenizer, k) for k in range(4)]
    def query(i, passes):
        out = []
        for k, (batch, labels) in enumerate(orders[:passes]):
            r = batch[i]
            logits = dense.batch_scores(net, [r], len(r["tokens"]), labels, DEVICE)
            out.append(dense.align(logits, k))
        return tracer.probs(np.stack(out)).mean(axis=0)
    return query, [1, 4]


def run():
    torch.set_num_threads(1)
    meta = {"method": "Exploratory wall time per singleton, eight pilot questions, two repeats "
            "after one warm-up per setting. No right padding, no state hooks or extra readouts. "
            "Includes packing, initialization, full model readout and CPU transfer. Tokenization "
            "and loading excluded. Dense passes include option realignment and probability averaging.",
            "torch": torch.__version__, "device": "mps", "precision": "bfloat16",
            "ids": [r["id"] for r in json.loads((tracer.OUT / "pilot.json").read_text())],
            "measurements": []}
    for name in ("huginn", "ouro", "qwen17", "qwen4"):
        fn, steps = prepare(name)
        with torch.inference_mode():
            for k in steps:
                fn(0, k)
                times = []
                for _ in range(2):
                    for i in range(8):
                        tracer.sync(DEVICE)
                        start = perf_counter()
                        scores = fn(i, k)
                        tracer.sync(DEVICE)
                        times.append(1000 * (perf_counter()-start))
                        assert np.isfinite(scores).all() and scores.shape == (1, 4)
                row = dict(model=name, steps_or_orders=k, mean_ms=float(np.mean(times)),
                           median_ms=float(np.median(times)), all_ms=times)
                meta["measurements"].append(row)
                print(name, k, row["mean_ms"], row["median_ms"], flush=True)
        del fn
        gc.collect()
        torch.mps.empty_cache()
    tracer.save_json(tracer.OUT / "comparison/latency.json", meta)


if __name__ == "__main__":
    run()
