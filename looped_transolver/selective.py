"""Parameter-sharing schedules for the eight-call public Transolver++ network."""
from __future__ import annotations
import csv
import hashlib
import math
from pathlib import Path
from looped_transolver import direct_sharing as original
# The driver swaps its `shared` module for this one, so re-export everything it reads.
from looped_transolver.direct_sharing import (trainer, one_shard, NoCondition, TRUNK, ROOT,
                                              RELEASE, HASHES, verify_release)

# 1-based layer indices of the three selected sources, in input-to-output order.
SOURCES = {"ABABACCC": (1,2,8), "ABCABCAB": (1,2,8), "ABBBBBBC": (1,2,8),
           "ABCCCCCD": (1,2,3,8)}
RANKING = original.ROOT/"output/test-time-looping/sharing/layers/ablation.csv"


def verify_selection(plan):
    """Verify the score ranking and derive the primary call counts by largest remainder."""
    if hashlib.sha256(RANKING.read_bytes()).hexdigest()!=plan["ranking_sha256"]:
        raise ValueError("Sensitivity record changed")
    with RANKING.open() as f:
        scores = {int(r["call"]):float(r["mean"]) for r in csv.DictReader(f)
                  if r["blocks"]=="8" and r["metric"]=="relative_l2" and r["intervention"]=="weaken_increase"}
    ranking = sorted(scores,key=scores.get,reverse=True)
    selected = sorted(ranking[:3])
    if ranking!=plan["ranking"] or list(SOURCES)!=plan["blocks"] or selected!=list(SOURCES["ABABACCC"]):
        raise ValueError("Selection disagrees with ranking or protocol")
    raw=[8*scores[i]/sum(scores[j] for j in selected) for i in selected]
    counts=[math.floor(r) for r in raw]
    for i in sorted(range(3),key=lambda i:raw[i]-counts[i],reverse=True)[:8-sum(counts)]:
        counts[i]+=1
    if counts!=[plan["blocks"][0].count(c) for c in "ABC"]:
        raise ValueError("Primary allocation changed")
    return counts


def tie(net, pattern):
    """Retain distinct modules and the original last readout. Alias only trunk parameters."""
    if pattern not in SOURCES or len(net.blocks)!=8:
        raise ValueError("Unsupported selective schedule")
    if len({id(b.ln_1.weight) for b in net.blocks})!=8:
        raise ValueError("Expected eight independent blocks")
    # Snapshot references first. A selected tensor may later appear in an earlier module.
    sources = [{name:dict(getattr(net.blocks[i-1],name).named_parameters())
                for name in original.TRUNK} for i in SOURCES[pattern]]
    for dst,letter in zip(net.blocks,pattern,strict=True):
        for name,tensors in sources[ord(letter)-65].items():
            module=getattr(dst,name)
            for path,p in tensors.items():
                prefix,_,key=path.rpartition(".")
                setattr(module.get_submodule(prefix),key,p)
    return net


def build_model(pattern, seed, device, **kwargs):
    return tie(original.build_model(8,seed,device,**kwargs),pattern)


def audit(net,pattern):
    seq=[ord(letter)-65 for letter in pattern]
    for i,block in enumerate(net.blocks):
        for name in original.TRUNK:
            for key,p in getattr(block,name).named_parameters():
                for j,b in enumerate(net.blocks):
                    if (p is getattr(b,name).get_parameter(key))!=(seq[i]==seq[j]):
                        raise ValueError("Incorrect parameter aliases")
    return dict(sequence=seq,expanded=sum(p.numel() for _,p in net.named_parameters(remove_duplicate=False)),
                unique=sum(p.numel() for p in net.parameters()),
                condition_embedding=sum(p.numel() for p in net.embedding.parameters()))
