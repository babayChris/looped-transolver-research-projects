"""Local, frozen, bfloat16 language-model probes for compute-allocation.md.

The script imports the reviewed, pinned model files locally. Only the recurrent
boundary and pre-normalization states are hooked. Neither answers nor future
measurements participate in producing a model state or prediction.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "runs/compute-allocation"
OUT = ROOT / "output/test-time-looping/allocation"
DEPTHS = (4, 8, 12, 16, 32)
N = DEPTHS[-1]
TASKS = ("addition", "relations")
FLOOR = 1e-12


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, val):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(val, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_npz(path, **data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(path)


def verify_inputs(name):
    design = json.loads((OUT / "design.json").read_text())
    assert design["depths"] == list(DEPTHS)
    for fn, checksum in design["frozen"].items():
        if digest(OUT / fn) != checksum:
            raise ValueError(f"Frozen input changed: {fn}")
    for fn, checksum in design["sha256"].items():
        if fn.startswith(name + "/") and digest(MODELS / fn) != checksum:
            raise ValueError(f"Checkpoint file mismatch: {fn}")
    return design


def load_model(name, device):
    sys.path.insert(0, str(MODELS))
    if name == "ouro":
        from ouro.modeling_ouro import OuroForCausalLM as LM
    else:
        from huginn.raven_modeling_minimal import RavenForCausalLM as LM
    net, info = LM.from_pretrained(str(MODELS / name), local_files_only=True,
                                  torch_dtype=torch.bfloat16, use_safetensors=True,
                                  attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Unclean model load: {info}")
    net.eval().requires_grad_(False).to(device)
    assert all(t.dtype == torch.bfloat16 for t in net.parameters())
    if name == "huginn":
        assert net.config.test_time_noise == 0
    return net


def tokenize(name, file):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODELS / name / "tokenizer.json"))
    labels = [tok.encode(" "+letter, add_special_tokens=False).ids for letter in 'ABCD']
    assert all(len(v) == 1 for v in labels) and len(set(v[0] for v in labels)) == 4
    rows = json.loads((OUT / file).read_text())
    for row in rows:
        row["tokens"] = tok.encode(row["prompt"]).ids
        for ch, ids in zip('ABCD', labels):
            if tok.encode(row["prompt"]+" "+ch).ids != row["tokens"] + ids:
                raise ValueError(f"Invalid continuation {row['id']}")
    return rows, [v[0] for v in labels]


def init_seed(prompt_id):
    return int.from_bytes(hashlib.sha256(prompt_id.encode()).digest()[:8], "big") % 2**63


def encode_batch(rows, pad, net, name, device):
    """A valid position cannot attend to any right padding under causal SDPA.

    The valid mask is also applied in all reductions. The pilot compares the
    actual selected logits against unpadded native forwards, at every depth.
    """
    ids = torch.zeros(len(rows), pad, dtype=torch.long)
    lengths = torch.tensor([len(r["tokens"]) for r in rows])
    valid = torch.arange(pad)[None, :] < lengths[:, None]
    init = None
    if name == "huginn":
        init = torch.zeros(len(rows), pad, net.config.n_embd, dtype=torch.bfloat16)
    for i, r in enumerate(rows):
        n = len(r["tokens"])
        ids[i,:n] = torch.tensor(r["tokens"])
        if init is not None:
            # Seed each individual unpadded initialization. This is independent
            # of batch size, padding, early exits and other prompts' order.
            torch.random.default_generator.manual_seed(init_seed(r["id"]))
            init[i,:n] = net.initialize_state(torch.empty_like(init[i,:n]))
    return ids.to(device), valid.to(device), init.to(device) if init is not None else None


def measures(initial, layers, valid):
    """Five fields match the PDE analysis. No loss is included in the predictors."""
    values, before = [], initial
    for pos in range(0, len(layers), 4):
        pack = layers[pos:pos+4]
        a = torch.stack([before, *pack[:-1]], dim=1).float()
        b = torch.stack(pack, dim=1).float()
        mask = valid[:, None, :, None]
        diff = (b-a).masked_fill(~mask, 0)
        a = a.masked_fill(~mask, 0)
        s = torch.linalg.vector_norm(a, dim=(-2,-1))
        u = torch.linalg.vector_norm(diff, dim=(-2,-1))
        c = (diff*a).sum((-2,-1))/(s*u).clamp_min(FLOOR)
        values.append(torch.stack([s,u,u/s.clamp_min(FLOOR),torch.full_like(s,float("nan")),c],-1))
        before = pack[-1]
    return torch.cat(values, 1)


def forward(net, name, ids, init, depth):
    if name == "ouro":
        # Exact final-pass output. A cumulative threshold of 1.0 can round
        # early in bf16 and is not a reliable way to force a fixed depth.
        net.model.total_ut_steps = depth
        return net(input_ids=ids, exit_at_step=depth-1, use_cache=False).logits
    return net(input_ids=ids, input_states=init, num_steps=depth, use_cache=False).logits


def select(logits, rows, columns):
    return torch.stack([logits[i,len(r["tokens"])-1] for i,r in enumerate(rows)]).index_select(1,columns).float()


def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()


@torch.inference_mode()
def trace(net, name, rows, pad, labels, device):
    sync(device)
    start = time.perf_counter()
    ids, valid, init = encode_batch(rows, pad, net, name, device)
    input_state = init if name == 'huginn' else net.model.embed_tokens(ids)
    boundary = net.transformer.core_block[-1].norm_4 if name == "huginn" else net.model.norm
    cols = torch.tensor(labels, device=device)
    carried, raw = [], []
    def hook(module, args, output):
        raw.append(args[0].detach())
        carried.append(output.detach())
    handle = boundary.register_forward_hook(hook)
    try:
        final = forward(net, name, ids, init, N)
    finally:
        handle.remove()
    assert len(raw) == len(carried) == N
    sync(device)
    core_end = time.perf_counter()
    scores = []
    for k in DEPTHS:
        if k == N:
            logits = final
        elif name == 'huginn':
            logits = net.predict_from_latents(carried[k-1]).logits
        else:
            logits = net.lm_head(carried[k-1])
        scores.append(select(logits, rows, cols))
    scores = torch.stack(scores, dim=1).cpu().numpy()
    readout_end = time.perf_counter()
    arrays = {"states":measures(input_state, carried, valid).cpu().numpy(),
              "raw":measures(input_state, raw, valid).cpu().numpy(), "logits":scores}
    end = time.perf_counter()
    times = np.array([core_end-start, readout_end-core_end, end-readout_end])
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite logits')
    for key in ("states", "raw"):
        v=arrays[key]
        assert v.shape == (len(rows),N,5)
        if not np.isfinite(v[:,:,[0,1,2,4]]).all() or np.max(np.abs(v[:,:,4])) > 1.001:
            raise ValueError(f"Invalid diagnostics {key}")
    return arrays, times


@torch.inference_mode()
def direct(net, name, row, labels, device):
    """Unpadded, independent native forward for each requested depth."""
    ids, _, init = encode_batch([row], len(row["tokens"]), net, name, device)
    cols = torch.tensor(labels, device=device)
    result = [select(forward(net,name,ids,init,k), [row], cols)[0] for k in DEPTHS]
    return torch.stack(result).cpu().numpy()


def groups(rows, batch, policy):
    for task in TASKS:
        indices = [i for i,r in enumerate(rows) if r['task']==task]
        lens = {len(rows[i]['tokens']) for i in indices}
        for width in ([max(lens)] if policy=='pad' else sorted(lens)):
            take = [i for i in indices if policy=='pad' or len(rows[i]['tokens'])==width]
            for j in range(0,len(take),batch):
                yield task, width, take[j:j+batch]


def probs(scores):
    v = np.asarray(scores,dtype=np.float64)
    w = np.exp(v-v.max(axis=-1,keepdims=True))
    return w/w.sum(axis=-1,keepdims=True)


def pilot(net, name, rows, prompts, labels, device, dest):
    start=time.perf_counter()
    assert len(rows)==8
    ref = np.stack([direct(net,name,r,labels,device) for r in rows])
    print("Native pilot references ready",round(time.perf_counter()-start,1),flush=True)
    trials=[]
    for batch, policy in [(4,'pad'), (1,'pad'), (1,'exact')]:
        probe=np.empty_like(ref)
        times={task:[] for task in TASKS}
        for task, width, ix in groups(rows,batch,policy):
            assert max(len(r['tokens']) for r in prompts if r['task']==task)==max(
                len(r['tokens']) for r in rows if r['task']==task)
            a,t=trace(net,name,[rows[i] for i in ix],width,labels,device)
            probe[ix]=a['logits']
            times[task].append(float(t.sum())/len(ix))
        delta=np.max(np.abs(probs(ref)-probs(probe)),axis=-1)
        changed=(ref.argmax(-1)!=probe.argmax(-1))
        trial=dict(batch=batch,policy=policy,max_abs_probability_diff=float(delta.max()),
                   mismatches=int(changed.sum()),diff_by_prompt_depth=delta.tolist(),
                   estimated_seconds=sum(float(np.mean(t))*256 for t in times.values()),
                   seconds_per_prompt=times)
        trials.append(trial)
        print('Pilot',name,batch,policy,'max difference',delta.max(),'mismatches',changed.sum(),
              'projected seconds',round(trial['estimated_seconds'],1),flush=True)
        if delta.max() <= .001 and not changed.any():
            break
    else:
        raise ValueError("Native forward parity failed for all configurations")
    result=dict(ids=[r['id'] for r in rows],depths=DEPTHS,trials=trials,selected=trials[-1],
                elapsed_seconds=time.perf_counter()-start)
    save_json(dest/'pilot.json',result)
    return result

def evaluate(net, name, prompts, labels, device, pilot_stats, dest, run_hash):
    selected=pilot_stats["selected"]
    batch,policy=selected['batch'],selected['policy']
    cache=MODELS/'progress'/name/run_hash
    cache.mkdir(parents=True, exist_ok=True)
    n=len(prompts)
    assert n==512
    arrays={key:np.empty((n,N,5),dtype=np.float32) for key in ('states','raw')}
    arrays['logits']=np.empty((n,len(DEPTHS),4),dtype=np.float32)
    done=np.zeros(n,dtype=bool)
    timings=[]
    for task,width,idx in groups(prompts,batch,policy):
        path=cache/f"{idx[0]:04d}.npz"
        if not path.exists():
            result,seconds=trace(net,name,[prompts[i] for i in idx],width,labels,device)
            save_npz(path,idx=idx,times=seconds,**result)
        with np.load(path) as z:
            assert np.array_equal(idx,z["idx"]) and not done[idx].any()
            for k in arrays:
                arrays[k][idx]=z[k]
            done[idx]=True
            timings.append(dict(task=task,width=width,n=len(idx),seconds=z['times'].tolist()))
        if done.sum()%32==0 or len(timings)==1:
            print(time.strftime('%H:%M:%S'),name,'progress',int(done.sum()),'/',n,
                  'trace seconds',round(sum(sum(t["seconds"]) for t in timings),1),flush=True)
    assert done.all()
    data={k:np.array([r[k] for r in prompts]) for k in ('id','task','answer','bucket')}
    data['tokens']=np.array([len(r['tokens']) for r in prompts])
    path=dest/'traces.npz'
    save_npz(path,**arrays,**data,depths=DEPTHS)
    medians={}
    for task in TASKS:
        t=[r for r in timings if r['task']==task]
        medians[task]=dict(prompts=sum(r['n'] for r in t),padded_tokens=sum(r['width']*r['n'] for r in t),
          seconds_by_component=np.sum([r['seconds'] for r in t],axis=0).tolist(),
          median_batch_seconds=float(np.median([sum(r['seconds']) for r in t])))
    return dict(tasks=medians,seconds_fields=['forward_32_including_load_batch_and_final_readout',
                'other_four_readouts','trace_reductions'],seconds=sum(sum(r['seconds']) for r in timings),
                trace_sha256=digest(path),floor_hits={k:int((arrays[k][...,:2]<FLOOR).sum()) for k in ('states','raw')})


def main():
    import transformers
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=['ouro','huginn'])
    parser.add_argument('--pilot-only',action='store_true')
    parser.add_argument('--reuse-pilot',action='store_true')
    args=parser.parse_args()
    name=args.name
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS required for this local protocol')
    torch.set_num_threads(1)
    device=torch.device('mps')
    dest=OUT/name
    dest.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    design=verify_inputs(name)
    prompts,labels=tokenize(name,'prompts.json')
    pilots,labels2=tokenize(name,'pilot.json')
    assert labels==labels2 and len({r['id'] for r in prompts+pilots})==520
    info=dict(model=design['revisions'][name],design=digest(OUT/'design.json'),script=digest(Path(__file__)),
              version=torch.__version__,transformers=transformers.__version__,hardware=platform.platform(),
              device=str(device),label_ids=labels,depths=DEPTHS,fields=['s','u','d','unused_nan','c'],
              states='carried across iterations',raw='same initial state then input to last recurrent normalization',
              scoring='logits for single-token continuations space A,B,C,D at last real prompt position',
              padding='right padding excluded by causal attention and masked in state reductions')
    print(name,'verified all pinned inputs, loading',flush=True)
    net=load_model(name,device)
    sync(device)
    info['parameters']=sum(p.numel() for p in net.parameters())
    info['weight_mps_bytes']=torch.mps.current_allocated_memory()
    info['setup_seconds']=time.perf_counter()-start
    print(name,'loaded',info['parameters'],round(info['setup_seconds'],1),'s',flush=True)
    if args.reuse_pilot:
        if json.loads((dest/'setup.json').read_text())['script']!=info['script']:
            raise ValueError('Runner changed since pilot')
        ps=json.loads((dest/'pilot.json').read_text())
    else:
        save_json(dest/'setup.json',info)
        ps=pilot(net,name,pilots,prompts,labels,device,dest)
    if args.pilot_only:
        return
    method=ps['selected']
    assert method['mismatches']==0 and method['max_abs_probability_diff']<=.001
    ident=f"{info['design']}-{info['script']}-{method['batch']}-{method['policy']}"
    key=hashlib.sha256(ident.encode()).hexdigest()
    results=evaluate(net,name,prompts,labels,device,ps,dest,key)
    save_json(dest/'manifest.json',dict(**info,run_key=key,pilot_sha256=digest(dest/'pilot.json'),**results))
    print(name,'complete',json.dumps(results),flush=True)


if __name__=='__main__':
    main()
