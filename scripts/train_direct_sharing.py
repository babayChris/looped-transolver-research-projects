"""Train the matched eight-call Elasticity arms with THUML's unmodified public trainer.

Run from project root. This is a local controlled experiment, distinct from the
unpublished training pipeline behind the standard PDE checkpoint. Inspect the
frozen plan before interpreting the error of an individual arm.
"""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing
import re
import shutil
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looped_transolver import direct_sharing as shared

ROOT = shared.ROOT
DEFAULT = ROOT / "configs/direct_sharing.json"
DATA = ROOT / "data/allocation/elasticity/Meshes"
OUTPUT = ROOT / "output/test-time-looping/sharing"
RUNS = ROOT / "runs/sharing"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, record):
    canon = json.dumps(record, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(canon)
    tmp.replace(path)


def inputs(plan, data=DATA):
    for file, digest in plan["data"].items():
        if sha(data / file) != digest:
            raise ValueError(f"Unexpected data: {file}")
    x = np.load(data / "Random_UnitCell_XY_10.npy").transpose(2, 0, 1)
    y = np.load(data / "Random_UnitCell_sigma_10.npy").T[:, :, None]
    groups = {}
    seen = set()
    for name, (start, end) in plan["splits"].items():
        a = np.ascontiguousarray(x[start:end], dtype=np.float32)
        b = np.ascontiguousarray(y[start:end], dtype=np.float32)
        if (a.shape != (end-start, 972, 2) or b.shape != (end-start, 972, 1) or
                not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError(f"Bad native mesh data: {name}")
        keys = {hashlib.sha256(v + np.float32(0)).digest() for v in a}
        if keys & seen or len(keys) != len(a):
            raise ValueError("Duplicate geometry")
        seen |= keys
        groups[name] = (torch.from_numpy(a), torch.from_numpy(b))
    return groups


class MeshBatches:
    """AirCraft trainer input adapter. Its OneCycle code divides len by batch size."""
    def __init__(self, tensors, batch, seed=None):
        self.x, self.y = tensors
        self.batch = batch
        self.gen = None if seed is None else torch.Generator().manual_seed(seed)
        self.order = hashlib.sha256()
        self.epochs = self.updates = 0

    def __len__(self):
        return len(self.x)  # number of examples, as required by trainer.main

    def __iter__(self):
        idx = (torch.arange(len(self)) if self.gen is None else
               torch.randperm(len(self), generator=self.gen))
        self.order.update(idx.numpy().tobytes())
        self.epochs += 1
        for ix in idx.split(self.batch):
            self.updates += 1
            x = self.x[ix]
            yield x, self.y[ix], x, shared.NoCondition(), None


def audit(net, unique):
    # torch.nn.Module.parameters de-duplicates aliases. Adam must see each tensor once.
    params = list(net.parameters())
    full = list(net.named_parameters(remove_duplicate=False))
    if len(params) != len(set(map(id, params))):
        raise ValueError("Duplicate optimizer entries")
    for i, block in enumerate(net.blocks):
        for key in shared.TRUNK:
            sub = getattr(block, key)
            for field, p in sub.named_parameters():
                for j, other in enumerate(net.blocks):
                    q = getattr(other, key).get_parameter(field)
                    if (p is q) != (i % unique == j % unique):
                        raise ValueError("Alias mismatch")
    return dict(sequence=[i % unique for i in range(8)],
                expanded=sum(p.numel() for _, p in full),
                unique=sum(p.numel() for p in params),
                condition_embedding=sum(p.numel() for p in net.embedding.parameters()))


@contextmanager
def backend(device):
    if device.type in ("cpu", "cuda"):
        with tempfile.TemporaryDirectory() as d:
            store = (Path(d) / "single").as_uri()
            backend_name = "nccl" if device.type == "cuda" else "gloo"
            torch.distributed.init_process_group(backend_name, init_method=store, rank=0, world_size=1)
            try:
                yield
            finally:
                torch.distributed.destroy_process_group()
    else:
        with shared.one_shard(device):
            yield


def state_digest(model):
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()
                                  for v in model.parameters())).hexdigest()


def train_one(plan, groups, seed, unique, dest, work, device):
    ident = f"k{unique}_s{seed}"
    file = dest / f"{ident}.json"
    if file.exists():
        record = json.loads(file.read_text())
        if sha(work / ident / "state.pt") != record["sha256"]:
            raise ValueError("Resume checkpoint changed")
        print("Completed earlier", ident, flush=True)
        return
    directory = work / ident
    directory.mkdir(parents=True, exist_ok=True)
    # Upstream appends to the log. Preserve any incomplete run separately on retry.
    old = directory / f"log_{plan['epochs']}.json"
    if old.exists():
        old.rename(directory / f"interrupted-{time.time_ns()}.json")
    net = shared.build_model(unique, seed, device, **plan["model"])
    meta = audit(net, unique)
    meta.update(seed=seed, blocks=unique, init_sha256=state_digest(net))
    x, y = groups["fit"]
    hparams = {"lr": plan["lr"], "batch_size": plan["batch"], "nb_epochs": plan["epochs"]}
    train = MeshBatches((x, y), plan["batch"], seed)
    validation = MeshBatches(groups["validation"], plan["batch"])
    print(time.ctime(), ident, meta["unique"], flush=True)
    torch.manual_seed(seed + 10000)
    start = time.perf_counter()
    model = shared.trainer.main(
        device, train, validation, net, hparams, str(directory), val_iter=plan["val_iter"],
        pos_norm=0, out_norm=1, out_mean=y.mean().to(device), out_std=y.std().to(device))
    # The original trainer saves its full-model snapshots in the ignored run folder.
    elapsed = time.perf_counter()-start
    if train.updates != plan["epochs"] * ((len(x)+plan["batch"]-1)//plan["batch"]):
        raise ValueError("Training updates differ from the protocol")
    state = {key: p.detach().cpu() for key, p in model.named_parameters()}
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Nonfinite weights")
    meta["active_parameters"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
    # Named trainable tensors only. Re-create sharing before copying on restore.
    torch.save(state, directory / "state.pt")
    log = json.loads((directory / f"log_{plan['epochs']}.json").read_text())
    if device.type == "mps":
        rng = torch.mps.get_rng_state()
    elif device.type == "cuda":
        rng = torch.cuda.get_rng_state()
        meta["peak_gpu_memory"] = torch.cuda.max_memory_allocated()
    else:
        rng = torch.get_rng_state()
    meta.update(seconds=elapsed, updates=train.updates, permutation_sha256=train.order.hexdigest(),
                final_rng_sha256=hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
                sha256=sha(directory / "state.pt"), trainer_log=log)
    dump(file, meta)
    print(time.ctime(), ident, "TRAINED", elapsed, flush=True)


@torch.no_grad()
def score(plan, groups, dest, work, device):
    """Use a predeclared final epoch, then score individual meshes with common draws."""
    orders = plan["blocks"]
    arms = [f"k{k}_s{s}" for k in orders for s in plan["seeds"]]
    records = {key: json.loads((dest / f"{key}.json").read_text()) for key in arms}
    for seed in plan["seeds"]:
        for field in ("permutation_sha256", "updates", "expanded", "final_rng_sha256"):
            if len({v[field] for v in records.values() if v["seed"] == seed}) != 1:
                raise ValueError(f"Different {field} in paired training seed {seed}")
    y = groups["fit"][1]
    mean, std = y.mean().to(device), y.std().to(device)
    errors = []
    for ident, record in records.items():
        net = shared.build_model(record["blocks"], record["seed"], device, **plan["model"])
        ckpt = work / ident / "state.pt"
        if sha(ckpt) != record["sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        weights = torch.load(ckpt, map_location="cpu", weights_only=True)
        if weights.keys() != dict(net.named_parameters()).keys():
            raise ValueError("Parameter keys changed")
        for name, p in net.named_parameters():
            p.copy_(weights[name])
        net.eval()
        repeats = []
        for draw in plan["draws"]:
            torch.manual_seed(draw)
            cases = []
            for x, target, *_ in MeshBatches(groups["test"], plan["batch"]):
                z = x.to(device)
                pred = (net((z, z, None)) * std + mean).cpu()
                cases.append(((pred-target).norm(dim=(1, 2))/target.norm(dim=(1, 2))).numpy())
            repeats.append(np.concatenate(cases))
        errors.append(repeats)
        print(ident, "TEST", float(np.mean(repeats)), flush=True)
    array = np.asarray(errors).reshape(len(orders), len(plan["seeds"]), len(plan["draws"]), -1)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite errors")
    np.savez_compressed(dest / "errors.npz", errors=array, blocks=orders, seeds=plan["seeds"],
                        draws=plan["draws"], cases=np.arange(*plan["splits"]["test"]))


def fit_task(plan, data, seed, k, dest, work, device):
    """One independent RNG, optimizer, and process group per training arm."""
    torch.set_num_threads(1)
    with (dest / f"k{k}_s{seed}.log").open("a", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            with backend(device):
                train_one(plan, inputs(plan, data), seed, k, dest, work, device)


def parallel_fit(plan, data, seed, dest, work, device, parallel):
    with ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_task, plan, data, seed, k, dest, work, device) for k in plan["blocks"]]
        remaining = set(jobs)
        while remaining:
            done, remaining = wait(remaining, timeout=60)
            for item in done:
                item.result()
            info = []
            for k in plan["blocks"]:
                log = dest / f"k{k}_s{seed}.log"
                steps = re.findall(r"Epoch (\d+) train loss: ([\d.e+-]+)", log.read_text()) if log.exists() else []
                if steps:
                    e, loss = steps[-1]
                    info.append(f"k{k} {int(e)+1}/{plan['epochs']} loss={float(loss):.5g}")
                else:
                    info.append(f"k{k} initializing")
            print(time.ctime(), " | ".join(info), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--device", choices=["mps", "cpu", "cuda"], required=True)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--parallel", type=int, choices=range(1, 5), default=1)
    p.add_argument("--seed", type=int, help="Run all schedules for just this planned seed")
    p.add_argument("--train-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Each job requires exactly one visible CUDA GPU")
    if args.parallel != 1 and device.type == "mps":
        raise ValueError("Use a single worker on Apple MPS")
    shared.verify_release()
    plan = json.loads(args.config.read_text())
    if args.seed is not None and args.seed not in plan["seeds"]:
        p.error("Seed outside the planned set")
    if args.seed is not None and not (args.output and args.work):
        p.error("For a single seed give separate --output and --work directories")
    dest = args.output or OUTPUT / plan["tag"]
    work = args.work or RUNS / plan["tag"]
    dest.mkdir(exist_ok=True, parents=True)
    groups = inputs(plan, args.data)
    manifest = dict(plan=plan, release=shared.RELEASE, upstream=shared.HASHES,
                    implementation={p.name:sha(p) for p in (Path(__file__), Path(shared.__file__))},
                    device=args.device, platform=platform.platform(), torch=str(torch.__version__),
                    actual_worker_seed=args.seed, parallel=args.parallel,
                    gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                    hparam_steps=int((len(groups["fit"][0]) // plan["batch"]+1)*plan["epochs"]))
    path = dest / "design.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Use a new tag for a changed experiment")
    dump(path, manifest)
    print(time.ctime(), plan["tag"], args.device, manifest["gpu"], "workers", args.parallel,
          "seed", args.seed, "verified source and data", flush=True)
    if args.seed is not None:
        plan = dict(plan, seeds=[args.seed])
    for seed in plan["seeds"]:
        if args.parallel == 1:
            with backend(device):
                for k in plan["blocks"]:
                    train_one(plan, groups, seed, k, dest, work, device)
        else:
            parallel_fit(plan, args.data, seed, dest, work, device, args.parallel)
    if not args.train_only:
        with backend(device):
            score(plan, groups, dest, work, device)
        if args.output is not None:
            (dest / "final").mkdir(exist_ok=True)
            for seed in plan["seeds"]:
                for k in plan["blocks"]:
                    key = f"k{k}_s{seed}"
                    shutil.copy2(work / key / "state.pt", dest / "final" / f"{key}.pt")


if __name__ == "__main__":
    main()
