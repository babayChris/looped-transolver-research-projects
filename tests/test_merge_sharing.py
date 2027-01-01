"""Synthetic CPU jobs for the sharing collector. No data or training required."""
import json
import shutil

import numpy as np
import pytest
import torch

pytest.importorskip("timm")
pytest.importorskip("tqdm")
pytest.importorskip("matplotlib")

from looped_transolver import direct_sharing as shared
from scripts import merge_sharing as collector
from scripts.train_direct_sharing import MeshBatches, dump, sha, state_digest


def sign(folder):
    files = {str(p.relative_to(folder)): sha(p) for p in folder.rglob("*")
             if p.is_file() and p.name != "results_sha256.json"}
    dump(folder / "results_sha256.json", files)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            root = tmp_path_factory.mktemp("workers")
            config = root / "direct_sharing.json"
            plan = json.loads(collector.DEFAULT.read_text())
            plan["model"].update(width=16, heads=2, slices=4)
            plan["epochs"], plan["bootstrap"]["replicates"] = 2, 50
            plan["splits"]["fit"] = [0, 16]
            dump(config, plan)
            sources = {p: sha(collector.ROOT / p) for p in (
                "scripts/train_direct_sharing.py", "looped_transolver/direct_sharing.py",
                "third_party/Transolver_plus/Transolver_plus.py",
                "third_party/Transolver_plus/train_airplane.py")}
            sources["configs/direct_sharing.json"] = sha(config)
            implementation = {p.split("/")[-1]: v for p, v in sources.items()
                              if p.endswith("sharing.py")}
            for s in range(3):
                folder = root / f"seed{s}"
                (folder / "final").mkdir(parents=True)
                dump(folder / "source_manifest.json", {"sha256": sources})
                dump(folder / "design.json", dict(
                    plan=plan, release=shared.RELEASE, upstream=shared.HASHES, device="cpu",
                    actual_worker_seed=s, platform=f"node{s}", gpu=None, parallel=4,
                    implementation=implementation, torch=str(torch.__version__), hparam_steps=6))
                sampler = MeshBatches((torch.zeros(16, 2), torch.zeros(16, 1)), 8, s)
                for _ in range(2):
                    list(sampler)
                for k in plan["blocks"]:
                    model = shared.build_model(k, s, "cpu", **plan["model"])
                    name = f"k{k}_s{s}"
                    pt = folder / "final" / (name + ".pt")
                    torch.save({n: p.detach() for n, p in model.named_parameters()}, pt)
                    (folder / (name + ".log")).write_text("synthetic")
                    unique = sum(p.numel() for p in model.parameters())
                    expanded = sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))
                    log = dict(nb_parameters=unique, train_loss=.1, val_loss_mse=.2,
                               val_loss_l2re=.3, time_elapsed=.9,
                               hparams=dict(lr=.001, nb_epochs=2, batch_size=8))
                    dump(folder / (name + ".json"), dict(
                        blocks=k, seed=s, sequence=[i % k for i in range(8)], updates=4,
                        unique=unique, expanded=expanded, condition_embedding=64,
                        active_parameters=unique-64, seconds=1, init_sha256=state_digest(model),
                        trainer_log=log, sha256=sha(pt), permutation_sha256=sampler.order.hexdigest(),
                        final_rng_sha256=str(s)*64))
                errors = np.arange(3200, dtype="float32").reshape(4, 1, 4, 200) / 10000 + s + 1
                np.savez_compressed(folder / "errors.npz", blocks=plan["blocks"], seeds=[s],
                                    draws=plan["draws"], cases=np.arange(1800, 2000), errors=errors)
                sign(folder)
            yield root
    finally:
        torch.set_num_threads(before)


@pytest.fixture
def jobs(tmp_path, synthetic):
    folders = [shutil.copytree(synthetic / f"seed{s}", tmp_path / f"seed{s}") for s in (2, 0, 1)]
    return folders, tmp_path / "merged", synthetic / "direct_sharing.json"


def test_merge_in_plan_order_and_publish_once(jobs):
    inputs, output, config = jobs
    result = collector.merge(*jobs)
    assert result["train_seconds"] == 12
    assert [r["blocks"] for r in result["rows"]] == [8, 4, 2, 1]
    assert (output / "sharing.png").stat().st_size > 0
    assert (output / "summary.csv").is_file()
    assert not list(output.rglob("*.pt"))
    with np.load(output / "errors.npz") as z:
        assert z["errors"].shape == (4, 3, 4, 200)
        for s, folder in zip([2, 0, 1], inputs):
            with np.load(folder / "errors.npz") as one:
                np.testing.assert_array_equal(z["errors"][:, s], one["errors"][:, 0])
    workers = collector.load(output / "design.json")["workers"]
    assert [w["platform"] for w in workers] == ["node0", "node1", "node2"]
    for file, digest in collector.load(output / "results_sha256.json").items():
        assert sha(output / file) == digest
    with pytest.raises(FileExistsError):
        collector.merge(inputs, output, config)


@pytest.mark.parametrize("filename,change", [
    ("design.json", {"actual_worker_seed": 2}),
    ("design.json", {"hparam_steps": 4}),
    ("design.json", {"torch": "other"}),
    ("k2_s0.json", {"blocks": 4}),
    ("k2_s0.json", {"unique": 999, "active_parameters": 935}),
    ("k2_s0.json", {"expanded": 999}),
    ("k2_s0.json", {"updates": 6}),
    ("k2_s0.json", {"permutation_sha256": "c"*64}),
    ("k2_s0.json", {"final_rng_sha256": "c"*64}),
    ("k2_s0.json", {"sha256": "f"*64}),
])
def test_inconsistent_signed_record(jobs, filename, change):
    target = jobs[0][1] / filename
    dump(target, {**collector.load(target), **change})
    sign(target.parent)
    with pytest.raises(ValueError):
        collector.merge(*jobs)
    assert not jobs[1].exists()


@pytest.mark.parametrize("problem", ["source", "order", "checkpoint", "weights", "log", "missing"])
def test_artifact_integrity(jobs, problem):
    folder = jobs[0][0]
    if problem == "source":
        manifest = collector.load(folder / "source_manifest.json")
        manifest["sha256"]["scripts/train_direct_sharing.py"] = "f"*64
        dump(folder / "source_manifest.json", manifest)
        sign(folder)
    elif problem == "order":
        with np.load(folder / "errors.npz") as z:
            arrays = dict(z)
        arrays["cases"] = arrays["cases"][::-1]
        np.savez_compressed(folder / "errors.npz", **arrays)
        sign(folder)
    elif problem == "checkpoint":
        (folder / "final/k2_s2.pt").write_bytes(b"truncated")
    elif problem == "weights":
        pt = folder / "final/k2_s2.pt"
        torch.save({"wrong": torch.tensor(1)}, pt)
        record = folder / "k2_s2.json"
        dump(record, {**collector.load(record), "sha256": sha(pt)})
        sign(folder)
    elif problem == "log":
        (folder / "k2_s2.log").unlink()
        sign(folder)
    else:
        jobs[0].pop()
    with pytest.raises(ValueError):
        collector.merge(*jobs)
    assert not jobs[1].exists()
