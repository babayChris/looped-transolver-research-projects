"""Check selective schedules against independently expanded eight-block references."""
import json

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("timm")
pytest.importorskip("tqdm")

from looped_transolver import direct_sharing, selective
from scripts.train_direct_sharing import backend


# Expected sources use one-based indices in the original untied initialization.
SOURCES = {
    "ABABACCC": (1, 2, 1, 2, 1, 8, 8, 8),
    "ABCABCAB": (1, 2, 8, 1, 2, 8, 1, 2),
    "ABBBBBBC": (1, 2, 2, 2, 2, 2, 2, 8),
    "ABCCCCCD": (1, 2, 3, 3, 3, 3, 3, 8),
}
CPU = torch.device("cpu")
SEED = 1703
NATIVE = dict(width=128, heads=8, slices=64, mlp_ratio=1, channels=2)
SMALL = dict(width=16, heads=2, slices=4, mlp_ratio=1, channels=2)


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def reductions(cpu):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU reductions require Gloo")
    if dist.is_initialized():
        assert dist.get_world_size() == 1 and dist.get_backend() == "gloo"
        yield
    else:
        with backend(CPU):
            yield


def source_name(name, pattern):
    parts = name.split(".")
    if parts[0] == "blocks" and parts[2] in ("ln_1", "Attn", "ln_2", "mlp"):
        parts[1] = str(SOURCES[pattern][int(parts[1])] - 1)
    return ".".join(parts)


@pytest.mark.parametrize("pattern", SOURCES)
def test_selective_initialization_aliases_and_readout(pattern):
    original = direct_sharing.build_model(8, SEED, CPU, **NATIVE)
    after_init = torch.get_rng_state()
    net = selective.build_model(pattern, SEED, CPU, **NATIVE)
    assert torch.equal(after_init, torch.get_rng_state())
    assert type(net) is type(original)
    assert len({id(b) for b in net.blocks}) == 8
    for i, b in enumerate(net.blocks):
        assert b.last_layer == (i == 7)
        assert hasattr(b, "ln_3") == hasattr(b, "mlp2") == (i == 7)

    reference = dict(original.named_parameters())
    expanded = dict(net.named_parameters(remove_duplicate=False))
    assert expanded.keys() == reference.keys()
    owners = {}
    for name, actual in expanded.items():
        src = source_name(name, pattern)
        assert owners.setdefault(src, actual) is actual
        torch.testing.assert_close(actual, reference[src], rtol=0, atol=0)
    # Equal letters alias. Different sources may start at identical values
    # (e.g. LayerNorm scales), but must own distinct parameter objects and storage.
    assert len({id(p) for p in owners.values()}) == len(owners)
    assert len({p.data_ptr() for p in owners.values()}) == len(owners)
    assert {id(p) for p in net.parameters()} == {id(p) for p in owners.values()}
    count = 243420 if len(set(pattern)) == 3 else 312997
    assert sum(p.numel() for p in net.parameters()) == count
    assert sum(p.numel() for p in expanded.values()) == 591305
    assert selective.audit(net, pattern) == {
        "sequence": ["ABCD".index(x) for x in pattern],
        "expanded": 591305,
        "unique": count,
        "condition_embedding": 512,
    }


def test_registered_schedule_matches_sensitivity_allocation():
    plan = json.loads((direct_sharing.ROOT / "configs/selective.json").read_text())
    assert plan["model"] == NATIVE
    assert plan["blocks"] == list(SOURCES)
    assert selective.verify_selection(plan) == [3, 2, 3]


def test_audit_rejects_copies_and_excess_aliases():
    pattern = "ABABACCC"
    net = selective.build_model(pattern, SEED, CPU, **SMALL)
    with pytest.raises(ValueError):
        selective.tie(net, pattern)
    original = net.blocks[2].Attn.to_q.weight
    net.blocks[2].Attn.to_q.weight = torch.nn.Parameter(original.detach().clone())
    with pytest.raises(ValueError):
        selective.audit(net, pattern)
    net.blocks[2].Attn.to_q.weight = original
    net.blocks[1].ln_1.weight = net.blocks[0].ln_1.weight
    with pytest.raises(ValueError):
        selective.audit(net, pattern)


@pytest.mark.parametrize("pattern", SOURCES)
def test_selective_matches_full_expand_and_gradient_sum(reductions, pattern):
    net = selective.build_model(pattern, SEED, CPU, **SMALL).double()
    reference = direct_sharing.build_model(8, SEED, CPU, **SMALL).double()
    # Build the expanded reference from the *original* random blocks. Copy
    # before assignment because some sources are overwritten early in the stack.
    init = reference.state_dict()
    reference.load_state_dict({k: init[source_name(k, pattern)].clone() for k in init}, strict=True)

    x = torch.randn(2, 11, 2, dtype=torch.float64)
    target = torch.randn(2, 11, 1, dtype=torch.float64)
    before = torch.get_rng_state()
    for _ in range(8):
        torch.rand(2, 2, 11, 4, dtype=x.dtype)
    after = torch.get_rng_state()
    predictions = []
    for model in (reference, net):
        for training in (False, True):
            model.train(training)
            torch.set_rng_state(before)
            with torch.set_grad_enabled(training):
                pred = model((x, x, None))
                assert pred.shape == target.shape
                if training:
                    (pred - target).square().mean().backward()
            assert torch.equal(after, torch.get_rng_state())
            predictions.append(pred.detach())
    for pred in predictions[1:]:
        torch.testing.assert_close(pred, predictions[0], rtol=0, atol=0)

    expected = {}
    for name, p in reference.named_parameters():
        if name.startswith("embedding."):
            assert p.grad is None  # no AirCraft condition on this dataset
        else:
            assert p.grad is not None
            expected.setdefault(source_name(name, pattern), []).append(p.grad)
    for name, p in net.named_parameters():
        if name.startswith("embedding."):
            assert p.grad is None
        else:
            contributions = expected.pop(source_name(name, pattern))
            torch.testing.assert_close(p.grad, torch.stack(contributions).sum(0), rtol=1e-10, atol=1e-14)
    assert not expected
