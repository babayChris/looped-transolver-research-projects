"""CPU checks against the unmodified eight-block Transolver++ implementation."""

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("timm")
pytest.importorskip("tqdm")

from looped_transolver.direct_sharing import build_model, tie_blocks
from third_party.Transolver_plus.Transolver_plus import Model


SEED = 1703
SHAPE = dict(width=16, heads=2, slices=4, mlp_ratio=2, channels=2)
CORE = ("ln_1", "Attn", "ln_2", "mlp")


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
def single_shard(tmp_path_factory):
    """Exercise both upstream all-reduces unchanged, using a local CPU process group."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU forward requires Gloo")
    if dist.is_initialized():
        assert dist.get_world_size() == 1 and dist.get_backend() == "gloo"
        yield
        return
    store = tmp_path_factory.mktemp("direct") / "store"
    dist.init_process_group("gloo", init_method=store.as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def upstream():
    torch.manual_seed(SEED)
    return Model(space_dim=2, fun_dim=0, out_dim=1, n_layers=8, n_hidden=16,
                 n_head=2, slice_num=4, mlp_ratio=2)


def source(name, unique):
    parts = name.split(".")
    if parts[0] == "blocks" and parts[2] in CORE:
        parts[1] = str(int(parts[1]) % unique)
    return ".".join(parts)


@pytest.mark.parametrize("unique", [8, 4, 2, 1])
def test_cyclic_identity_and_paired_initialization(unique):
    raw = upstream()
    after_init = torch.get_rng_state()
    initial = dict(raw.named_parameters())
    pristine = {name: p.detach().clone() for name, p in initial.items()}
    tie_blocks(raw, unique)
    assert torch.equal(torch.get_rng_state(), after_init)
    direct = build_model(unique, SEED, torch.device("cpu"), **SHAPE)
    assert torch.equal(torch.get_rng_state(), after_init)
    for net in (raw, direct):
        assert type(net) is Model
        assert net.forward.__func__ is Model.forward
        assert len(net.blocks) == 8
        for i, block in enumerate(net.blocks):
            assert block.last_layer == (i == 7)
            assert hasattr(block, "ln_3") == hasattr(block, "mlp2") == (i == 7)
        expanded = dict(net.named_parameters(remove_duplicate=False))
        assert expanded.keys() == initial.keys()
        for name, param in expanded.items():
            owner = source(name, unique)
            assert param is expanded[owner]
            if net is raw:
                assert param is initial[owner]
            torch.testing.assert_close(param, pristine[owner], rtol=0, atol=0)
        # At this width the input, embedding and final head account for 753 values.
        # Each additional distinct attention + MLP + two norms contributes 1,951.
        assert sum(p.numel() for p in net.parameters()) == 753 + 1951 * unique
        assert sum(p.numel() for p in expanded.values()) == 753 + 1951 * 8


@pytest.mark.parametrize("unique", [8, 4, 2, 1])
def test_upstream_forward_rng_and_summed_gradients(single_shard, unique):
    tied = build_model(unique, SEED, torch.device("cpu"), **SHAPE).double()
    untied = upstream().double()
    untied.load_state_dict(tied.state_dict(), strict=True)
    x = torch.randn(2, 11, 2, dtype=torch.float64)
    target = torch.randn(2, 11, 1, dtype=torch.float64)

    # Upstream draws one independent Gumbel tensor per block even in eval.
    # Checkpoint replay during backward must leave the RNG at the same point.
    start = torch.get_rng_state()
    for _ in range(8):
        torch.rand(2, 2, 11, 4, dtype=x.dtype)
    end = torch.get_rng_state()
    outputs = []
    for net in (untied, tied):
        for training in (False, True):
            net.train(training)
            torch.set_rng_state(start)
            with torch.set_grad_enabled(training):
                pred = net((x, x, None))
                assert pred.shape == target.shape
                if training:
                    (pred - target).square().mean().backward()
            assert torch.equal(torch.get_rng_state(), end)
            outputs.append(pred.detach())
    for pred in outputs[1:]:
        torch.testing.assert_close(pred, outputs[0], rtol=0, atol=0)

    # Independent copies give each use's gradient before the shared leaf sums them.
    expected = {}
    for name, p in untied.named_parameters():
        if name.startswith("embedding."):  # condition is None
            assert p.grad is None
        else:
            assert p.grad is not None
            expected.setdefault(source(name, unique), []).append(p.grad)
    for name, p in tied.named_parameters():
        if name.startswith("embedding."):
            assert p.grad is None
        else:
            total = torch.stack(expected.pop(name)).sum(0)
            torch.testing.assert_close(p.grad, total, rtol=1e-10, atol=1e-14)
    assert not expected
