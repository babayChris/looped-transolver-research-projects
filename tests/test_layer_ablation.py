"""CPU checks for the paired residual interventions on tiny random meshes."""
import numpy as np
import pytest
import torch
import torch.distributed as dist

pytest.importorskip("timm")
pytest.importorskip("tqdm")

from scripts import layer_ablation as analysis


CPU = torch.device("cpu")
SHAPE = dict(width=16, heads=2, slices=4, channels=2, mlp_ratio=1)


@pytest.fixture(scope="module")
def cpu_backend():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The original model requires singleton CPU reductions")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            if dist.is_initialized():
                assert dist.get_world_size() == 1 and dist.get_backend() == "gloo"
                yield
            else:
                with analysis.backend(CPU):
                    yield
    finally:
        torch.set_num_threads(threads)


def full_forward(net, x, position, factor):
    """Run every call, including the altered one, to consume its original noise."""
    block = net.blocks[position]
    before = []

    def save(_, args):
        before.append(args[0].clone())  # upstream eval modifies its input in place

    def alter(after):
        start, = before
        return start + factor * (after - start)

    handles = [block.register_forward_pre_hook(save)]
    if position == 7:
        # Intercept the last hidden vector before normalization and scalar readout.
        handles.append(block.ln_3.register_forward_pre_hook(lambda _, args: (alter(args[0]),)))
    else:
        handles.append(block.register_forward_hook(lambda _, args, out: alter(out)))
    try:
        return net((x, x, None))
    finally:
        for hook in handles:
            hook.remove()


@pytest.mark.parametrize("unique", (8, 4, 2, 1))
def test_suffix_replay_matches_complete_forward(cpu_backend, unique):
    net = analysis.shared.build_model(unique, 17, CPU, **SHAPE).double().eval()
    x = torch.randn(2, 11, 2, dtype=torch.float64)
    parameters = dict(net.named_parameters(remove_duplicate=False))
    original = {k: v.clone() for k, v in parameters.items()}
    start = torch.get_rng_state()
    baseline, states, rng = analysis.capture(net, x, save_rng=True)
    end = torch.get_rng_state()
    assert len(states) == len(rng) == 9
    assert len({v.data_ptr() for v in states}) == 9
    assert torch.equal(start, rng[0]) and torch.equal(end, rng[-1])
    assert not any(torch.equal(a, b) for a, b in zip(rng, rng[1:]))
    pristine = [s.clone() for s in states]
    for i in range(8):
        # A replay must not depend on the ambient RNG state left by the caller.
        torch.rand(7)
        torch.testing.assert_close(analysis.replay(net, states, rng, i, 1.), baseline, rtol=0, atol=0)
        for factor in (0., .95):
            torch.set_rng_state(start)
            expected = full_forward(net, x, i, factor)
            assert torch.equal(torch.get_rng_state(), end)
            assert not torch.equal(expected, baseline)
            torch.rand(17)
            actual = analysis.replay(net, states, rng, i, factor)
            assert torch.equal(torch.get_rng_state(), end)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    # Skipping the final layer keeps the trained head; the preceding state must be pristine.
    head = net.blocks[-1]
    expected = head.mlp2(head.ln_3(pristine[7]))
    torch.testing.assert_close(analysis.replay(net, states, rng, 7, 0.), expected, rtol=0, atol=0)
    for saved, now in zip(pristine, states):
        torch.testing.assert_close(saved, now, rtol=0, atol=0)
    for name, p in net.named_parameters(remove_duplicate=False):
        assert p is parameters[name]
        torch.testing.assert_close(p, original[name], rtol=0, atol=0)
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in net.modules())


def test_target_defined_hotspots_and_peak_magnitude():
    # With eleven points, the top decile includes two. A large spurious peak at
    # the reference minimum belongs to the remaining region, not the hot region.
    y = np.arange(1., 12.)[None, :]
    pred = np.stack([y, y * .5, y.copy(), y.copy()])
    pred[2, 0, 0] = 21.
    pred[3, 0, -2:] = [11., 10.]
    result = analysis.metrics(pred, y)
    assert result.shape == (4, 1, 4)
    np.testing.assert_allclose(result[0], 0.)
    np.testing.assert_allclose(result[1], .5)
    np.testing.assert_allclose(result[2, 0], [20 / np.linalg.norm(y), 0,
                                              20 / np.linalg.norm(y[:, :-2]), 10 / 11])
    np.testing.assert_allclose(result[3, 0], [np.sqrt(2) / np.linalg.norm(y),
                                              np.sqrt(2) / np.linalg.norm(y[:, -2:]), 0, 0])


def test_ablate_batch_draw_and_condition_order(cpu_backend):
    net = analysis.shared.build_model(2, 91, CPU, **SHAPE).eval()
    x = torch.randn(3, 11, 2)
    y = 10 + torch.rand(3, 11, 1)
    fit = 2 + torch.arange(22.).reshape(2, 11, 1)
    groups = {"test": (x, y), "fit": (x[:2], fit)}
    draws = (101, 102)
    result, checks = analysis.ablate(net, groups, CPU, draws, batch=2)
    assert result.shape == (17, 2, 3, 4)
    assert checks == [0., 0.]
    assert np.isfinite(result).all()
    assert not np.array_equal(result[0, 0], result[0, 1])
    for d, draw in enumerate(draws):
        for condition, position, factor in [(0, None, None), (3, 2, 0.), (16, 7, .95)]:
            torch.random.default_generator.manual_seed(draw)
            parts = [net((b, b, None)) if position is None else full_forward(net, b, position, factor)
                     for b in x.split(2)]
            pred = (torch.cat(parts) * fit.std() + fit.mean()).double()
            expected = (pred - y).norm(dim=(1, 2)) / y.double().norm(dim=(1, 2))
            np.testing.assert_allclose(result[condition, d, :, 0], expected.numpy(), rtol=1e-6, atol=1e-7)
