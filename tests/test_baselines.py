import numpy as np
import pytest
import torch

from looped_transolver import contrast
from looped_transolver.baselines import make_baseline

NAMES = ["DEQ", "IRNO"]


def random_inputs(batch, grid, seed=0):
    gen = torch.Generator().manual_seed(seed)
    coords = torch.from_numpy(contrast.grid_coordinates(grid)).expand(batch, -1, -1)
    log_a = torch.randn(batch, grid * grid, 1, generator=gen)
    return torch.cat([coords, log_a], -1)


@pytest.fixture(scope="module")
def real_data(tmp_path_factory):
    """8 real two-phase Darcy cases on a 33-point grid, standardised as the runner does."""
    out = tmp_path_factory.mktemp("darcy")
    config = {"data_seed": 7, "base_grid": 33, "train_grid": 33, "train_contrast": [2, 8],
              "n_train": 8, "n_val": 2, "n_test": 2, "test_contrasts": [4], "test_grids": [33]}
    contrast.generate(out, config)
    stats = contrast.normalization(out / "train.npz")
    x, u = contrast.tensors(out / "train.npz", stats)
    return x, (u - stats["u_mean"]) / stats["u_std"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("grid", [33, 65])
def test_output_shapes(name, grid):
    model = make_baseline(name, 0).eval()
    x = random_inputs(2, grid)
    with torch.no_grad():
        assert model(x).shape == (2, grid * grid, 1)
        assert model(x, loops=3).shape == (2, grid * grid, 1)


@pytest.mark.parametrize("name", NAMES)
def test_parameter_budget(name):
    assert 600_000 <= make_baseline(name, 0).unique_parameters() <= 1_200_000


@pytest.mark.parametrize("name", NAMES)
def test_loop_outputs_match_forward(name):
    model = make_baseline(name, 0).eval()
    x = random_inputs(3, 33, seed=1)
    counts = [1, 2, 5, 9]
    with torch.no_grad():
        preds, deltas = model.loop_outputs(x, counts)
        assert deltas is None and set(preds) == set(counts)
        for k in counts:
            torch.testing.assert_close(preds[k], model(x, loops=k), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_trace(name):
    model = make_baseline(name, 0).eval()
    preds, deltas = model.loop_outputs(random_inputs(4, 33), [2, 12], trace=True)
    assert deltas.shape == (4, 12)
    assert torch.isfinite(deltas).all() and (deltas >= 0).all()


@pytest.mark.parametrize("name,phase_kwargs", [
    ("DEQ", {"pretrain_steps": 0}), ("DEQ", {"pretrain_steps": 10}),
    ("IRNO", {"base_steps": 0}), ("IRNO", {"base_steps": 10}),
])
def test_gradients_finite(name, phase_kwargs):
    model = make_baseline(name, 0, **phase_kwargs).train()
    x = random_inputs(4, 33)
    y = torch.randn(4, 33 * 33, 1)
    loops = model.sample_train_loops(torch.Generator().manual_seed(0))
    assert loops == model.select_loops
    torch.nn.functional.mse_loss(model(x, loops=loops), y).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    if name == "IRNO" and phase_kwargs["base_steps"]:  # phase 1: only the base operator learns
        assert all(p.grad is None for p in model.refine.parameters())


def test_irno_frozen_base_and_paper_loss():
    model = make_baseline("IRNO", 0, base_steps=1).train()
    x, y = random_inputs(2, 33), torch.randn(2, 33 * 33, 1)
    model(x).pow(2).mean().backward()  # phase 1
    model.zero_grad(set_to_none=True)
    loss = model.paper_loss(x, y)  # phase 2
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.base.parameters())
    assert any(p.grad is not None for p in model.refine.parameters())


def overfit(model, x, y, steps=200):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)

    def evaluate():
        model.eval()
        with torch.no_grad():
            value = float(torch.nn.functional.mse_loss(model(x), y))
        model.train()
        return value

    before = evaluate()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x, loops=model.sample_train_loops(gen)), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return before, evaluate()


@pytest.mark.parametrize("name,kwargs", [
    # Both training phases are exercised: DEQ pretraining then phantom-gradient DEQ training,
    # IRNO base training then frozen-base refinement. Fewer solver steps keep the test fast.
    ("DEQ", {"pretrain_steps": 100, "solver_steps": 8}),
    ("IRNO", {"base_steps": 100}),
])
def test_overfit_real_data(real_data, name, kwargs):
    x, y = real_data
    torch.manual_seed(0)
    model = make_baseline(name, 0, **kwargs)
    before, after = overfit(model, x, y)
    assert np.isfinite(after) and after < 0.2 * before, (before, after)


def counted_flops(model, x, loops):
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(x, loops=loops)
    return int(counter.get_total_flops())


def test_counter_reports_quarter_of_complex_einsum():
    from torch.utils.flop_counter import FlopCounterMode
    from looped_transolver.baselines import SpectralConv2d, uncounted_spectral_flops

    conv, c, m = SpectralConv2d(32, 8), 32, 8
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        conv(torch.randn(1, c, 36, 36))
    assert counter.get_total_flops() == 2 * 2 * c * c * m * m  # FFTs: 0; complex einsum as real
    fft = 2 * 2.5 * c * 36 * 36 * np.log2(36 * 36)
    assert uncounted_spectral_flops(c, m, 36, 36) == round(fft) + 2 * 6 * c * c * m * m


@pytest.mark.parametrize("name", NAMES)
def test_corrected_flops_linear_in_loops(name):
    grid = 33
    model = make_baseline(name, 0).eval()
    x = random_inputs(1, grid)
    total = {k: counted_flops(model, x, k) + model.uncounted_flops(grid * grid, k) for k in (1, 2, 4)}
    unc = {k: model.uncounted_flops(grid * grid, k) for k in (1, 2, 4)}
    per_loop = (total[4] - total[1]) / 3
    assert per_loop > 0
    # The uncounted (spectral) part is exactly affine in loops.
    assert unc[4] - unc[1] == 3 * (unc[2] - unc[1])
    if name == "IRNO":
        # Refiner fully counted; only the base FNO's spectral cost is added, once.
        assert unc[1] == unc[4] > 0
        assert total[4] - total[1] == 3 * (total[2] - total[1])
        assert 50e6 < per_loop < 500e6
    else:
        # Anderson history grows up to m=5, so the counted part is only nearly linear.
        assert abs((total[4] - total[1]) - 3 * (total[2] - total[1])) < 0.1 * (total[4] - total[1])
        width, modes = model.width, model.modes
        einsum_counted = 3 * 2 * 2 * width * width * modes * modes  # 3 Fourier layers per loop
        spectral_share = ((unc[4] - unc[1]) / 3 + einsum_counted) / per_loop
        assert 0.15 < spectral_share < 0.5, spectral_share  # measured about 0.27
        assert 20e6 < per_loop < 60e6
