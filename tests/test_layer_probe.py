"""Synthetic CPU controls for streaming layer probes."""
import numpy as np
import pytest

from scripts import layer_probe as probe


def reference(x, y, test):
    """Independent dense least squares with explicit ridge pseudo-observations."""
    x, y, test = (np.asarray(a, dtype=np.float64) for a in (x, y, test))
    n, d = x.shape
    keep = np.ptp(x, axis=0) != 0
    mean, scale = x.mean(0), x.std(0)
    scale[~keep] = 1
    z, out = (x - mean) / scale, (test - mean) / scale
    z[:, ~keep] = out[:, ~keep] = 0
    augmented = np.vstack([z, np.sqrt(n * 1e-4) * np.eye(d)])
    centered = np.vstack([y - y.mean(0), np.zeros((d, y.shape[1]))])
    w = np.linalg.lstsq(augmented, centered, rcond=None)[0]
    return out @ w + y.mean(0)


def test_unequal_batches_match_dense_reference(monkeypatch):
    rng = np.random.default_rng(78)
    # Strided float32 inputs with collinear and constant channels.
    x = rng.normal(size=(3, 81, 14)).astype("f")[:, :, ::2]
    x[:, 40:, :] += 4.0
    x[:, :, 2] = x[:, :, 1]
    x[0, :, 3] = .123
    y = (x[1, :, :3] + np.array([5, 17, -2], dtype="f")).astype("f")
    held = rng.normal(loc=-1, size=(3, 13, 7)).astype("f")
    original = [a.copy() for a in (x, y, held)]
    reference_predictions = np.stack([reference(f, y, h) for f, h in zip(x, held)])
    full = probe.RidgeMoments().add(x, y).solve()
    monkeypatch.setattr(probe, "_ROWS", 11)
    fit = probe.RidgeMoments()
    for ix in (slice(0, 1), slice(1, 40), slice(40, 45), slice(45, None)):
        fit.add(x[:, ix], y[ix])
    assert fit.n == len(y)
    streamed = fit.solve()
    for model in (streamed, full):
        pred = model.predict(held)
        assert pred.shape == (3, 13, 3) and pred.dtype == np.float64
        np.testing.assert_allclose(pred, reference_predictions, atol=2e-11, rtol=2e-11)
    for a, expected in zip((x, y, held), original):
        np.testing.assert_array_equal(a, expected)
    # Further updates must leave the fitted predictor unchanged.
    fit.add(x[:, :1], y[:1])
    np.testing.assert_allclose(streamed.predict(held), reference_predictions, atol=2e-11)


def test_centering_does_not_discard_between_geometry_signal():
    fit = probe.RidgeMoments()
    for value, size in ((-3., 2), (1., 3), (4., 1)):
        x = np.full((1, size, 1), value)
        fit.add(x, 12. + 7. * x[0])
    held = np.array([[[10.], [12.]]])
    mean = (-3 * 2 + 1 * 3 + 4) / 6
    expected = 12 + 7 * mean + 7 * (held - mean) / 1.0001
    np.testing.assert_allclose(fit.solve().predict(held), expected, rtol=1e-12)


def test_intercept_only_and_constant_training_targets():
    x = np.full((2, 15, 3), .1)
    y = np.column_stack([np.arange(15.), np.full(15, -.23)])
    fit = probe.RidgeMoments().add(x[:, :7], y[:7]).add(x[:, 7:], y[7:]).solve()
    held = np.full((2, 5, 3), 10000.)
    np.testing.assert_array_equal(fit.weights, 0.)
    np.testing.assert_allclose(fit.predict(held), np.broadcast_to(y.mean(0), (2, 5, 2)))
    single = probe.RidgeMoments().add(x[:, :1], y[:1]).solve()
    np.testing.assert_array_equal(single.predict(held), np.broadcast_to(y[0], (2, 5, 2)))


def test_scale_and_translation_controls():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(2, 67, 3))
    test = rng.normal(loc=5, size=(2, 11, 3))
    y = 9 + x[0, :, :1]
    scale = np.array([.001, 11., -1300.])
    offset = np.array([.3, 1e5, -90.])
    original = probe.RidgeMoments().add(x, y).solve().predict(test)
    transformed = probe.RidgeMoments().add(x * scale + offset, y + 8).solve()
    np.testing.assert_allclose(transformed.predict(test * scale + offset), original + 8, atol=1e-10)


def test_r2_controls_use_pooled_test_mean(monkeypatch):
    monkeypatch.setattr(probe, "_ROWS", 3)
    y = np.column_stack([np.arange(9.), np.full(9, .1)])
    preds = np.stack([y, np.broadcast_to(y.mean(0), y.shape), 2 * y.mean(0) - y])
    scores = probe.test_r2(y, preds)
    assert scores.shape == (3, 2)
    np.testing.assert_allclose(scores[:, 0], [1, 0, -3], atol=1e-14)
    assert np.isnan(scores[:, 1]).all()


def test_layer_specific_signal_and_constant_control():
    rng = np.random.default_rng(18)
    train = rng.normal(size=(2, 200, 4)).astype("f")
    held = rng.normal(loc=3., size=(2, 70, 4)).astype("f")
    train[1] = 0.
    y = 4 + train[0, :, :2]
    truth = 4 + held[0, :, :2]
    fit = probe.RidgeMoments().add(train, y).solve()
    scores = probe.test_r2(truth, fit.predict(held))
    assert (scores[0] > .99999).all()
    assert (scores[1] < 0).all()


def test_invalid_rows_are_rejected_before_updates():
    fit = probe.RidgeMoments()
    with pytest.raises(ValueError):
        fit.solve()
    x, y = np.ones((2, 5, 3)), np.ones((5, 2))
    fit.add(x, y)
    for wrong, target in [(x[0], y), (x, y[:4]), (x[:, :, :2], y), (x, y[:, 0]),
                          (x, y[:, :1]), (x[:, :0], y[:0]), (x, y * np.inf)]:
        with pytest.raises(ValueError):
            fit.add(wrong, target)
    x[-1, -1, -1] = np.nan
    with pytest.raises(ValueError):
        fit.add(x, y)
    assert fit.n == 5
    with pytest.raises(ValueError):
        fit.solve().predict(x[:1])
    with pytest.raises(ValueError):
        probe.test_r2(y, np.ones((2, 4, 2)))
