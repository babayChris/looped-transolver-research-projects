"""Offline allocation tests on synthetic trajectories, including the held-out leakage checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from looped_transolver import allocation as a


def synthetic():
    rng = np.random.default_rng(73)
    data = {}
    for name in a.FAMILIES:
        shape = 3, 32, 2, len(a.group_keys(name)), 32
        s = rng.uniform(1, 5, size=shape)
        u = rng.uniform(0.1, 1, size=shape)
        e = rng.uniform(0.2, 0.8, size=shape)
        e[..., 15] = e[..., 7] - 0.15 * u[..., 7]
        c = rng.uniform(-1, 1, size=shape)
        data[name] = np.stack([s, u, u/s, e, c], -1)
    return data


class AllocationTests(unittest.TestCase):
    def test_features_and_floor(self):
        t = np.arange(1, 33, dtype=float)
        x = np.stack([t**2, t**0.5, t**(-1.5), t*0, t*0 + 0.8], -1)[None]
        for k in a.DEPTHS:
            np.testing.assert_allclose(a.features(x, k), [[-1.5*np.log(k), 0.8, 2, 0.5, 1.5]])
        np.testing.assert_allclose(a.beta_window(x), [1.5])
        x[..., :3] = 0
        values = a.features(x, 8)
        self.assertTrue(np.isfinite(values).all())
        self.assertAlmostEqual(values[0, 0], np.log(a.FLOOR))

    def test_tied_midpoints_and_budget(self):
        x = np.array([[5, 1], [2, 1], [2, 1], [9, 1]])
        np.testing.assert_array_equal(a.center_ranks(x), [[0.125, 0], [-0.25, 0], [-0.25, 0], [0.375, 0]])
        ids = np.arange(8)
        order = np.array([2, 3, 1, 0, 6, 5, 4, 7])
        mask = a.top_half(np.ones(8), ids)
        self.assertEqual(mask.sum(), 4)
        np.testing.assert_array_equal(a.top_half(np.ones(8), ids[order]), mask[order])
        with self.assertRaises(ValueError):
            a.top_half(np.arange(5), np.arange(5))

    def test_future_and_target_randomization_after_fit(self):
        traces = synthetic()
        freeze = a.freeze({k: a.prepare(traces, k) for k in a.DEPTHS}, {})
        rng = np.random.default_rng(11)
        for k in a.DEPTHS:
            x = traces["darcy8"][0, :, 0, 0]
            expected = a.score_group(x, k, freeze)
            altered = x.copy()
            altered[:, k:] = rng.normal(size=altered[:, k:].shape)
            altered[..., 3] = rng.normal(size=altered.shape[:-1])
            after = a.score_group(altered, k, freeze)
            truncated = a.score_group(x[:, :k], k, freeze)
            for p in a.COLUMNS:
                np.testing.assert_array_equal(expected[p], after[p])
                np.testing.assert_array_equal(expected[p], truncated[p])

    def test_darcy_holdout_removes_both_contrasts_and_never_fits_noisy_outcomes(self):
        traces = synthetic()
        cases = a.original_indices()
        original = a.sample(a.prepare(traces, 8), cases)
        # Modify held-out labels, across both contrasts and every seed, plus
        # every noisy training label in both of the other PDEs.
        traces["darcy8"][..., 3] *= -1
        for name in a.FAMILIES:
            traces[name][:, :, 1, :, :, 3] += 10
        changed = a.sample(a.prepare(traces, 8), cases)
        old_w, old_scores, _, _ = a.predict_fold(original, "darcy8")
        new_w, new_scores, _, _ = a.predict_fold(changed, "darcy8")
        for p in a.COLUMNS:
            np.testing.assert_array_equal(old_w[p], new_w[p])
            np.testing.assert_array_equal(old_scores[p], new_scores[p])

    def test_refit_per_resample_and_exact_uniform_expectation(self):
        data = a.prepare(synthetic(), 8)
        indices = a.bootstrap_indices(7)
        combined = a.evaluate(data, indices)
        for rep in range(7):
            subset = {f: (s[rep:rep+1], c[rep:rep+1]) for f, (s, c) in indices.items()}
            single = a.evaluate(data, subset)
            for name in a.FAMILIES:
                np.testing.assert_allclose(combined[name][rep], single[name][0])
                costs = dict(zip(a.POLICIES, single[name][0, 0, :, 0].T))
                np.testing.assert_allclose(costs["random"], 0.5*(costs["stop"] + costs["double"]))
                for p in ("current", "beta", "slopes", "random"):
                    self.assertTrue((costs["oracle"] <= costs[p] + 1e-12).all())
        # All thresholds and sampled geometry IDs remain paired. Only seed and
        # case indices vary by family, never by recipe or by test contrast.
        for name, (seeds, cases) in indices.items():
            self.assertEqual(cases.shape, (7, 32))
            self.assertEqual(seeds.shape, (7, 3))
            np.testing.assert_array_equal(cases, a.bootstrap_indices(7)[name][1])

    def test_pool_normalizes_before_equal_family_weighting(self):
        estimates = {}
        for j, name in enumerate(a.FAMILIES):
            n = len(a.group_keys(name))
            v = np.ones((1, 2, n, 2, len(a.POLICIES)))
            v[..., 0, 0] = np.arange(1, n+1)
            v[..., 0, 1] = v[..., 0, 0] * (j + 1)
            v[..., 1, 1] = 0.125 * j
            estimates[name] = v
        pooled = a.pool(estimates)
        np.testing.assert_allclose(pooled[..., 0, 0], 1)
        np.testing.assert_allclose(pooled[..., 0, 1], 2)
        np.testing.assert_allclose(pooled[..., 1, 1], 0.125)

    def test_freeze_and_decisions_round_trip(self):
        traces = synthetic()
        prepared = {k: a.prepare(traces, k) for k in a.DEPTHS}
        frozen = json.loads(json.dumps(a.freeze(prepared, {})))
        self.assertEqual(sorted(frozen["coefficients"]), ["16", "4", "8"])
        with TemporaryDirectory() as dest:
            out = Path(dest)
            summary = a.analyze_depth(prepared[8], 8, 7, 4, out)
            fold = {"coefficients": {"8": summary["fold_coefficients"]["darcy8"]}}
            with np.load(out / "decisions_8.npz", allow_pickle=False) as decisions:
                for mode_id, mode in enumerate(a.MODES):
                    for group, key in enumerate(a.group_keys("darcy8")):
                        x = traces["darcy8"][:, :, mode_id, group]
                        expected = a.score_group(x, 8, fold)
                        for p in a.COLUMNS:
                            np.testing.assert_allclose(decisions[f"{mode}/{key}/score/{p}"], expected[p])
                            mask = a.top_half(expected[p], range(32))
                            self.assertTrue((mask.sum(-1) == 16).all())
                            np.testing.assert_array_equal(decisions[f"{mode}/{key}/continue/{p}"], mask)
                            loss = np.where(mask, x[:, :, 15, 3], x[:, :, 7, 3])
                            cell = summary[mode]["cells"][key]["loss"][p]
                            self.assertAlmostEqual(cell["point"], loss.mean())
