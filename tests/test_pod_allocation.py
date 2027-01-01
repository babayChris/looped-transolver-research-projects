"""Independent small-array checks of the deterministic POD / kernel regression baseline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import pod_allocation as pod


def direct(x, y, xnew, scale, ridge, rank):
    """Solve for coefficients in the target covariance eigenspace, not query weights."""
    normal = x.std(axis=(0, 1)) + 1e-8
    train_d = np.linalg.norm((x[:, None] - x[None, :]) / normal, axis=(2, 3))
    query_d = np.linalg.norm((xnew[:, None] - x[None, :]) / normal, axis=(2, 3))
    width = scale * np.median(train_d[np.triu_indices(len(x), 1)])
    gram = np.exp(-0.5 * (train_d / width) ** 2)
    cross = np.exp(-0.5 * (query_d / width) ** 2)
    centered = y - y.mean(axis=0)
    basis = np.eye(y.shape[1])
    if rank != "full":
        _, vectors = np.linalg.eigh(centered.T @ centered)
        basis = vectors[:, -rank:]
    coefficients = np.linalg.solve(gram + ridge * np.eye(len(gram)), centered @ basis)
    return y.mean(axis=0) + cross @ coefficients @ basis.T


class PODTests(unittest.TestCase):
    def test_grid_and_selected_prediction_match_direct_solver(self):
        rng = np.random.default_rng(941)
        x = rng.normal(size=(10, 5, 2)) * [20, 0.5] + [39, 17]
        y = rng.normal(size=(10, 5)) + np.arange(5)
        vx = rng.normal(size=(7, 5, 2)) * [20, 0.5] + [39, 17]
        vy = rng.normal(size=(7, 5)) + np.arange(5)
        model = pod.PODKernel(x, y)
        with patch.object(pod, "RIDGES", (1e-3, 0.1)), patch.object(pod, "SCALES", (0.5, 2)):
            best, rows = model.select(vx, vy)
        self.assertEqual(len(rows), 16)
        self.assertEqual({r["rank"] for r in rows}, {1, 2, 4, "full"})
        for settings in rows:
            want = direct(x, y, vx, settings["scale"], settings["ridge"], settings["rank"])
            error = np.mean([np.linalg.norm(v - a) / np.linalg.norm(a) for v, a in zip(want, vy)])
            self.assertAlmostEqual(settings["val_error"], error)
            np.testing.assert_allclose(model.predict(vx, settings), want, atol=1e-12)
        self.assertEqual(best["val_error"], min(r["val_error"] for r in rows))

    def test_validation_chooses_truncated_and_full_without_refitting(self):
        rng = np.random.default_rng(923)
        x = rng.normal(size=(15, 5, 2))
        y = rng.normal(size=(15, 5))
        vx = rng.normal(size=(7, 5, 2))
        model = pod.PODKernel(x, y)
        with patch.object(pod, "RIDGES", (0.001, 0.1)), patch.object(pod, "SCALES", (0.5, 1)):
            for rank in (1, "full"):
                vy = direct(x, y, vx, 1, 0.1, rank)
                chosen, _ = model.select(vx, vy)
                self.assertEqual((chosen["scale"], chosen["ridge"], chosen["rank"]), (1, 0.1, rank))
                self.assertLess(chosen["val_error"], 1e-12)
        np.testing.assert_allclose(model.template, y.mean(axis=0))

    def test_pairing_and_deterministic_candidate(self):
        candidate = np.array([1., 3., 2., 5.])
        ref = np.array([[1., 2., 2., 4.], [2., 8., 1., 3.], [8., 5., 1., 2.]])
        result = pod.compare(candidate, ref, reps=300)
        self.assertAlmostEqual(result["gain_vs_lf8i8"], 1 - candidate.mean() / ref.mean())
        rng = np.random.default_rng(pod.SEED)
        seeds = rng.multinomial(3, [1/3] * 3, size=300)
        cases = rng.multinomial(4, [1/4] * 4, size=300)
        gains, diffs = [], []
        for a, b in zip(seeds, cases):
            ix = np.repeat(np.arange(4), b)
            reference = ref[np.repeat(np.arange(3), a)][:, ix].mean()
            gains.append(1 - candidate[ix].mean() / reference)
            diffs.append(reference - candidate[ix].mean())
        np.testing.assert_allclose(result["ci95_vs_lf8i8"], np.percentile(gains, [2.5, 97.5]))
        np.testing.assert_allclose(result["ci95_difference"], np.percentile(diffs, [2.5, 97.5]))
        constant = pod.compare(candidate, np.tile(candidate, (3, 1)), reps=300)
        np.testing.assert_allclose(constant["ci95_difference"], [0, 0], atol=1e-12)

    def test_rejects_unpaired_and_nonfinite_cases(self):
        for x in (np.ones(3), np.array([1., 1., np.nan, 0.])):
            with self.assertRaises(ValueError):
                pod.compare(x, np.ones((3, 4)))
        with self.assertRaises(ValueError):
            pod.relative_l2(np.ones((2, 3)), np.zeros((2, 3)))

    def test_archive_guard_checks_case_order_and_cache_hash(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "elasticity.npz"
            path.write_bytes(b"mock cache")
            shapes = {k + "_" + f: [cases, 972, channels]
                      for k, cases in (("train", 900), ("val", 100), ("test", 200))
                      for f, channels in (("x", 2), ("y", 1))}
            manifest = dict(dataset="elasticity",
                            data=dict(file=path.name, sha256=pod.digest(path), shapes=shapes,
                                      splits=dict(train=[0, 900], val=[900, 1000], test=[1800, 2000])),
                            config=dict(test_counts=[1, 4, 8, 16], seeds=[0, 1, 2],
                                        eval_seeds=[1001, 1002, 1003, 1004]))
            pod.check_inputs("elasticity", path, manifest)
            manifest["data"]["splits"]["test"] = [1000, 1200]
            with self.assertRaises(ValueError):
                pod.check_inputs("elasticity", path, manifest)
            manifest["data"]["splits"]["test"] = [1800, 2000]
            path.write_bytes(b"different cache")
            with self.assertRaises(ValueError):
                pod.check_inputs("elasticity", path, manifest)


if __name__ == "__main__":
    unittest.main()
