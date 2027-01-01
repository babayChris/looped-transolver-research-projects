"""Synthetic checks of the matched recipe scaling analysis, without checkpoints or PDE data."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import analyze_recipe_scaling as scaling


def synthetic():
    """Exact 1/k updates, linear state growth, prediction error minimized at step 7."""
    k = np.arange(1, 257, dtype=float)
    traces = np.empty((3, 32, 256, 5))
    traces[:] = np.stack([k, np.ones_like(k), 1 / k, 0.01 + abs(k - 7) / 1000, np.ones_like(k)], -1)
    return traces


class RecipeScalingTest(unittest.TestCase):
    def test_exact_reciprocal_and_one_based_indices(self):
        v = synthetic()
        fixed = scaling.summarize(v, "LF4I")
        for name in ("beta", "beta_16_64", "beta_65_128", "beta_129_256"):
            self.assertAlmostEqual(fixed[name], 1)
        self.assertAlmostEqual(fixed["reciprocal_mape"], 0)
        self.assertAlmostEqual(fixed["state_growth"], 4)
        self.assertAlmostEqual(fixed["update_growth"], 1)
        self.assertAlmostEqual(fixed["relative_update_growth"], 0.25)
        self.assertEqual(fixed["argmin"], 7)
        self.assertAlmostEqual(fixed["min_error"], 0.01)
        self.assertAlmostEqual(fixed["error"]["256"], 0.259)
        self.assertAlmostEqual(fixed["change_max_32"], 0.035 / 0.013 - 1)
        self.assertAlmostEqual(fixed["change_8_32"], 0.035 / 0.011 - 1)
        self.assertAlmostEqual(fixed["change_64_256"], 0.259 / 0.067 - 1)
        for arm in ("LR", "LRI", "LF8I"):
            cell = scaling.summarize(v, arm)
            self.assertEqual(cell["train_max"], 8)
            self.assertEqual(cell["change_max_32"], fixed["change_8_32"])

    def test_aggregate_curve_before_fitting_and_paired_seed_changes(self):
        v = synthetic()
        k = np.arange(1, 257, dtype=float)
        slopes = np.array([0.5, 1.0, 1.5])
        v[..., 2] = k ** -slopes[:, None, None]
        v[..., 1] = v[..., 2] * v[..., 0]
        v[:, :, 7, 3] = np.array([0.1, 0.2, 0.4])[:, None]
        v[:, :, 31, 3] = np.array([0.2, 0.1, 0.4])[:, None]
        row = scaling.summarize(v, "LR")
        np.testing.assert_allclose(row["beta_by_seed"], slopes)
        np.testing.assert_allclose(row["beta_range"], [0.5, 1.5])
        np.testing.assert_allclose(row["change_8_32_by_seed"], [1, -0.5, 0])
        self.assertAlmostEqual(row["change_8_32"], 0)
        curve = (k[64:] ** -slopes[:, None]).mean(0)
        expected = -np.polyfit(np.log(k[64:]), np.log(curve), 1)[0]
        self.assertAlmostEqual(row["beta"], expected)
        self.assertNotAlmostEqual(row["beta"], slopes.mean())

    def test_factorial_excludes_fixed_eight(self):
        cells = {}
        for arm, value in zip(("LF4", "LF4I", "LR", "LRI", "LF8I"), (1, 3, 4, 8, 100)):
            cells[f"{arm}/c4_g33"] = dict(scaling.summarize(synthetic(), arm), beta=value)
        factors = scaling.factorial(cells, "c4_g33")
        self.assertEqual(factors["beta"], {"random_minus_fixed": 4, "injection_minus_none": 3,
                                          "interaction": 2})

    def test_requires_complete_matched_rows_and_finite_values(self):
        v = synthetic()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            scaling.summarize(v[:2], "LRI")
        v[0, 31, -1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            scaling.summarize(v, "LRI")

    def test_end_to_end_with_both_noise_modes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "recipe-scaling"
            darcy = ("c4_g33", "c32_g33")
            arms = ("LF4", "LF4I", "LR", "LRI", "LF8I")
            for folder, datasets in (
                (base / "darcy8", darcy),
                (base / "elasticity", ("elasticity",)),
                (base / "pipe33", ("pipe33",)),
            ):
                folder.mkdir(parents=True)
                for filename, noise in (("traces.npz", False), ("traces_noise.npz", True)):
                    v = synthetic().astype(np.float32)
                    if noise:
                        v[..., 3] *= 2
                    np.savez_compressed(folder / filename, **{f"{a}/{d}": v for d in datasets for a in arms})
            scaling.main(["--base", str(base)])
            results = json.loads((base / "summary.json").read_text())
            with (base / "summary.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 40)
            self.assertEqual(len(results["noise_off"]), 20)
            self.assertAlmostEqual(results["noise_on"]["LF8I/c4_g33"]["min_error"], 0.02)
            self.assertAlmostEqual(results["noise_off"]["LF8I/pipe33"]["min_error"], 0.01)
            np.savez(base / "darcy8/traces.npz")
            with self.assertRaisesRegex(ValueError, "missing or unexpected"):
                scaling.analyze(base)
