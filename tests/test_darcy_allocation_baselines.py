"""Data-independent checks for the fresh Darcy comparison."""
import unittest
import numpy as np

from scripts.darcy_allocation_baselines import REFERENCE, add_columns, compare
from scripts.recipe_accuracy import weights


class DarcyComparisonTests(unittest.TestCase):
    def test_pairing_preserves_fixed_ratio(self):
        ref = np.array([[1, 4, 3], [21, 15, 9]], dtype=float)
        candidate = ("DEQ", 5)
        series = {candidate: 0.75 * ref, REFERENCE: ref}
        result = compare(series, weights(2, 3, 500))
        self.assertAlmostEqual(result[candidate]["gain_vs_lf8i8"], 0.25)
        np.testing.assert_allclose(result[candidate]["ci95_vs_lf8i8"], [0.25, 0.25])
        np.testing.assert_allclose(result[REFERENCE]["ci95_vs_lf8i8"], [0, 0])
        np.testing.assert_allclose(result[candidate]["seed_errors"], ref.mean(1) * 0.75)

    def test_gain_is_ratio_of_means(self):
        series = {REFERENCE: np.array([[1.0, 3.0]]), ("U8", 8): np.array([[3.0, 3.0]])}
        result = compare(series, weights(1, 2, 20))
        self.assertEqual(result["U8", 8]["gain_vs_lf8i8"], -0.5)

    def test_archive_alignment(self):
        cfg = {"seeds": [0, 1, 2], "n_test": 4}
        a = (np.arange(36) + 1).reshape(3, 4, 3)
        series = {}
        add_columns(series, "LF4", a, [1, 4, 12], [12, 4], cfg)
        np.testing.assert_array_equal(series["LF4", 4], a[..., 1])
        np.testing.assert_array_equal(series["LF4", 12], a[..., 2])
        for bad in [a.transpose(1, 0, 2), a * np.nan, a[..., :1]]:
            with self.assertRaises(ValueError):
                add_columns(series, "LF4", bad, [1, 4, 12], [4], cfg)


if __name__ == "__main__":
    unittest.main()
