import unittest

import numpy as np
from scripts import recipe_accuracy as ra


class TestAccuracy(unittest.TestCase):
    def test_paired_growth(self):
        counts = [4, 8, 32, 64, 256]
        per_case = np.arange(1, 601).reshape(3, 200, 1) * np.array([1., 2., 4., 8., 7.])
        w = ra.weights(3, 200, 100)
        np.testing.assert_allclose(w.sum(axis=1), 1.)
        fixed, _ = ra.describe("LF4I", per_case, counts, w)
        random, _ = ra.describe("LRI", per_case, counts, w)
        self.assertEqual(fixed["argmin"], 4)
        np.testing.assert_allclose(fixed["max_32"]["ci"], [3., 3.])
        np.testing.assert_allclose(random["max_32"]["ci"], [1., 1.])
        np.testing.assert_allclose(random["64_256"]["ci"], [-.125, -.125])
        self.assertEqual(random["64_256"]["fraction_worse"], 0.)

    def test_uncertainty_of_a_curve(self):
        v = np.zeros((3, 32, 256, 5))
        v[..., 2] = np.arange(1., 257.)**-1.033
        v[..., 2] *= np.arange(1., 97.).reshape(3, 32, 1)
        beta, interval, draws = ra.beta_precision(v, ra.weights(3, 32, 100))
        np.testing.assert_allclose(beta, 1.033)
        np.testing.assert_allclose(interval, [1.033, 1.033])
        np.testing.assert_allclose(draws, 1.033)
