"""Recipe dataset layout and leakage guards without downloading the full benchmarks."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from looped_transolver import benchmarks, recipe_data


class RecipeDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)

    def test_pipe_mesh_sampling_alignment_and_splits(self):
        # Broadcast mock native arrays rather than materializing the 1.5 GB archive.
        rows = np.arange(2310, dtype=np.float32)[:, None, None]
        i, j = np.indices((129, 129), dtype=np.float32)
        shape = (2310, 129, 129)
        fields = {
            "Pipe_X.npy": np.broadcast_to(rows, shape),
            "Pipe_Y.npy": np.broadcast_to(1000 * i + j, shape),
            "Pipe_Q.npy": np.broadcast_to(np.stack([i - j, i, j]), (2310, 3, 129, 129)),
        }
        with patch.object(np, "load", lambda p, mmap_mode: fields[p.name]):
            manifest = recipe_data.prepare("pipe33", self.cache, self.cache)
        self.assertEqual(manifest["splits"]["test"], [1000, 1200])
        self.assertEqual(manifest["shapes"]["train_x"], [900, 1089, 2])
        self.assertEqual(manifest["shapes"]["val_y"], [100, 1089, 1])
        path = self.cache / "pipe33.npz"
        self.assertEqual(manifest["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path) as data:
            np.testing.assert_array_equal(data["test_x"][:, 0, 0], np.arange(1000, 1200))
            np.testing.assert_array_equal(data["val_x"][:, 0, 0], np.arange(900, 1000))
            np.testing.assert_array_equal(data["train_x"][0, :, 1], (1000*i + j)[::4, ::4].ravel())
            np.testing.assert_array_equal(data["test_y"][0, :, 0], (i - j)[::4, ::4].ravel())
        self.assertEqual(benchmarks.channels(self.cache, "pipe33"), (2, 1))
        self.assertEqual(recipe_data.prepare("pipe33", self.cache, self.cache), manifest)
        with self.assertRaisesRegex(ValueError, "val_fraction"):
            recipe_data.prepare("pipe33", self.cache, self.cache, 0.2)

    def test_wrong_native_grid_rejected_even_for_same_number_of_points(self):
        wrong = np.broadcast_to(np.array(0.), (2310, 43, 387))
        with patch.object(np, "load", return_value=wrong), self.assertRaisesRegex(ValueError, "129x129"):
            recipe_data.prepare("pipe33", self.cache, self.cache)
        self.assertFalse((self.cache / "pipe33.npz").exists())

    def test_native_elasticity_uses_last_200_and_holds_out_validation(self):
        rows = np.arange(2000, dtype=np.float32)
        xy = np.broadcast_to(rows, (972, 2, 2000))
        sigma = np.broadcast_to(rows + 0.5, (972, 2000))
        with patch.object(np, "load", side_effect=[sigma, xy]):
            info = recipe_data.prepare("elasticity", self.cache, self.cache)
        self.assertEqual(info["splits"]["test"], [1800, 2000])
        data, sets = benchmarks.load(self.cache, "elasticity")
        self.assertEqual(tuple(data["train"][0].shape), (900, 972, 2))
        self.assertEqual(tuple(sets["val"][0].shape), (100, 972, 2))
        np.testing.assert_array_equal(sets["test"][1][:, 0, 0].numpy(), rows[1800:] + 0.5)
        self.assertAlmostEqual(float(data["stats"]["u_mean"][0]), 450.0, places=3)

    def test_leakage_across_splits_blocks_writing_or_using_cache(self):
        x = np.broadcast_to(np.arange(1200, dtype=np.float32)[:, None, None], (1200, 972, 2)).copy()
        y = x[..., :1].copy()
        x[1000] = x[8]
        with patch.object(benchmarks, "elasticity", return_value=(x[:1000], y[:1000], x[1000:], y[1000:])):
            with self.assertRaisesRegex(ValueError, "train row 8 and test row 1800"):
                recipe_data.prepare("elasticity", self.cache, self.cache)
        path = self.cache / "elasticity.npz"
        self.assertFalse(path.exists())
        np.savez(path, train_x=x[:900], train_y=y[:900], val_x=x[900:1000], val_y=y[900:1000],
                 test_x=x[1000:], test_y=y[1000:])
        with self.assertRaisesRegex(ValueError, "leakage"):
            recipe_data.prepare("elasticity", self.cache, self.cache)


if __name__ == "__main__":
    unittest.main()
