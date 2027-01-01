"""LT7 split integrity, inference pairing, and resuming on a small synthetic .mat file."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import torch

from looped_transolver import lt7


class PlasticityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / "plasticity/plas_N987_T20.mat"
        self.raw.parent.mkdir()
        self.cfg = json.loads((Path(__file__).parents[1] / "configs/lt7.json").read_text())
        self.cfg.update(data_shape=[987, 2, 2, 2, 2], seeds=[0], width=4, heads=1, slices=2,
                        epochs=1, batch_size=101, eval_batch=40, bootstrap_reps=500)
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(987, 2))
        self.y = rng.normal(size=self.cfg["data_shape"])
        self.y[808:888] += 3  # Make accidental use of test rows in normalization obvious.
        self.x[888:], self.y[888:] = self.x[:99], self.y[:99]
        savemat(self.raw, {"input": self.x, "output": self.y})

    def test_copies_channel_order_and_train_normalization(self):
        lt7.prepare(self.raw, self.root, self.cfg["data_shape"])
        x, y, target, stats = lt7.tensors(self.root, 808, torch.device("cpu"))
        torch.testing.assert_close(x[907:], x[19:99], rtol=0, atol=0)
        torch.testing.assert_close(y[907:], y[19:99], rtol=0, atol=0)
        np.testing.assert_array_equal(y[0, 0].numpy(), self.y[0, 0, 0].T.astype("f").ravel())
        torch.testing.assert_close(stats["u_mean"], y[:808].mean((0, 1)))
        torch.testing.assert_close(target.mean((0, 1)), torch.zeros(4), rtol=0, atol=1e-6)
        self.y[907, 0, 0, 0, 0] += 1e-10  # Detect before conversion to float32.
        savemat(self.raw, {"input": self.x, "output": self.y})
        with self.assertRaisesRegex(ValueError, "copies"):
            lt7.prepare(self.raw, self.root, self.cfg["data_shape"])

    def test_ratio_pairs_seeds_but_does_not_pair_cases(self):
        flat = np.repeat(np.array([[1.0], [2.0], [3.0]]), 80, axis=1)
        for multiplier, verdict in [(2, "supported"), (1.2, "inconclusive"), (1, "contradicted")]:
            result = lt7.compare(multiplier * flat, flat, self.cfg)
            self.assertEqual(result["decision"], verdict)
            for key in ("low", "point", "high"):
                self.assertAlmostEqual(result[key], multiplier)
        varied = flat * np.arange(1, 81)
        result = lt7.compare(varied, varied, self.cfg)
        self.assertLess(result["low"], 1)
        self.assertGreater(result["high"], 1)

    def invoke(self, name):
        config_path = self.root / "lt7.json"
        config_path.write_text(json.dumps(self.cfg))
        out = self.root / name
        cli = ["lt7", "--config", str(config_path), "--root", str(self.root), "--output", str(out),
               "--threads", "1"]
        prev_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev_threads)
        with patch("sys.argv", cli), patch.object(torch.cuda, "is_available", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            lt7.main()
        return out

    def test_end_to_end_and_resume(self):
        out = self.invoke("run")
        for arm, n, steps in [("U8", 808, 8), ("U8-legacy", 900, 9)]:
            trial = f"{arm}_seed0.json"
            record = json.loads((out / "records" / trial).read_text())
            self.assertEqual(record["train_rows"], n)
            self.assertEqual(record["optimizer_steps"], steps)
            errors = json.loads((out / "evals" / trial).read_text())
            self.assertEqual(len(errors["copied"]), 80)
            self.assertEqual("clean" in errors, arm == "U8")
        with patch.object(lt7, "train", side_effect=AssertionError("repeated a completed run")):
            self.invoke("run")
        self.cfg["epochs"] += 1
        with self.assertRaisesRegex(ValueError, "different configurations"):
            self.invoke("run")

    def test_partial_checkpoint_restores_rng_and_schedule(self):
        self.cfg.update(epochs=26, batch_size=1024)
        write = lt7.write_atomic

        def interrupt(path, writer):
            write(path, writer)
            if path.parent.name == "progress":
                raise InterruptedError("after epoch 25")

        with patch.object(lt7, "write_atomic", interrupt), self.assertRaises(InterruptedError):
            self.invoke("resumed")
        resumed = self.invoke("resumed")
        full = self.invoke("uninterrupted")
        self.assertEqual((full / "summary.json").read_bytes(), (resumed / "summary.json").read_bytes())
        self.assertEqual(list((resumed / "progress").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
