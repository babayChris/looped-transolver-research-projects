"""CPU tests for real early stopping, matched timings and sharded DEQ evaluation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from looped_transolver import deq_efficiency as deq
from looped_transolver.baselines import make_baseline
from looped_transolver.lt0 import bootstrap
from looped_transolver.lt_analysis import first_settled


class DEQEfficiencyTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        self.model = make_baseline("DEQ", 3, width=4, modes=2).eval()
        self.x = torch.randn(5, 81, 3)

    def test_first_crossing_and_batch_cost(self):
        outputs, delta = self.model.loop_outputs(self.x, range(1, 13), trace=True)
        # Force different exit steps within a single batch.
        changes = delta[:, 1].sort().values
        tau = float((changes[1] + changes[2]) / 2)
        expected = first_settled(delta.numpy(), tau)
        self.assertGreater(expected.max(), expected.min())
        calls = []
        hook = self.model.deq_block.register_forward_hook(lambda *args: calls.append(1))
        y, steps, done, executed = deq.adaptive(self.model, self.x, tau=tau, cap=12)
        hook.remove()
        self.assertEqual(len(calls), executed)
        self.assertEqual(executed, expected.max())
        self.assertLess(executed, 12)
        self.assertTrue(done.all())
        np.testing.assert_array_equal(steps.numpy(), expected)
        ref = torch.stack([outputs[int(t)][i] for i, t in enumerate(expected)])
        torch.testing.assert_close(y, ref)

    def test_strict_threshold_and_capped_exit(self):
        # Relative change from the zero state equals 1, so tau = 1 is not crossed.
        y, steps, done, executed = deq.adaptive(self.model, self.x, tau=1, cap=1)
        self.assertFalse(done.any())
        self.assertEqual(executed, 1)
        self.assertTrue((steps == 1).all())
        torch.testing.assert_close(y, self.model(self.x, loops=1))
        y, steps, done, executed = deq.adaptive(self.model, self.x, tau=0, cap=7)
        self.assertFalse(done.any())
        self.assertEqual(executed, 7)
        self.assertTrue((steps == 7).all())
        torch.testing.assert_close(y, self.model(self.x, loops=7))

    def test_paired_change_matches_lt0(self):
        rng = np.random.default_rng(1)
        errors = {k: rng.uniform(0.01, 0.02, (3, 20)) for k in deq.POLICIES}
        result = deq.paired_changes(errors, reps=100)
        ref = bootstrap(lambda d: d["adaptive"].mean() / d["fixed5"].mean() - 1,
                        errors, reps=100)
        for k, v in ref.items():
            self.assertAlmostEqual(result["adaptive_vs_fixed5"]["mean"][k], v)
        self.assertAlmostEqual(result["fixed32"]["p95_case"],
                               np.percentile(errors["fixed32"].mean(0), 95))
        bounds = {"a": {"high": 0.01, "low": 0}}
        self.assertEqual(deq.decision(bounds, 0.01), "within margin")
        bounds["b"] = {"high": 0.02, "low": 0.009}
        self.assertEqual(deq.decision(bounds, 0.01), "inconclusive")
        bounds["b"]["low"] = 0.011
        self.assertEqual(deq.decision(bounds, 0.01), "exceeds margin")

    def test_end_to_end_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = json.loads(Path("configs/lt1-smoke.json").read_text())
            cfg.update(test_grids=[9], train_grid=9, test_contrasts=[4], n_test=16)
            cfg["arms"]["DEQ"]["kwargs"] = {"width": 4, "modes": 2}
            (root / "cfg.json").write_text(json.dumps(cfg))
            for seed in cfg["seeds"]:
                model = deq.build(cfg["arms"]["DEQ"], seed, cfg)
                torch.save(model.state_dict(), root / f"DEQ_seed{seed}.pt")
            rng = np.random.default_rng(4)
            for name in ("train", "test_c4_g9"):
                coeff = rng.choice([3., 12.], (16, 9, 9)).astype(np.float32)
                sol = rng.random((16, 9, 9), dtype=np.float32)
                np.savez(root / f"{name}.npz", coeff=coeff, sol=sol, contrast=np.full(16, 4))
            args = ["--config", str(root / "cfg.json"), "--output", tmp, "--threads", "1",
                    "--data", tmp, "--fresh", tmp, "--checkpoints", tmp, "--device", "cpu"]
            for seed in cfg["seeds"]:
                deq.main(args + ["--phase", "accuracy", "--seed", str(seed)])
            deq.main(args + ["--phase", "timing", "--warmup", "1", "--repeats", "2"])
            deq.main(args + ["--phase", "summarize"])
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["latency"]["c4_g9"]["b16"]["adaptive"]["n"], 4)
            self.assertLess(summary["levels"]["c4_g9"]["adaptive"]["max_abs_trace_difference"],
                            1e-5)
            with np.load(root / "timing.npz") as f:
                order = f["c4_g9/b1/order"]
                self.assertTrue((np.sort(order, axis=-1) == np.arange(3)).all())
                self.assertEqual(f["c4_g9/b16/indices"].shape, (2, 2, 16))
                self.assertTrue((f["c4_g9/b16/fixed5"] > 0).all())
            with self.assertRaises(FileExistsError):
                deq.main(args + ["--phase", "timing"])


if __name__ == "__main__":
    unittest.main()
