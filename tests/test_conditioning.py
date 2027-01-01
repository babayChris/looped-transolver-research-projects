"""Checks on the isolated attention conditioning experiment."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from looped_transolver import conditioning as study, contrast, looping
from looped_transolver.model import set_slice_noise


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "conditioning.json"


def small_config():
    cfg = study.load_config(CONFIG)
    cfg.update(width=16, heads=2, slices=4, reference_depth=2, n_train=8, n_val=3, n_test=3,
               train_grid=9, base_grid=9, test_grids=[9], epochs=1, batch_size=2, eval_batch=3,
               eval_seeds=[99], expected_sha256={}, seeds=[0], bootstrap_reps=20)
    return cfg


class ConditioningTest(unittest.TestCase):
    def test_initialization_and_loop_draws_match(self):
        cfg = small_config()
        original = looping.build(cfg["arms"]["LRI"], 1, cfg)
        ac = study.build_ac(cfg["arms"]["AC"], 1, cfg)
        self.assertEqual(ac.unique_parameters(), original.unique_parameters())
        torch.testing.assert_close(ac.state_dict(), original.state_dict(), rtol=0, atol=0)
        draws = []
        for model in (ac, original):
            rng = torch.Generator().manual_seed(2)
            draws.append([model.sample_train_loops(rng) for _ in range(32)])
        self.assertEqual(draws[0], draws[1])

    def test_attention_is_conditioned_but_mlp_receives_unshifted_state(self):
        cfg = small_config()
        ac = study.build_ac(cfg["arms"]["AC"], 0, cfg)
        set_slice_noise(ac, False)
        block = ac.core.blocks[0]
        h, e = torch.randn(2, 2, 9, cfg["width"])
        z = h + e
        mid = h + block.Attn(block.ln_1(z))
        actual = ac.step(h, e)
        torch.testing.assert_close(actual, mid + block.mlp(block.ln_2(mid)))
        self.assertFalse(torch.allclose(actual + e, block(z)))
        torch.testing.assert_close(ac.step(h, torch.zeros_like(e)), block(h))
        x = torch.randn(2, 9, 3)
        preds, delta = ac.loop_outputs(x, [2, 4], trace=True)
        self.assertEqual(delta.shape, (2, 4))
        torch.testing.assert_close(preds[4], ac(x, loops=4))
        ac(x, loops=3).square().mean().backward()
        for module in (block.Attn.in_project_x, block.mlp.linear_post):
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(float(module.weight.grad.abs().sum()), 0)

    def test_fresh_paired_evaluation_and_resume(self):
        cfg = small_config()
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, fresh, out = root / "train", root / "fresh", root / "results"
            contrast.generate(data, cfg)
            contrast.generate(fresh, dict(cfg, data_seed=333))
            (root / "recipe.json").write_text(json.dumps(cfg))
            config = root / "config.json"
            config.write_text(json.dumps({"recipe": "recipe.json"}))
            original = looping.build(cfg["arms"]["LRI"], 0, cfg)
            checkpoint = root / "LRI_seed0.pt"
            torch.save(original.state_dict(), checkpoint)
            digest = study.sha256(checkpoint)
            args = ["--config", str(config), "--data", str(data), "--checkpoints", str(root),
                    "--fresh", str(fresh), "--output", str(out)]
            with self.assertRaisesRegex(ValueError, "identical to LT1"):
                study.input_hashes(cfg, data, root, data)
            threads = torch.get_num_threads()
            try:
                study.main(args)
                ac_path = out / "checkpoints/AC_seed0.pt"
                stamp = ac_path.stat().st_mtime_ns
                study.main(args)
                self.assertEqual(stamp, ac_path.stat().st_mtime_ns)
            finally:
                torch.set_num_threads(threads)
            self.assertEqual(digest, study.sha256(checkpoint))
            results = json.loads((out / "summary.json").read_text())["levels"]
            self.assertEqual(set(results), {"c4_g9", "c32_g9"})
            for level in results.values():
                lri = level["mean_error"]["LRI"]
                ac = level["mean_error"]["AC"]
                self.assertEqual(list(map(int, ac)), cfg["eval_loops"])
                self.assertAlmostEqual(level["gain_AC_over_LRI"]["32"]["point"], 1 - ac["32"] / lri["32"])
                self.assertAlmostEqual(level["within_arm_gain"]["AC"]["8_to_32"]["point"], 1 - ac["32"] / ac["8"])
