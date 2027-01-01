"""Recipe-scaling runner checks on small synthetic CPU tensors, independent of cluster data."""

import json
from pathlib import Path
import unittest

import numpy as np
import torch

from looped_transolver import looping, model
from looped_transolver import recipe_scaling as runner


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")


@torch.inference_mode()
def forward_errors(net, x, y, stats, counts, seed):
    """Use ordinary single-depth forwards, replaying the same noise prefix for each depth."""
    model.set_slice_noise(net.eval(), seed is not None)
    if seed is not None:
        torch.manual_seed(seed)
    rows = []
    for xb, yb in zip(x.split(16), y.split(16)):
        # Only the longest forward consumes RNG for the next batch. Re-seeding
        # every batch would miss an error in RNG alignment after case 16.
        start = torch.get_rng_state()
        errors = []
        for depth in counts:
            torch.set_rng_state(start)
            prediction = net(xb, loops=depth) * stats["u_std"] + stats["u_mean"]
            error = (prediction - yb).flatten(1).norm(dim=1) / yb.flatten(1).norm(dim=1)
            errors.append(error)
        rows.append(torch.stack(errors, dim=1))
    return torch.cat(rows).numpy()


class RecipeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        self.cfg = runner.recipe(CONFIGS / "recipe_scaling.json")
        self.cfg.update(width=8, heads=2, slices=4, test_counts=[1, 4, 8, 256])
        generator = torch.Generator().manual_seed(234)
        self.x = torch.randn(35, 6, 3, generator=generator)
        self.y = torch.randn(35, 6, 1, generator=generator)
        self.stats = {"u_std": 2.5, "u_mean": -0.29}

    def network(self, arm, **shape):
        net = looping.build(self.cfg["arms"][arm], 1, dict(self.cfg, **shape))
        # Increase the tiny untrained attention signal so that one noise draw is
        # distinguishable from four without training a checkpoint.
        with torch.no_grad():
            net.core.blocks[0].Attn.to_out[0].weight.mul_(10)
            net.core.mlp2.weight.mul_(4)
        return net

    def test_lt1_recipe_and_validation_depth(self):
        cfg = runner.recipe(CONFIGS / "recipe_scaling.json")
        original = json.loads((CONFIGS / "lt1.json").read_text())
        for key in ("width", "heads", "slices", "mlp_ratio", "seeds", "batch_size", "lr",
                    "epochs", "eval_seeds", "eval_every", "eval_batch", "reference_depth"):
            self.assertEqual(cfg[key], original[key])
        self.assertEqual(cfg["eval_batch"], runner.BATCH)
        self.assertEqual(max(cfg["test_counts"]), runner.STEPS)
        self.assertEqual(cfg["eval_seeds"], [1001, 1002, 1003, 1004])
        self.assertEqual(set(cfg["arms"]), {"LF4", "LF4I", "LR", "LRI", "LF8I"})
        for arm in cfg["arms"]:
            if arm != "LF8I":
                self.assertEqual(cfg["arms"][arm], original["arms"][arm])
            else:
                self.assertEqual(cfg["arms"][arm], dict(original["arms"]["LF4I"], loops=8))
            self.assertEqual(self.network(arm).select_loops, 4 if arm in ("LF4", "LF4I") else 8)

    def test_four_draw_accuracy_and_single_draw_traces_match_forward(self):
        net = self.network("LF8I")
        result = runner.evaluate(net, self.x, self.y, self.stats, self.cfg, CPU)
        counts = self.cfg["test_counts"]
        draws = np.stack([forward_errors(net, self.x, self.y, self.stats, counts, s)
                          for s in self.cfg["eval_seeds"]])
        off = forward_errors(net, self.x[:32], self.y[:32], self.stats, counts, None)
        self.assertGreater(np.abs(draws[0] - draws.mean(0)).max(), 1e-5)
        self.assertGreater(np.abs(draws[0, :32] - off).max(), 1e-5)
        self.assertEqual(result["accuracy"].shape, (35, len(counts)))
        np.testing.assert_allclose(result["accuracy"], draws.mean(0), rtol=1e-5, atol=1e-6)
        for key, expected in [("traces_noise", draws[0, :32]), ("traces", off)]:
            self.assertEqual(result[key].shape, (32, 256, 5))
            np.testing.assert_allclose(result[key][:, np.array(counts) - 1, 3], expected,
                                       rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_trace_state_order_and_cosine(self):
        for arm in ("LF4", "LRI"):
            net = self.network(arm, input_channels=2)
            x = self.x[:, :, :2].contiguous()
            result = runner.evaluate(net, x, self.y, self.stats, self.cfg, CPU)
            model.set_slice_noise(net, False)
            state = net.embed(x[:16])
            block = net.core.blocks[0]
            updated = block(2 * state) - state if net.inject else block(state)
            step = (updated - state).flatten(1)
            flat = state.flatten(1)
            expected = torch.stack([flat.norm(dim=1), step.norm(dim=1),
                                    step.norm(dim=1) / flat.norm(dim=1),
                                    torch.cosine_similarity(flat, step)], dim=-1)
            np.testing.assert_allclose(result["traces"][:16, 0][:, [0, 1, 2, 4]], expected.numpy(),
                                       rtol=2e-5, atol=2e-6)

    def test_scalar_and_per_channel_statistics(self):
        x = self.x[:, :, :2].contiguous()
        net = self.network("LR", input_channels=2)
        scalars = runner.evaluate(net, x, self.y, self.stats, self.cfg, CPU)
        vectors = {k: torch.tensor([v]) for k, v in self.stats.items()}
        tensors = runner.evaluate(net, x, self.y, vectors, self.cfg, CPU)
        for key in ("traces", "traces_noise", "accuracy"):
            np.testing.assert_array_equal(scalars[key], tensors[key])
        # Distinct scales and offsets ensure we test broadcasting on channels.
        multi = self.network("LR", input_channels=2, output_channels=2)
        stats = {"u_mean": torch.tensor([0.4, -1.7]), "u_std": torch.tensor([3., 0.1])}
        y = torch.cat([self.y, self.y + 0.8], -1)
        values = runner.evaluate(multi, x, y, stats, self.cfg, CPU)
        expected = forward_errors(multi, x[:32], y[:32], stats, [1, 256], None)
        np.testing.assert_allclose(values["traces"][:, [0, -1], 3], expected, rtol=1e-5, atol=1e-6)

    def test_rejects_insufficient_or_undefined_targets(self):
        net = self.network("LRI")
        for x, y in [(self.x[:31], self.y[:31]), (self.x, self.y[:-1]),
                     (self.x, torch.zeros_like(self.y))]:
            with self.assertRaisesRegex(ValueError, "Insufficient cases or zero test target"):
                runner.evaluate(net, x, y, self.stats, self.cfg, CPU)


if __name__ == "__main__":
    unittest.main()
