import copy
import json
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import torch

from looped_transolver.data import generate, load_dataset, solve_darcy
from looped_transolver.experiment import evaluate, evaluation_rng, paired_bootstrap, train_arm, validate_config
from looped_transolver.model import ModelConfig, Transolver, arm_shape, make_arm
from scipy.io import savemat
from looped_transolver.heldout import require_complete
from looped_transolver.width_study import degradation

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameter_counts_and_paired_initialization(self):
        models = {arm: make_arm(arm, 0) for arm in ("U4", "S1x4", "U1")}
        self.assertEqual([m.unique_parameters() for m in models.values()], [117461, 36326, 36326])
        for key, value in models["S1x4"].state_dict().items():
            torch.testing.assert_close(value, models["U4"].state_dict()[key], rtol=0, atol=0)
            torch.testing.assert_close(value, models["U1"].state_dict()[key], rtol=0, atol=0)

    def test_upstream_output_and_gradient_equivalence(self):
        # Load pristine pinned code with only single-device/import adaptations.
        # torch.nn.init.trunc_normal_ implements the imported initializer.
        source = (ROOT / "third_party/Transolver_plus/Transolver_plus.py").read_text()
        source = source.replace("from timm.layers import trunc_normal_", "from torch.nn.init import trunc_normal_")
        source = source.replace("dist_nn.all_reduce(slice_norm, op=dist_nn.ReduceOp.SUM)", "pass")
        source = source.replace("dist_nn.all_reduce(slice_token, op=dist_nn.ReduceOp.SUM)", "pass")
        upstream = types.ModuleType("upstream_reference")
        exec(compile(source, "pinned_upstream", "exec"), upstream.__dict__)
        config = ModelConfig(width=16, heads=2, slices=4, mlp_ratio=2,
                             evaluations=2, unique_blocks=2)
        local = Transolver(config)
        reference = upstream.Model(space_dim=2, fun_dim=1, n_layers=2, n_hidden=16,
                                   n_head=2, slice_num=4, mlp_ratio=2)
        mapped = {}
        for key, value in reference.state_dict().items():
            local_key = key
            for head in ("ln_3", "mlp2"):
                prefix = f"blocks.1.{head}."
                if key.startswith(prefix):
                    local_key = key.removeprefix("blocks.1.")
            mapped[key] = local.state_dict()[local_key]
        reference.load_state_dict(mapped, strict=True)
        x = torch.randn(2, 19, 3)
        for training in (False, True):
            local.train(training)
            reference.train(training)
            local.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            torch.manual_seed(123)
            actual = local(x)
            torch.manual_seed(123)
            expected = reference((x, x[..., :2], None))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            # Upstream eval uses in-place updates; compare backward in train mode.
            if training:
                actual.square().mean().backward()
                expected.square().mean().backward()
                for key, parameter in reference.named_parameters():
                    local_key = key
                    if key.startswith(("blocks.1.ln_3.", "blocks.1.mlp2.")):
                        local_key = key.removeprefix("blocks.1.")
                    gradient = dict(local.named_parameters())[local_key].grad
                    if parameter.grad is None:
                        self.assertIsNone(gradient)
                    else:
                        torch.testing.assert_close(gradient, parameter.grad, rtol=2e-4, atol=1e-7)

    def test_tied_gradient_accumulates_all_applications(self):
        shared = make_arm("S1x4", 7, width=16, heads=2, slices=4, checkpointing=False)
        untied = make_arm("U4", 7, width=16, heads=2, slices=4, checkpointing=False)
        for block in untied.blocks:
            block.load_state_dict(shared.blocks[0].state_dict())
        x = torch.randn(2, 13, 3)
        torch.manual_seed(5)
        y_shared = shared(x)
        torch.manual_seed(5)
        y_untied = untied(x)
        torch.testing.assert_close(y_shared, y_untied)
        y_shared.square().mean().backward()
        y_untied.square().mean().backward()
        for key, parameter in shared.blocks[0].named_parameters():
            summed = sum(dict(block.named_parameters())[key].grad for block in untied.blocks)
            torch.testing.assert_close(parameter.grad, summed, rtol=1e-4, atol=1e-7)

    def test_checkpoint_recomputation_preserves_stochastic_gradients(self):
        checkpointed = make_arm("S1x4", 0, width=16, heads=2, slices=4)
        plain = copy.deepcopy(checkpointed)
        plain.blocks[0].checkpointing = False
        x = torch.randn(1, 11, 3)
        torch.manual_seed(99)
        checkpointed(x).square().mean().backward()
        torch.manual_seed(99)
        plain(x).square().mean().backward()
        for a, b in zip(checkpointed.parameters(), plain.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad)

    def test_bad_shapes_rejected(self):
        for kwargs in ({"width": 63}, {"unique_blocks": 3}, {"slices": 0}):
            with self.assertRaises(ValueError):
                ModelConfig(**kwargs)

    def test_deeper_arms_pair_weights_and_head(self):
        self.assertEqual(arm_shape("U8"), (8, 8))
        self.assertEqual(arm_shape("S2x4"), (2, 8))
        models = {arm: make_arm(arm, 42, reference_depth=8, width=16, heads=2, slices=4)
                  for arm in ("U8", "S1x8", "S2x4", "U1", "S1x2", "U4")}
        reference = models["U8"].state_dict()
        for model in models.values():
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
        for arm in ("U0", "S0x4", "S2x0", "S1x65", "S1x4junk"):
            with self.assertRaises(ValueError):
                arm_shape(arm)


class DataAndMeasurementTests(unittest.TestCase):
    def test_solver_manufactured_solution(self):
        # u=x(1-x)y(1-y) has nonconstant forcing, so independently reconstruct
        # the stencil for the returned constant-forcing solution instead.
        a = np.ones((17, 17)) * 3
        u, residual = solve_darcy(a)
        laplacian = (4 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1]
                     - u[1:-1, :-2] - u[1:-1, 2:]) * 16**2 * 3
        np.testing.assert_allclose(laplacian, 1, atol=1e-12)
        self.assertLess(residual, 1e-12)
        self.assertTrue((u[1:-1, 1:-1] > 0).all())
        self.assertEqual(float(u[0].sum() + u[-1].sum() + u[:, 0].sum() + u[:, -1].sum()), 0)

    def test_split_and_normalization_no_validation_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npz"
            generate(path, grid=9, train=5, val=2, test=2)
            original = load_dataset(path)
            self.assertNotIn("test", original)
            with np.load(path) as data:
                values = dict(data)
            values["coeff"][values["val_idx"]] *= 100
            values["sol"][values["val_idx"]] *= 100
            changed = Path(tmp) / "changed.npz"
            np.savez(changed, **values)
            loaded = load_dataset(changed)
            for key in original["normalization"]:
                torch.testing.assert_close(original["normalization"][key], loaded["normalization"][key])
            values["val_idx"][0] = values["train_idx"][0]
            np.savez(changed, **values)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_dataset(changed)

    def test_eval_rng_restored_and_stochastic_eval(self):
        model = make_arm("S1x4", 0, width=16, heads=2, slices=4)
        x = torch.randn(1, 12, 3)
        model.eval()
        state = torch.get_rng_state()
        with evaluation_rng(42, torch.device("cpu")):
            a = model(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with evaluation_rng(42, torch.device("cpu")):
            b = model(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(model(x), model(x)))

    def test_benchmark_adapter_reserves_validation_without_opening_test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            # No test MAT file exists: the screen must not try to read one.
            shape = (1000, 9, 9)
            coeff = np.broadcast_to(np.arange(1, 1001)[:, None, None], shape).copy()
            solution = coeff.astype(float) / 1000
            savemat(Path(tmp) / "piececonst_r421_N1024_smooth1.mat",
                    {"coeff": coeff, "sol": solution})
            data = load_dataset(tmp, stride=2)
            self.assertEqual(data["train"][0].shape, (900, 25, 3))
            self.assertEqual(data["val"][0].shape, (100, 25, 3))
            self.assertNotIn("test", data)
            self.assertEqual(len(data["manifest"]["splits"]["test"]), 0)
            idx = data["manifest"]["splits"]["train"]
            self.assertAlmostEqual(data["normalization"]["a_mean"][0].item(),
                                   float(np.mean(np.array(idx) + 1)), places=4)

    def test_error_is_mean_of_case_ratios_in_physical_units(self):
        class Zero(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)
        x = torch.zeros(2, 2, 1)
        y = torch.tensor([[[1.], [1.]], [[10.], [10.]]])
        normalization = {"u_mean": torch.ones(2, 1), "u_std": torch.ones(2, 1) * 3}
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
        result = evaluate(Zero(), loader, normalization, torch.device("cpu"), [1, 2])
        self.assertAlmostEqual(result["mean_relative_l2"], 0.45, places=6)

    def test_public_tensor_adapter_binary_encoding_and_test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "darcy_train_32.pt"
            generator = torch.Generator().manual_seed(23)
            x = torch.rand(1000, 1, 5, 5, generator=generator) > 0.5
            y = torch.rand(1000, 1, 5, 5, generator=generator)
            torch.save({"x": x, "y": y}, path)
            data = load_dataset(path)
            self.assertNotIn("test", data)
            self.assertEqual(data["train"][0].shape, (900, 25, 3))
            indices = data["manifest"]["splits"]["train"]
            raw = x[indices, 0].float().flatten(1).unsqueeze(-1)
            torch.testing.assert_close(data["train"][0][..., -1:],
                                       (raw - raw.mean(0)) / raw.std(0))
            torch.save({"x": x.float(), "y": y}, path)
            from_float = load_dataset(path, train_cases=384)
            self.assertEqual(len(from_float["train"][0]), 384)
            idx = from_float["manifest"]["splits"]["train"]
            raw_subset = x[idx, 0].float().flatten(1).unsqueeze(-1)
            torch.testing.assert_close(from_float["train"][0][..., -1:],
                                       (raw_subset - raw_subset.mean(0)) / raw_subset.std(0))
            torch.save({"x": x[:200], "y": y[:200]}, path.with_name("darcy_test_32.pt"))
            with_test = load_dataset(path, include_test=True)
            self.assertEqual(len(with_test["test"][0]), 200)
            for key in data["normalization"]:
                torch.testing.assert_close(data["normalization"][key], with_test["normalization"][key])
            marked_y = torch.arange(500, dtype=torch.float32)[:, None, None, None].expand(500, 1, 5, 5)
            torch.save({"x": x[:500], "y": marked_y}, path.with_name("darcy_test_32.pt"))
            fresh = load_dataset(path, include_test=True, test_start=200, test_cases=200)
            self.assertEqual(fresh["manifest"]["test_source_indices"], list(range(200, 400)))
            self.assertTrue(torch.equal(fresh["test"][1][0], torch.full((25, 1), 200.)))
            self.assertTrue(torch.equal(fresh["test"][1][-1], torch.full((25, 1), 399.)))
            for key in data["normalization"]:
                torch.testing.assert_close(data["normalization"][key], fresh["normalization"][key])
            with self.assertRaisesRegex(ValueError, "window exceeds"):
                load_dataset(path, include_test=True, test_start=450, test_cases=200)

    def test_paired_statistics(self):
        baseline = np.arange(1, 13, dtype=float).reshape(3, 4)
        result = paired_bootstrap(baseline, baseline * 0.9, repetitions=200)
        self.assertAlmostEqual(result["relative_improvement"], 0.1)
        np.testing.assert_allclose(result["exploratory_95_interval"], [0.1, 0.1])

    def test_accuracy_retention_uses_correct_degradation_sign(self):
        baseline = np.arange(1, 13, dtype=float).reshape(3, 4)
        kept = degradation(baseline, baseline * 1.01, 0.02)
        self.assertEqual(kept["decision"], "holds")
        self.assertAlmostEqual(kept["relative_degradation"], 0.01)
        lost = degradation(baseline, baseline * 1.1, 0.02)
        self.assertEqual(lost["decision"], "degrades")
        self.assertAlmostEqual(lost["relative_degradation"], 0.1)

    def test_heldout_gate_rejects_partial_suites_before_opening_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "results.json").write_text(json.dumps([{"arm": "U1", "seed": 10}]))
            with self.assertRaisesRegex(ValueError, "Every declared"):
                require_complete(run, {"arms": ["U1", "S1x8"], "seeds": [10]})

    def test_sparse_validation_keeps_final_checkpoint_and_exact_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root / "data.npz", grid=5, train=4, val=2, test=2)
            dataset = load_dataset(root / "data.npz")
            config = json.loads((ROOT / "configs/local-pilot.json").read_text())
            config.update(arms=["U1"], epochs=3, batch_size=2, width=8, heads=2,
                          slices=2, eval_every=3, checkpoint_every=3, eval_seeds=[1])
            result = train_arm(config, "U1", 99, dataset, torch.device("cpu"), root / "trial", {})
            history = [json.loads(x) for x in (root / "trial/history.jsonl").read_text().splitlines()]
            self.assertIsNotNone(history[0]["val_relative_l2"])
            self.assertIsNone(history[1]["val_relative_l2"])
            self.assertIsNotNone(history[2]["val_relative_l2"])
            self.assertEqual(result["optimizer_updates"], 6)
            state = torch.load(root / "trial/last.pt", weights_only=False)
            self.assertEqual(state["epoch"], 3)
            self.assertEqual(state["scheduler"]["last_epoch"], 6)

    def test_config_rejects_invalid_experiment(self):
        config = json.loads((ROOT / "configs/local-pilot.json").read_text())
        validate_config(config)
        for name, value in (("epochs", 0), ("seeds", [0, 0]), ("lr", -1), ("eval_seeds", [])):
            with self.assertRaises(ValueError):
                validate_config({**config, name: value})


if __name__ == "__main__":
    unittest.main()
