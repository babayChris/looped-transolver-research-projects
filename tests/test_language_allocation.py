"""Offline tests of frozen allocation on synthetic traces. No model or benchmark access."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from looped_transolver import allocation as policy
from looped_transolver import language_allocation as lang


def frozen():
    weights = {"current": [1, 0], "slopes": [0, 0, 1, 0], "beta": [0, 0, 1]}
    return {"coefficients": {str(k): weights for k in lang.DECISIONS}}


def synthetic(size):
    """High state growth indicates a wrong-to-right flip. Current d points the other way."""
    n = 2 * size
    index = np.arange(n) % size
    t = np.arange(1, 33)[None, :]
    state = t ** ((index[:, None] + 1) / size)
    trace = np.stack([state, np.ones_like(state), 1 / state, np.full_like(state, np.nan),
                      np.zeros_like(state)], -1).astype("f")
    answer = index % 4
    logits = np.zeros((n, 5, 4))
    # Start correct on the first half, finish correct on the second.
    for j, depth in enumerate(lang.DEPTHS):
        wrong = (index >= size // 2) == (depth < 16)
        logits[np.arange(n), j, (answer + wrong) % 4] = 3
    return {"states": trace, "raw": trace.copy(), "logits": logits,
            "id": np.array([f"q{i:04d}" for i in range(n)]), "task": np.repeat(lang.TASKS, size),
            "answer": answer, "depths": np.array(lang.DEPTHS)}


class LanguageAllocationTests(unittest.TestCase):
    def test_stable_loss_entropy_and_tie_accuracy(self):
        logits = np.zeros((2, 5, 4))
        logits[1, :, 0] = 10000
        values = lang.readouts(logits, np.array([0, 2]))
        for d in lang.DEPTHS:
            np.testing.assert_allclose(values[d][0], [np.log(4), 1, np.log(4)])
            np.testing.assert_allclose(values[d][1], [10000, 0, 0])
        self.assertAlmostEqual(lang.diagnostics(synthetic(8)["states"])["beta_17_32"]["median"],
                               4.5 / 8, places=6)

    def test_exact_budget_oracles_and_every_bootstrap_reranked(self):
        d = synthetic(8)
        x = d["states"][:8]
        ids = d["id"][:8]
        values = lang.readouts(d["logits"][:8], d["answer"][:8])
        draws = np.array([range(8), [7, 7, 7, 7, 6, 5, 4, 3], [0, 0, 0, 1, 1, 1, 1, 7]])
        with patch.object(policy, "fit", side_effect=AssertionError("refit on transfer test")):
            result, choices = lang.evaluate_group(x, values, ids, 8, frozen(), draws, chunk=2)
        for i, idx in enumerate(draws):
            scores = policy.score_group(x[idx], 8, frozen())
            for key, score in scores.items():
                choose = policy.top_half(score, ids[idx])
                self.assertEqual(choose.sum(), 4)
                want = np.where(choose[:, None], values[16][idx], values[8][idx]).mean(0)
                np.testing.assert_allclose(result[key][i, :3], want)
                if not i:
                    np.testing.assert_array_equal(choices[key], choose)
        np.testing.assert_array_equal(result["slopes"][:, -1], 12)
        np.testing.assert_allclose(result["random"], (result["stop"] + result["double"]) / 2)
        self.assertEqual(result["slopes"][0, 1], 1)
        self.assertEqual(result["current"][0, 1], 0)
        self.assertEqual(result["double"][0, 3], 0.5)
        self.assertEqual(result["double"][0, 4], 0.5)
        np.testing.assert_allclose(result["oracle"][:, 0], result["slopes"][:, 0])
        self.assertGreater(result["oracle"][1, 0], result["best_of"][1, 0])
        self.assertNotEqual(result["best_of"][1, -1], 12)

    def test_no_future_or_label_leakage(self):
        d = synthetic(8)
        x, ids = d["states"], d["id"]
        draws = lang.resamples(len(ids), 20, np.random.default_rng(7))
        old = lang.readouts(d["logits"], d["answer"])
        _, original = lang.evaluate_group(x, old, ids, 8, frozen(), draws)
        rng = np.random.default_rng(7)
        x[:, 8:] = rng.normal(size=x[:, 8:].shape)
        x[..., 3] = rng.normal(size=x.shape[:2])
        d["logits"][:, 2:] = rng.normal(size=d["logits"][:, 2:].shape)
        updated = lang.readouts(d["logits"], (d["answer"] + 1) % 4)
        _, changed = lang.evaluate_group(x, updated, ids, 8, frozen(), draws)
        for rule in ("current", "slopes", "beta", "entropy"):
            np.testing.assert_array_equal(original[rule], changed[rule])
            np.testing.assert_array_equal(original[f"{rule}_score"], changed[f"{rule}_score"])

    def test_decision_boundaries(self):
        positive = {"low": 0.001, "high": 0.005}
        self.assertEqual(lang.judge(dict(random=positive, current=positive)), "supported")
        self.assertEqual(lang.judge(dict(random=positive, current={"low": 0, "high": 1})), "unresolved")
        self.assertEqual(lang.judge(dict(random={"low": -1, "high": 0}, current=positive)), "contradicted")

    def test_end_to_end_paired_model_order_bootstrap_and_partial_run(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for name in (*lang.MODELS, "pde"):
                (base / name).mkdir()
            (base / "pde/frozen.json").write_text(json.dumps(frozen()))
            d = synthetic(32)
            np.savez(base / "ouro/traces.npz", **d)
            single = lang.run(base, ["ouro"], reps=100, task_size=32)
            self.assertEqual(single["language_decision"], "unresolved")
            d = {k: v if k == "depths" else v[::-1] for k, v in d.items()}
            np.savez(base / "huginn/traces.npz", **d)
            summary = lang.run(base, reps=100, task_size=32)
            self.assertEqual(summary["language_decision"], "supported")
            left, right = (summary["models"][key]["states"] for key in lang.MODELS)
            self.assertEqual(left, right)
            self.assertNotIn("fixed", left["4"]["pooled"]["loss"])
            cell = left["8"]["pooled"]
            self.assertAlmostEqual(cell["change"]["current"]["point"], 3.0)
            self.assertAlmostEqual(cell["change"]["random"]["point"], 1.5)
            self.assertAlmostEqual(cell["change"]["slopes"]["point"], 0)
            self.assertAlmostEqual(cell["accuracy"]["slopes"]["point"], 1)
            with (base / "language/choices.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2 * 2 * 3 * 64)
            d["answer"] = (d["answer"] + 1) % 4
            np.savez(base / "huginn/traces.npz", **d)
            with self.assertRaisesRegex(ValueError, "same prompt"):
                lang.run(base, reps=100, task_size=32)


if __name__ == "__main__":
    unittest.main()
