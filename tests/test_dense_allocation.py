"""Offline tests. The CPU parity test constructs a tiny random model, no download."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import dense_allocation as dense


class DenseTests(unittest.TestCase):
    def test_unrotate_and_average(self):
        logits = np.array([[3.5, 2, -1, 4], [0, 1, 2, 3.]])
        rotations = []
        for shift in range(4):
            displayed = np.roll(logits, -shift, axis=-1)
            realigned = dense.align(displayed, shift)
            np.testing.assert_array_equal(realigned, logits)
            rotations.append(realigned)
        gold = np.array([3, 2])
        scores = dense.readouts(np.stack(rotations, axis=1), gold)
        np.testing.assert_allclose(scores["probabilities"], scores["ensemble_probabilities"])
        np.testing.assert_array_equal(scores["correct"], [True, False])
        # An always-A predictor becomes uniform once options are permuted and mapped back.
        biased = np.array([[16., 0., 0., 0.]])
        scores = dense.readouts(np.stack([dense.align(biased, i) for i in range(4)], 1), np.array([0]))
        np.testing.assert_allclose(scores["ensemble_probabilities"], 0.25)
        # A single large logit must not dominate the probability average.
        values = np.zeros((1, 4, 4))
        values[0, 3, 0] = 100
        averaged = dense.readouts(values, np.array([0]))["ensemble_probabilities"]
        np.testing.assert_allclose(averaged, [[7/16, 3/16, 3/16, 3/16]])

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "requires the allocation environment")
    def test_rotations_ignore_labels(self):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel

        pilot = json.loads((dense.DATA / "pilot.json").read_text())
        tok = Tokenizer(BPE(vocab={x: i for i, x in enumerate(ByteLevel.alphabet() +
                          ["Ġ" + c for c in "ABCD"])}, merges=[("Ġ", c) for c in "ABCD"]))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        for shift in range(4):
            examples, labels = dense.questions(pilot, tok, shift)
            others, _ = dense.questions([dict(r, answer=9) for r in pilot], tok, shift)
            self.assertEqual(examples, others)
            for row, example in zip(pilot, examples):
                q = row["prompt"].splitlines()
                for i in range(4):
                    q[i - 5] = f"{'ABCD'[i]}) {row['choices'][(i+shift) % 4]}"
                self.assertEqual(example["tokens"], tok.encode("\n".join(q)).ids)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the allocation environment")
    def test_causal_padding_parity(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48,
                          num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                          head_dim=8, eos_token_id=31)
        net = Qwen3ForCausalLM(cfg).eval()
        examples = [dict(id=str(i), task=("addition", "relations")[i//4],
                         tokens=list(range(2, i+5))) for i in range(8)]
        with torch.inference_mode():
            result = dense.pilot(net, examples, [5, 7, 8, 11], torch.device("cpu"))
        self.assertEqual(result["selected"]["policy"], "pad")
        self.assertLess(result["selected"]["max_abs_probability_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
