import importlib.util
import json
import re
import unittest
from collections import Counter

from looped_transolver import allocation_prompts as prompts


class AllocationPromptsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = prompts.generate()

    def test_replay_and_balance(self):
        self.assertEqual(self.splits, prompts.generate())
        for split, per_bucket in (("prompts", 64), ("pilot", 1)):
            rows = self.splits[split]
            path = prompts.OUT / f"{split}.json"
            self.assertEqual(rows, json.loads(path.read_text()))
            self.assertEqual(len(rows), 8 * per_bucket)
            for task in ("addition", "relations"):
                group = [r for r in rows if r["task"] == task]
                self.assertEqual(Counter(r["answer"] for r in group),
                                 {k: per_bucket for k in range(4)})
                self.assertEqual(Counter(r["bucket"] for r in group),
                                 {k: per_bucket for k in prompts.BUCKETS[task]})
                if split == "prompts":
                    self.assertEqual(set(Counter((r["answer"], r["bucket"])
                                                 for r in group).values()), {16})

    def test_unique_solutions_from_prompt_text(self):
        """Use only the displayed prompt to recover each answer and problem key."""
        keys = set()
        ids = set()
        for row in self.splits["prompts"] + self.splits["pilot"]:
            lines = row["prompt"].splitlines()
            self.assertEqual(lines[-1], "Answer:")
            choices = dict(x.split(") ") for x in lines[-5:-1])
            self.assertEqual(list(choices), list("ABCD"))
            self.assertEqual(len(set(choices.values())), 4)
            if row["task"] == "addition":
                a, b = map(int, re.fullmatch(r"What is (\d+) \+ (\d+)\?", lines[0]).groups())
                key = tuple(sorted((a, b)))
                gold = str(a + b)
                self.assertEqual({len(v) for v in choices.values()}, {len(gold)})
                self.assertEqual(len(str(a)), len(str(b)))
                carry = any(int(l) + int(r) >= 10 for l, r in zip(str(a)[1:], str(b)[1:]))
                if not carry:
                    self.assertLess(a + b, 10 ** len(str(a)))
                self.assertEqual(row["bucket"], f"{len(str(a))}d_" + ("carry" if carry else "no_carry"))
            else:
                start, hops = re.fullmatch(
                    r"Follow the arrows from (\w) for (\d+) steps?\. Where do you end\?", lines[0]
                ).groups()
                self.assertEqual(row["bucket"], f"{hops}_hop")
                arrows = dict(pair.split("->") for pair in lines[1].split(", "))
                self.assertEqual(len(arrows), 16)
                path = [start]
                for _ in range(int(hops)):
                    path.append(arrows[path[-1]])
                key, gold = tuple(path), path[-1]
                self.assertEqual(len(path), len(set(path)))
            self.assertEqual(choices["ABCD"[row["answer"]]], gold)
            self.assertNotIn(key, keys)
            self.assertNotIn(row["id"], ids)
            keys.add(key)
            ids.add(row["id"])

    def test_invalid_manifest(self):
        rows = prompts.generate()
        rec = rows["pilot"][0]
        rec["choices"][rec["answer"]] = -1
        rec["prompt"] = prompts.render(rec)
        with self.assertRaisesRegex(ValueError, "incorrect or ambiguous answer"):
            prompts.validate(rows)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers")
                         and all((prompts.MODELS / name / "tokenizer.json").exists()
                                 for name in ("ouro", "huginn")), "local tokenizers unavailable")
    def test_single_token_answers_for_every_prompt(self):
        for name, ids in (("ouro", [330, 389, 340, 422]), ("huginn", [394, 446, 417, 533])):
            checks = prompts.check_labels(prompts.MODELS / name / "tokenizer.json", self.splits)
            self.assertEqual(checks["label_ids"], ids)
            lengths = checks["token_counts"]
            for task, histogram in lengths["prompts"].items():
                self.assertLess(max(histogram), 125)
                self.assertEqual(set(histogram), set(lengths["pilot"][task]))
                self.assertTrue(all(n % 2 == 0 for n in histogram.values()))


if __name__ == "__main__":
    unittest.main()
