"""Frozen four-choice questions for Stage B, without loading language model code or weights.

Run from the repository root with local tokenizer.json files under
runs/compute-allocation/{ouro,huginn}/. Use --check to audit the saved questions.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

SEED = 20261226
LETTERS = "ABCD"
NODES = "EFGHJKLMNPQRSTUV"  # distinct from option labels
HOPS = (1, 2, 4, 8)
ADDITION = ("2d_no_carry", "2d_carry", "3d_no_carry", "3d_carry")
BUCKETS = {"addition": ADDITION, "relations": tuple(f"{n}_hop" for n in HOPS)}
OUT = Path("output/test-time-looping/allocation")
MODELS = Path("runs/compute-allocation")


def render(row):
    if row["task"] == "addition":
        a, b = row["operands"]
        question = f"What is {a} + {b}?"
    else:
        n = row["hops"]
        arrows = ", ".join(f"{a}->{b}" for a, b in row["edges"])
        question = (f"Follow the arrows from {row['start']} for {n} step{'s' if n != 1 else ''}. "
                    f"Where do you end?\n{arrows}")
    options = "\n".join(f"{letter}) {v}" for letter, v in zip(LETTERS, row["choices"]))
    return f"{question}\n{options}\nAnswer:"


def carries(a, b):
    result = []
    carry = 0
    while a or b:
        carry = (a % 10 + b % 10 + carry) // 10
        result.append(carry)
        a, b = a // 10, b // 10
    return result


def addition(rng, digits, carry, overflow, seen):
    """Require a carry between operand columns in carry problems.

    Half of carry questions in the main split also overflow the leading column.
    A two-by-two grid of plausible sums varies two digits, so the correct option
    has neither a unique length nor a unique digit at any individual position.
    """
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    while True:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        flags = carries(a, b)
        key = tuple(sorted((a, b)))
        if key in seen or bool(any(flags[:-1])) != carry or bool(flags[-1]) != overflow:
            continue
        total = a + b
        first, second = rng.sample(range(digits), 2)

        def offset(j):
            old = (total // 10 ** j) % 10
            return (rng.choice([k for k in range(10) if k != old]) - old) * 10 ** j

        x, y = offset(first), offset(second)
        distractors = [total + x, total + y, total + x + y]
        if all(2 * lo <= v <= 2 * hi and len(str(v)) == len(str(total)) for v in distractors):
            seen.add(key)
            return {"operands": [a, b]}, total, distractors


def relations(rng, hops, seen):
    """Use one cycle to avoid shortcuts from an obvious source or terminal node.

    Every node has one outgoing and one incoming edge. At least eight edges are
    distractors. The queried path is unique even after discarding unused edges.
    """
    while True:
        nodes = rng.sample(NODES, len(NODES))
        path = tuple(nodes[:hops + 1])
        if path not in seen:
            break
    seen.add(path)
    edges = [[a, b] for a, b in zip(nodes, nodes[1:] + nodes[:1])]
    rng.shuffle(edges)
    distractors = rng.sample([v for v in NODES if v not in (nodes[0], nodes[hops])], 3)
    return {"edges": edges, "start": nodes[0], "hops": hops}, nodes[hops], distractors


def generate():
    rng = random.Random(SEED)
    seen = set()
    result = {}
    for split, count in (("prompts", 64), ("pilot", 1)):
        rows = []
        for task, buckets in BUCKETS.items():
            task_rows = []
            pilot_answers = rng.sample(range(4), 4)
            for j, bucket in enumerate(buckets):
                answers = [pilot_answers[j]] if count == 1 else list(range(4)) * (count // 4)
                rng.shuffle(answers)
                for i, answer in enumerate(answers):
                    if task == "addition":
                        carry = bucket.endswith("d_carry")
                        fields, correct, choices = addition(
                            rng, int(bucket[0]), carry, carry and i % 2 == 0, seen)
                    else:
                        fields, correct, choices = relations(rng, HOPS[j], seen)
                    rng.shuffle(choices)
                    choices.insert(answer, correct)
                    row = dict(task=task, bucket=bucket, **fields, choices=choices, answer=answer)
                    row["prompt"] = render(row)
                    task_rows.append(row)
            rng.shuffle(task_rows)
            for i, row in enumerate(task_rows):
                row["id"] = f"{split}-{task}-{i:03d}"
            rows.extend(task_rows)
        result[split] = rows
    validate(result)
    return result


def validate(splits):
    """Re-solve each arithmetic or relation problem from its displayed inputs."""
    ids, questions, underlying, graphs = set(), set(), set(), set()
    for split, n in (("prompts", 64), ("pilot", 1)):
        rows = splits[split]
        counts = Counter((r["task"], r["bucket"]) for r in rows)
        if counts != Counter({(t, b): n for t in BUCKETS for b in BUCKETS[t]}):
            raise ValueError("unbalanced buckets")
        for task in BUCKETS:
            for group in ([None] if split == "pilot" else BUCKETS[task]):
                answers = Counter(r["answer"] for r in rows
                                  if r["task"] == task and (group is None or r["bucket"] == group))
                if answers != Counter({j: max(n // 4, 1) for j in range(4)}):
                    raise ValueError("unbalanced answer letters")
        for r in rows:
            if r["id"] in ids or r["prompt"] in questions or r["prompt"] != render(r):
                raise ValueError("duplicate ID, duplicate question or mismatched rendering")
            ids.add(r["id"])
            questions.add(r["prompt"])
            if r["task"] == "addition":
                a, b = r["operands"]
                d = len(str(a))
                has_carry = any((a % (10 ** j) + b % (10 ** j)) >= 10 ** j for j in range(1, d))
                bucket = f"{d}d_" + ("carry" if has_carry else "no_carry")
                if (len(str(b)) != d or bucket != r["bucket"]
                        or (not has_carry and a + b >= 10 ** d)):
                    raise ValueError("incorrect arithmetic bucket")
                key, gold = tuple(sorted((a, b))), a + b
            else:
                graph = dict(r["edges"])
                graph_key = tuple(sorted(graph.items()))
                if (len(r["edges"]) != len(NODES) or set(graph) != set(NODES)
                        or set(graph.values()) != set(NODES) or graph_key in graphs
                        or r["bucket"] != f"{r['hops']}_hop"):
                    raise ValueError("ambiguous or duplicate relation graph")
                graphs.add(graph_key)
                path = [r["start"]]
                for _ in range(len(NODES)):
                    path.append(graph[path[-1]])
                if len(set(path[:-1])) != len(NODES) or path[-1] != path[0]:
                    raise ValueError("relation graph must be one cycle")
                key = tuple(path[:r["hops"] + 1])
                gold = key[-1]
            if key in underlying:
                raise ValueError("duplicate underlying problem")
            underlying.add(key)
            if (len(r["choices"]) != 4 or len(set(r["choices"])) != 4
                    or r["choices"][r["answer"]] != gold):
                raise ValueError("incorrect or ambiguous answer")


def check_labels(tokenizer_path, splits):
    """Check token boundaries in full context, including configured special tokens."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    letters = [tok.encode(" " + l, add_special_tokens=False).ids for l in LETTERS]
    if any(len(v) != 1 for v in letters) or len({v[0] for v in letters}) != 4:
        raise ValueError(f"{tokenizer_path}: need four different single tokens")
    lengths = {}
    for split, rows in splits.items():
        counts = {task: Counter() for task in BUCKETS}
        for r in rows:
            prefix = tok.encode(r["prompt"]).ids
            counts[r["task"]][len(prefix)] += 1
            for label, ids in zip(LETTERS, letters):
                if tok.encode(r["prompt"] + " " + label).ids != prefix + ids:
                    raise ValueError(f"{tokenizer_path}: broken continuation {r['id']} {label}")
        lengths[split] = counts
    return {"label_ids": [v[0] for v in letters], "token_counts": lengths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    splits = generate()
    report = {m: check_labels(args.models / m / "tokenizer.json", splits) for m in ("ouro", "huginn")}
    report["sha256"] = {}
    for name, rows in splits.items():
        path = args.output / f"{name}.json"
        serialized = (json.dumps(rows, indent=2) + "\n").encode()
        if args.check or path.exists():
            if path.read_bytes() != serialized:
                raise ValueError(f"saved questions differ from seed {SEED}: {path}")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            path.write_bytes(serialized)
        report["sha256"][path.name] = hashlib.sha256(serialized).hexdigest()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
