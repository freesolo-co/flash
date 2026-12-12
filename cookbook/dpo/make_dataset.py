"""Write dataset/preferences.jsonl and dataset/eval.jsonl: (prompt, chosen, rejected) triples.

The chosen reply is the correct answer stated concisely. The rejected reply is either a wrong
answer or the right answer buried in filler, so DPO has to learn both "be right" and "be
brief". Rows: {"input": prompt, "output": chosen, "metadata": {"chosen", "rejected"}}.

Bring your own preferences instead: any jsonl with those fields works unchanged.
Run: python make_dataset.py
"""

import json
import random
from pathlib import Path

FILLER = [
    "Great question! Let me think about this carefully before answering.",
    "There are several ways to look at this, but after some consideration,",
    "I hope this helps, and feel free to ask if anything is unclear!",
]


def task(rng):
    a, b = rng.randint(12, 99), rng.randint(2, 9)
    kind = rng.randrange(3)
    if kind == 0:
        return f"What is {a} times {b}? Reply with the number only.", str(a * b)
    if kind == 1:
        return f"What is {a} plus {a + b}? Reply with the number only.", str(a + a + b)
    return f"Convert {b} hours to minutes. Reply with the number only.", str(b * 60)


def row(rng):
    prompt, answer = task(rng)
    if rng.random() < 0.5:
        rejected = str(int(answer) + rng.choice([-10, -2, -1, 1, 3, 10]))
    else:
        rejected = f"{rng.choice(FILLER[:2])} The answer is {answer}. {FILLER[2]}"
    return {
        "input": prompt,
        "output": answer,
        "metadata": {"chosen": answer, "rejected": rejected},
    }


def unique_rows(make, count, seed):
    """count rows with distinct inputs, so no prompt repeats inside or across splits."""
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < count:
        row = make(rng)
        if row["input"] not in seen:
            seen.add(row["input"])
            out.append(row)
    return out


def main():
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    rows = unique_rows(row, 160, seed=21)
    for name, split in (("preferences", rows[:128]), ("eval", rows[128:])):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in split))


if __name__ == "__main__":
    main()
