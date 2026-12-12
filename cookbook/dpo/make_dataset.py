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


def main():
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    for name, seed, count in (("preferences", 21, 128), ("eval", 22, 32)):
        rng = random.Random(seed)
        lines = "".join(json.dumps(row(rng)) + "\n" for _ in range(count))
        (root / f"{name}.jsonl").write_text(lines)


if __name__ == "__main__":
    main()
