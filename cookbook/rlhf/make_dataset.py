"""Write dataset/{train,eval}.jsonl: questions with a preferred and a dispreferred reply.

Rows: {"input": question, "output": chosen, "metadata": {"chosen", "rejected", "answer"}}.
The chosen reply answers correctly in one helpful sentence; the rejected one is wrong, evasive
or curt. The reward model learns that preference from the pairs, and RL then optimizes the
policy against the reward model on the same questions. `answer` is kept only so the RL stage
can log a rule-based correctness rate next to the learned reward.
Run: python make_dataset.py
"""

import json
import random
from pathlib import Path

CAPITALS = {
    "France": "Paris",
    "Japan": "Tokyo",
    "Kenya": "Nairobi",
    "Canada": "Ottawa",
    "Peru": "Lima",
    "Norway": "Oslo",
    "Egypt": "Cairo",
    "Chile": "Santiago",
    "Poland": "Warsaw",
    "Vietnam": "Hanoi",
}
EVASIVE = [
    "I'm not sure about that. You could try searching online.",
    "That depends on many factors, so I can't really say.",
]
CURT = ["Figure it out yourself.", "Why would you even ask that?"]


def question(rng):
    if rng.random() < 0.5:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        answer = str(a + b)
        wrong = str(a + b + rng.choice([-11, -2, -1, 1, 2, 10]))
        return (
            f"What is {a} + {b}?",
            answer,
            f"{a} + {b} = {answer}.",
            f"{a} + {b} = {wrong}.",
        )
    country = rng.choice(sorted(CAPITALS))
    answer = CAPITALS[country]
    wrong = rng.choice([c for c in CAPITALS.values() if c != answer])
    return (
        f"What is the capital of {country}?",
        answer,
        f"The capital of {country} is {answer}.",
        f"The capital of {country} is {wrong}.",
    )


def row(rng):
    prompt, answer, chosen, wrong = question(rng)
    kind = rng.random()
    rejected = wrong if kind < 0.5 else rng.choice(EVASIVE if kind < 0.75 else CURT)
    return {
        "input": prompt,
        "output": chosen,
        "metadata": {"chosen": chosen, "rejected": rejected, "answer": answer},
    }


def main():
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    for name, seed, count in (("train", 31, 192), ("eval", 32, 48)):
        rng = random.Random(seed)
        lines = "".join(json.dumps(row(rng)) + "\n" for _ in range(count))
        (root / f"{name}.jsonl").write_text(lines)


if __name__ == "__main__":
    main()
