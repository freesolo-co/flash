"""Write dataset/train.jsonl and dataset/eval.jsonl: two-to-three step arithmetic word problems.

Each row is {"input": problem, "output": "Answer: N", "metadata": {"answer": N}}. Numbers are
small, so a 9B Base model starts with partial success (a dense GRPO signal) and has room to
improve. Run: python make_dataset.py
"""

import json
import random
from pathlib import Path

NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
ITEMS = ["apples", "marbles", "stickers", "books", "coins", "cards", "shells", "pens"]


def problem(rng):
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    start, boxes, per_box, lost = (
        rng.randint(5, 40),
        rng.randint(2, 6),
        rng.randint(2, 9),
        rng.randint(1, 5),
    )
    kind = rng.randrange(3)
    if kind == 0:
        text = (
            f"{name} has {start} {item}. {name} buys {boxes} packs with {per_box} {item} each, "
            f"then gives away {lost}. How many {item} does {name} have now?"
        )
        answer = start + boxes * per_box - lost
    elif kind == 1:
        share = rng.randint(2, 5)
        total = share * rng.randint(3, 12)
        text = (
            f"{name} splits {total} {item} equally among {share} friends, and each friend then "
            f"finds {per_box} more. How many {item} does each friend have?"
        )
        answer = total // share + per_box
    else:
        text = (
            f"A shelf holds {boxes} rows of {per_box} {item}. {name} removes {lost} rows' worth "
            f"minus {min(lost, per_box - 1)} {item}. How many {item} are left on the shelf?"
        )
        removed = lost * per_box - min(lost, per_box - 1)
        answer = boxes * per_box - removed
        if answer < 0:
            return problem(rng)
    return text, answer


def rows(seed, count, exclude=()):
    """count problems with distinct texts, none of them in exclude (the other split)."""
    rng, seen, out = random.Random(seed), set(exclude), []
    while len(out) < count:
        text, answer = problem(rng)
        if text not in seen:
            seen.add(text)
            out.append(
                {"input": text, "output": f"Answer: {answer}", "metadata": {"answer": answer}}
            )
    return out


def main():
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    train = rows(11, 256)
    held_out = rows(12, 64, exclude={row["input"] for row in train})
    for name, split in (("train", train), ("eval", held_out)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in split))


if __name__ == "__main__":
    main()
