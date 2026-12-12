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


def rows(seed, count):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        text, answer = problem(rng)
        out.append({"input": text, "output": f"Answer: {answer}", "metadata": {"answer": answer}})
    return out


def main():
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    for name, seed, count in (("train", 11, 256), ("eval", 12, 64)):
        lines = "".join(json.dumps(row) + "\n" for row in rows(seed, count))
        (root / f"{name}.jsonl").write_text(lines)


if __name__ == "__main__":
    main()
