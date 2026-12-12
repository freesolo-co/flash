"""Write dataset/train.jsonl and dataset/eval.jsonl: short instructions with exact answers.

Every row is {"input": instruction, "output": gold reply}. The tasks are deterministic so the
environment can score a reply exactly, which makes held-out accuracy a real number rather than
a vibe. Run: python make_dataset.py
"""

import json
import random
from pathlib import Path

WORDS = [
    "apple",
    "river",
    "candle",
    "orbit",
    "maple",
    "quartz",
    "lemon",
    "violin",
    "harbor",
    "pixel",
    "tundra",
    "falcon",
    "meadow",
    "copper",
    "saddle",
    "glacier",
    "walnut",
    "beacon",
    "lantern",
    "prism",
]


def unit_conversion(rng):
    km = rng.randint(2, 90)
    return f"Convert {km} kilometers to meters. Reply with the number only.", str(km * 1000)


def sort_words(rng):
    words = rng.sample(WORDS, 4)
    return (
        "Sort these words alphabetically and reply with them comma-separated: " + ", ".join(words),
        ", ".join(sorted(words)),
    )


def reverse_word(rng):
    word = rng.choice(WORDS)
    return f"Spell the word '{word}' backwards. Reply with the reversed word only.", word[::-1]


def count_vowels(rng):
    word = rng.choice(WORDS)
    count = sum(ch in "aeiou" for ch in word)
    return f"How many vowels (a, e, i, o, u) are in '{word}'? Reply with the number only.", str(
        count
    )


def to_json(rng):
    name = rng.choice(["Ada", "Linus", "Grace", "Alan", "Barbara", "Ken"])
    age = rng.randint(18, 80)
    return (
        (
            f"Write a JSON object with keys name and age for: {name}, {age} years old. "
            "Reply with the JSON only."
        ),
        json.dumps({"name": name, "age": age}),
    )


TASKS = (unit_conversion, sort_words, reverse_word, count_vowels, to_json)


def make_row(rng):
    prompt, answer = rng.choice(TASKS)(rng)
    return {"input": prompt, "output": answer}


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
    rows = unique_rows(make_row, 250, seed=1)
    for name, split in (("train", rows[:200]), ("eval", rows[200:])):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in split))


if __name__ == "__main__":
    main()
