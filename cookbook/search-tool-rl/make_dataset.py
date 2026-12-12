"""Write dataset/corpus.jsonl and dataset/{train,eval}.jsonl for the search-tool recipe.

The corpus describes invented places, people and things, so the model cannot answer from
memory: it has to call the search tool. Each question names the entity and asks for one
attribute; the gold answer is that attribute's value. Run: python make_dataset.py
"""

import json
import random
from pathlib import Path

PREFIXES = ["Zor", "Quel", "Bram", "Tavi", "Ostr", "Mire", "Vant", "Kesh", "Lumo", "Draf"]
SUFFIXES = ["avia", "enhold", "oria", "ix", "amere", "ulon", "ethra", "opolis"]
FOUNDERS = ["Mara Kell", "Ivo Strand", "Lena Voss", "Tomas Rehn", "Odile Marchetti", "Sami Okoro"]
EXPORTS = ["copper", "saffron", "glass beads", "wool", "salt", "cedar", "tea", "indigo"]
RIVERS = ["Selm", "Orra", "Vey", "Talis", "Brune", "Ketter"]


def entities(rng, count):
    names = sorted({rng.choice(PREFIXES) + rng.choice(SUFFIXES) for _ in range(count * 3)})
    rng.shuffle(names)
    return [
        {
            "name": name,
            "founded": rng.randint(1201, 1899),
            "founder": rng.choice(FOUNDERS),
            "export": rng.choice(EXPORTS),
            "river": rng.choice(RIVERS),
        }
        for name in names[:count]
    ]


QUESTIONS = {
    "founded": "In what year was the town of {name} founded?",
    "founder": "Who founded the town of {name}?",
    "export": "What is the main export of {name}?",
    "river": "On which river does {name} lie?",
}


def main():
    rng = random.Random(7)
    towns = entities(rng, 40)
    root = Path(__file__).parent / "dataset"
    root.mkdir(exist_ok=True)
    corpus = [
        {
            "id": f"doc-{index}",
            "text": (
                f"{town['name']} is a river town on the {town['river']}. It was founded in "
                f"{town['founded']} by {town['founder']}, and its main export is "
                f"{town['export']}."
            ),
        }
        for index, town in enumerate(towns)
    ]
    (root / "corpus.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in corpus))
    questions = []
    for town in towns:
        for field, template in QUESTIONS.items():
            questions.append(
                {
                    "input": template.format(name=town["name"]),
                    "output": f"Answer: {town[field]}",
                    "metadata": {"answer": str(town[field]), "entity": town["name"]},
                }
            )
    rng.shuffle(questions)
    splits = {"train": questions[:128], "eval": questions[128:]}
    for name, rows in splits.items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
