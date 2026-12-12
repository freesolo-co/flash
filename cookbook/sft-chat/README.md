# sft-chat: supervised fine-tuning a Base model into an instruction follower

**Algorithm:** built-in `sft` · **Model:** `Qwen/Qwen3.5-0.8B-Base` (works unchanged on
`Qwen/Qwen3.5-9B-Base`) · **Expected cost:** about $0.10 for the config as shipped
(`flash train configs/sft.toml --cost`)

## What and why

A Base model continues text; it does not reliably answer a chat turn and stop. SFT on a few
hundred (instruction, reply) rows teaches it the chat format, the reply style and when to end.
This recipe uses short instructions whose replies can be checked exactly (unit conversion,
sorting, reversing a word, counting vowels, writing a JSON object), so the same environment
both trains the model and measures held-out accuracy.

- `make_dataset.py` writes `dataset/train.jsonl` (200 rows) and `dataset/eval.jsonl` (50 rows).
  Each row's `output` is the full assistant reply SFT imitates.
- `environment.py` builds a one-turn chat prompt and scores a reply by exact match after
  trimming whitespace.
- `configs/sft.toml` trains 2 epochs, rank-32 LoRA, on one Spot GPU.

Swap in your own data by writing rows of `{"input": ..., "output": ...}`; keep
`max_examples` equal to the row count.

## Run

```bash
cd cookbook/sft-chat
python make_dataset.py                    # optional: the dataset is committed
flash env test . && flash env test . --split eval
flash env push --project <project-uuid> --name sft-chat .
# set project and [environment] id in configs/sft.toml, then
flash train configs/sft.toml --cost
flash train configs/sft.toml --background
flash runs log <run-id>
```

Held-out accuracy: deploy and evaluate on the eval split.

```bash
flash models deploy <run-id>/final --wait
flash env eval <run-id>/final --split eval --project <project-uuid>
flash models chat <run-id>/final -m "Spell the word 'orbit' backwards. Reply with the reversed word only."
```

## Verified run

See the table in [../README.md](../README.md).
