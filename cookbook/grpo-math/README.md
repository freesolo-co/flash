# grpo-math: RL with a verifiable reward

**Algorithm:** built-in `grpo` · **Model:** `Qwen/Qwen3.5-9B-Base` · **Expected cost:** about
$0.15 for the 4-step smoke config (`flash train configs/rl.toml --cost`); a real run (drop
`max_steps`, `prompts_per_step = 32`, `group_size = 8`) is a few dollars

## What and why

When answers can be checked by a program, RL needs no labels beyond the answer: sample a group
of solutions per problem, reward the correct ones, and push the policy toward what beat its
own group average (GRPO). This recipe generates two-to-three step arithmetic word problems and
rewards the final `Answer: <integer>` line.

- `make_dataset.py` writes 256 train / 64 eval problems; `metadata.answer` holds the gold integer.
- `environment.py` scores 1.0 for the right answer, 0.1 for a well-formed wrong answer, 0.0
  for no answer line. The 0.1 keeps a cold-start group from tying at zero (no gradient);
  `metadata.correct` is the clean success bit to judge the run by, never the shaped reward.
- `configs/rl.toml` is a 4-step smoke shape: 8 prompts x 4 samples, 256 completion tokens.

The same environment feeds the custom [async-rl](../async-rl) recipe.

Prefer the 9B Base model for built-in GRPO: small-model GRPO on `Qwen3.5-0.8B-Base` currently
hits a known vLLM KV-cache crash that escalates the run to a larger card.

## Run

```bash
cd cookbook/grpo-math
flash env test . && flash env test . --split eval
flash env push --project <project-uuid> --name grpo-math .
# set project and [environment] id in configs/rl.toml, then
flash train configs/rl.toml --cost
flash train configs/rl.toml --background
flash runs log <run-id>        # reward, correct rate, response length per step
```

Judge the run by `correct` (the success rate) rising, not by the shaped mean reward, and check
the mean response length is not collapsing.

## Verified run

See the table in [../README.md](../README.md).
