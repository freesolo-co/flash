# rlhf: reward model, then RL against it

**Algorithms:** `custom` (`train_rm.py`, the reward model) then built-in `grpo` (the policy) ·
**Models:** reward model on `Qwen/Qwen3.5-0.8B-Base`, policy on `Qwen/Qwen3.5-9B-Base` ·
**Expected cost:** under $0.50 for the RM run, about $0.15 for the 4-step GRPO smoke, plus RM
serving tokens

## What and why

When "good" cannot be checked by a program but people (or a judge) can compare two replies,
learn a reward model from the comparisons, then optimize the policy against it.

**Stage 1: reward model (`train_rm.py`, custom).** The reward model is the LM itself, asked
`environment.JUDGE_TEMPLATE` ("Is the response correct, helpful and polite? Answer Yes or No.")
about a (question, response) pair. Its score is `s = logprob("Yes") - logprob("No")` at the first
reply position, read with `Datum(target_positions=..., target_tokens=[[yes, no]])`: two target
entries per row, no generation, no value head. It trains the Bradley-Terry loss
`-log sigmoid(s_chosen - s_rejected)` with a hand-written gradient (torch-free) and logs
held-out pairwise accuracy before and after.

**Stage 2: RL (`configs/rl.toml`, built-in GRPO).** Deploy the RM adapter, then GRPO the policy
with `reward_model = "<rm-run>/final"`. The environment asks the deployed RM the same judge
question through Flash serving (`serve.freesolo.co/v1`, model = the checkpoint id) with
`logprob_token_ids = [Yes, No]` (`max_tokens = 1`, no sampling) and rewards `sigmoid(s)`, so
training and serving compute the identical score. It also logs `metadata.correct`, a rule check of the gold answer, so RM gaming shows up as reward
rising while `correct` does not.

- `make_dataset.py` writes 192 training / 48 held-out pairs: the chosen reply answers in one
  correct, polite sentence; the rejected one is wrong, evasive or curt.
- Without `reward_model` the environment falls back to a rule reward (correct and concise), so
  `flash env test` and a no-RM baseline run work.

`reward_model` is any model id Flash serves: a deployed checkpoint (`<run>/final`) or a base
model such as `Qwen/Qwen3.5-9B-Base`, which turns the same code into a zero-shot prompted judge
(a useful baseline for how much the trained RM adds).

**Known limitation (Flash 1.5.47/1.5.48).** Adapters from custom runs on
`Qwen/Qwen3.5-0.8B-Base` currently fail `flash models deploy`: the deployment smoke gets a
`400 Bad Request` from serving. Their `adapter_config.json` lists explicit target modules that
include the Gated DeltaNet projections (`in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`,
`out_proj`), while a built-in SFT adapter of the same base (target `all-linear`) deploys fine.
Until that is fixed, stage 2 was verified with `reward_model = "Qwen/Qwen3.5-9B-Base"` as a
zero-shot judge through the identical serving path; stage 1 and stage 2 were each run live.

Why two separate runs: one custom session trains a single LoRA adapter, so a policy and a reward
model cannot share it; serving the RM as its own deployment keeps both exact.

## Run

```bash
pip install 'freesolo-flash>=1.5.48' freesolo
cd cookbook/rlhf
flash env test . && flash env test . --split eval
flash env push --project <project-uuid> --name rlhf .
# stage 1: set project and [environment] id in configs/rm.toml
flash train configs/rm.toml                         # keep it running
flash models deploy <rm-run-id>/final --wait
# stage 2: set reward_model = "<rm-run-id>/final" in configs/rl.toml
export FLASH_API_KEY=...                            # your Flash API key, sent as a secret
flash train configs/rl.toml --cost && flash train configs/rl.toml --background
flash models undeploy <rm-run-id>/final             # when done
```

## Verified run

See the table in [../README.md](../README.md).
