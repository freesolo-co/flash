# Flash cookbook

Ready-to-run training recipes for Flash. Each folder is a complete Flash project: an
`environment.py` with a small committed dataset (and the `make_dataset.py` that generated it),
TOML configs, and for custom algorithms the Python script that drives the GPU.

| recipe | what it teaches | algorithm | model | expected cost | verified run | result |
| --- | --- | --- | --- | --- | --- | --- |
| [sft-chat](sft-chat/) | supervised fine-tuning on chat pairs | built-in `sft` | 0.8B-Base | $0.09 | flash-1797068061-0b553413 | train loss 0.28 (mean of steps 1-3) to 0.09 (steps 12-14), 14 steps |
| [grpo-math](grpo-math/) | GRPO with a verifiable reward | built-in `grpo` | 9B-Base | $0.12 | flash-1797065733-165a7533 | mean reward 0.94, 0.88, 0.91, 1.00 over 4 steps (Base is already strong here) |
| [search-tool-rl](search-tool-rl/) | multi-turn tool-calling RL with native `tool_schemas` | built-in `grpo` | 9B-Base | $0.18 | flash-1797065782-2d0a3528 | mean reward 0.74 to 0.98 over 4 steps |
| [dpo](dpo/) | offline DPO with a frozen reference (online DPO: `flash custom init`) | `custom` | 0.8B-Base | $0.29 | flash-1797069114-f2828b9a | held-out exact-match 0.56 to 0.94; margin 0 to 12 |
| [rlhf](rlhf/) stage 1 | Bradley-Terry reward model from Yes/No logprobs | `custom` | 0.8B-Base | $0.49 | flash-1797068069-85d80452 | held-out pair accuracy 0.60 to 1.00 |
| [rlhf](rlhf/) stage 2 | GRPO against a served judge | built-in `grpo` | 9B-Base | $0.24 | flash-1797068491-cd2de2b7 | judge reward 0.84 to 0.91 over 4 steps (9B-Base zero-shot judge, see limitations) |
| [on-policy-distillation](on-policy-distillation/) | per-token reverse KL to an external teacher | `custom` | 0.8B-Base | $0.31 | flash-1797068071-ee6f2189 | reverse KL 0.36 to 0.14 (step 8); held-out 0.50 to 0.44 on 16 items (noise) |
| [async-rl](async-rl/) | off-policy RL, one-step-stale samples, PPO-clip correction | `custom` | 0.8B-Base | $0.38 | flash-1797066995-3a72ef72 | staleness 1.0; correct rate 0.375 to 0.625 over 4 steps |
| [self-play](self-play/) | multi-agent self-play (Nim), shared policy | `custom` | 0.8B-Base | $0.64 | flash-1797066037-47bd7cb6 | illegal-move rate 0.83 to 0.17; optimal-move rate flat at 0.33 |

Costs are the metered charges of the verified tiny runs (Spot, one GPU); the `--cost` estimate
for each config is in its README. Results at this scale are smoke evidence that the wiring
works and the signal moves in the right direction, not benchmarks.

## Two ways to train

**Built-in algorithms** (`algorithm = "sft"` or `"grpo"`): Flash runs the whole loop on the GPU
worker. Submit with `flash train configs/<x>.toml --background` and monitor with
`flash runs log <run-id>`. GRPO supports multi-turn environments, native `tool_schemas`,
structured outputs and image observations.

**Custom algorithms** (`algorithm = "custom"`, `[custom] file = "../script.py"`): your
`async def main(client)` runs on your machine and drives a managed GPU session with
Tinker-style primitives: `encode`, `sample`, `forward`, `forward_backward_custom`, `optim_step`.
`client.environment()` loads the run's `[environment]` (dataset, prompts, reward) locally.
Keep `flash train` running (it cannot be backgrounded; use tmux); Ctrl-C cancels the run. The
GPU session bills while it is open, so prepare data before heavy loops and keep
`[custom] max_wall_seconds` tight.

The custom recipes use `flash.custom.rl_losses` (freesolo-flash 1.5.48+): torch-free
policy losses for `forward_backward_custom(data, loss_fn, gradients=True)`:

| loss | per-token gradient |
| --- | --- |
| `importance_sampling_loss_fn` | `-r A` (optionally truncated at `max_ratio`) |
| `ppo_clip_loss_fn` | `-r A`, zero where the clipped term is the minimum |
| `cispo_loss_fn` | `-clip(r) A` (clipped ratio as a stop-gradient weight) |
| `gspo_loss_fn` | `-s A / T` with one sequence ratio `s`, whole rows clipped |
| `dro_loss_fn` | `-A + beta (logprob - old)` (quadratic trust region) |
| `dpo_loss_fn` | DPO over (chosen, rejected) row pairs against a frozen reference, optional chosen-NLL anchor (`sft_weight`) |

plus `completion_datum` (score only the completion tokens, aligned with `sample()`'s
logprobs), `group_advantages` and `reverse_kl_advantages`. Because they need no torch, the
CLI's "torch is not installed" warning does not apply to these scripts.

## Conventions

- Models: `Qwen/Qwen3.5-0.8B-Base` for custom and SFT recipes, `Qwen/Qwen3.5-9B-Base` for
  built-in GRPO (small-model GRPO currently hits a vLLM KV-cache crash on 0.8B).
- Every config sets `[gpu] spot = true` and `max_count = 1`. Replace `project` and
  `[environment] id` with yours: `flash env push --project <uuid> --name <recipe> .` prints the id.
- Custom scripts render prompts in the Qwen3.5 chat format with thinking off, exactly as
  serving does, and cut Base-model samples at the first `<|im_end|>`.
- Datasets are synthetic and deterministic so every reward is exact; swap in your own rows
  with the same fields.

## Limitations found while verifying

- **Flash serving cannot be a distillation teacher.** `serve.freesolo.co` has no
  `/v1/completions` and no `echo`/prompt logprobs, so teacher logprobs on student tokens need an
  external OpenAI-compatible completions server (vLLM, a provider, or `local_teacher.py`). Chat
  `logprobs` with `logprob_token_ids` do work, which is what the RLHF judge uses.
- **0.8B custom-run adapters fail `flash models deploy`.** The deployment smoke gets
  `400 Bad Request`; these adapters list explicit target modules including the Gated DeltaNet
  projections, while a built-in SFT adapter on the same base (`all-linear`) deploys. RLHF
  stage 2 was therefore verified with the 9B Base model as a zero-shot judge on the same path.
- **A policy and a reward model cannot share one session** (one LoRA adapter per custom
  session), so RLHF needs two runs plus a deployment.
- **Custom runs cannot be backgrounded.** `flash train` must stay attached (tmux); Ctrl-C
  cancels. GPU ops on one session are serialized, so "async" RL overlaps host work (reward
  scoring, teacher calls, data prep) with GPU work, not two GPU ops.
- **Spot cold starts and preemptions.** Cold starts took 8-15 min; several runs were preempted
  and resumed (DPO v1 resumed from step 1 and reproduced step 2 exactly). Plan wall-clock caps
  (`max_wall_seconds`) with that in mind. `save_every` is rejected on Spot (checkpointing is
  automatic).
- **DPO over-optimizes fast.** At lr 2e-4, margins passed 100 in 8 steps and held-out accuracy
  fell 0.81 to 0.25; at 2e-5 without an anchor it still fell 0.56 to 0.06 because replies
  stopped ending (chosen and rejected share the end-of-turn token). `sft_weight = 1.0` fixed it
  (0.56 to 0.94). Watch held-out samples, not just `dpo_loss`.
- **Built-in GRPO on 0.8B-Base** hits a vLLM KV-cache crash, so GRPO recipes use 9B-Base.
- The CLI warns "torch is not installed" for every custom run; it does not apply to
  `rl_losses` (torch-free, `gradients=True`).
