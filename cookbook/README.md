# Flash cookbook

Ready-to-run training recipes for Flash. Each folder is a complete Flash project: an
`environment.py` with a small committed dataset (and the `make_dataset.py` that generated it),
TOML configs, and for custom algorithms the Python script that drives the GPU.

| recipe | what it teaches | algorithm | model | expected cost | verified run | result |
| --- | --- | --- | --- | --- | --- | --- |
RESULTS_TABLE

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
| `dpo_loss_fn` | DPO over (chosen, rejected) row pairs against a frozen reference |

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
