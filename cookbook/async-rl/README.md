# async-rl: off-policy RL with importance-sampling correction

**Algorithm:** `custom` (`async_rl.py`) · **Model:** `Qwen/Qwen3.5-0.8B-Base` · **Environment:**
[grpo-math](../grpo-math) · **Expected cost:** under $0.50 for 4 steps (session time dominates)

## What and why

Synchronous RL alternates "sample a batch, score it, train on it", so the GPU idles while
rewards are computed (judges, sandboxes, test suites) and the reward workers idle while the GPU
trains. Pipelining the two means training on samples from a slightly older policy, which biases
the gradient unless it is corrected.

`async_rl.py` keeps one rollout batch in flight: batch k+1 is requested before the update on
batch k, so its reward scoring overlaps training. Each sample keeps the logprobs of the policy
that produced it, and the update uses the PPO clipped ratio
`exp(logprob_now - logprob_behavior)` (`flash.custom.rl_losses.ppo_clip_loss_fn`) to correct
for the lag. Every step logs:

- `staleness`: updates between sampling and training, read from each sample call's own
  `step` (0 for the first batch, about 1 after);
- `ppo_mean_ratio` and `ppo_clip_fraction`: if the ratio drifts far from 1 or many tokens
  clip, the lag is too large for the learning rate;
- `reward_mean` and `correct_rate` from the environment.

Swap the loss for `cispo_loss_fn` (keeps a gradient on clipped tokens),
`importance_sampling_loss_fn(..., max_ratio=2.0)` (truncated IS) or `gspo_loss_fn`
(sequence-level ratio); all are torch-free and unit-tested in
`tests/test_custom_rl_losses.py`.

**What overlaps.** One custom session executes GPU operations in submission order, so this
overlaps host work (reward computation, data preparation, remote judges) with GPU work; it does
not run sampling and training kernels simultaneously on the one GPU. The gain is largest when
rewards are slow.

## Run

```bash
pip install 'freesolo-flash>=1.5.48' freesolo
cd cookbook/grpo-math && flash env push --project <project-uuid> --name grpo-math .
cd ../async-rl
# set project and [environment] id (the grpo-math id) in configs/async.toml, then
flash train configs/async.toml --cost
flash train configs/async.toml          # keep it running
```

## Verified run

See the table in [../README.md](../README.md).
