# on-policy-distillation: a teacher grades the student's own tokens

**Algorithm:** `custom` (`distill.py`) · **Student:** `Qwen/Qwen3.5-0.8B-Base` ·
**Teacher:** any Qwen3.5/3.8 model behind an OpenAI-compatible `/v1/completions` with
`echo` + `logprobs` · **Environment:** [sft-chat](../sft-chat) prompts · **Expected cost:**
under $0.50 of Flash GPU for 8 steps, plus your teacher's tokens

## What and why

SFT on teacher outputs trains the student on states it may never reach itself; RL gives one
scalar per episode. On-policy distillation does neither: the student samples, the teacher
scores every token of that sample, and each token's advantage is
`teacher_logprob - student_logprob`. A policy-gradient step on those advantages minimizes the
reverse KL(student || teacher) on the student's own distribution, so the student is corrected
exactly where it goes off-track, with a dense per-token signal.

- `teacher.py` sends the student's exact token ids (no re-tokenization) to
  `TEACHER_BASE_URL/completions` with `echo: true, logprobs: 1` and slices out the completion's
  logprobs. The teacher must share the student's tokenizer.
- `distill.py` samples 4 prompts x 4 completions per step, fetches teacher logprobs
  concurrently on worker threads, builds per-token advantages with
  `flash.custom.rl_losses.reverse_kl_advantages`, and trains with
  `importance_sampling_loss_fn` (ratio 1 on-policy, so plain REINFORCE on the advantages). It
  logs `reverse_kl` per step (should fall) and greedy held-out accuracy before and after.
- `local_teacher.py` is a 90-line local teacher server (torch + transformers) for trying the
  recipe without a hosted endpoint.

## Teacher configuration (environment variables, read from the shell running `flash train`)

| variable | example |
| --- | --- |
| `TEACHER_BASE_URL` | `https://api.fireworks.ai/inference/v1`, a vLLM server, or `http://127.0.0.1:8011/v1` |
| `TEACHER_MODEL` | the teacher id at that endpoint |
| `TEACHER_API_KEY_ENV` | the NAME of the variable that holds the key (default `TEACHER_API_KEY`) |

Flash's own serving (`serve.freesolo.co`) does not offer prompt logprobs (`echo` is rejected
on chat completions and there is no `/v1/completions`), so it cannot be the teacher today.
Hosted Qwen teachers whose tokenizer matches Qwen3.5 ids exactly work as-is.

## Run

```bash
pip install 'freesolo-flash>=1.5.48' freesolo
# a local teacher (needs torch + transformers), or point the variables at a hosted one
python local_teacher.py --model Qwen/Qwen3.5-0.8B --port 8011 &
export TEACHER_BASE_URL=http://127.0.0.1:8011/v1 TEACHER_MODEL=Qwen/Qwen3.5-0.8B
cd ../sft-chat && flash env push --project <project-uuid> --name sft-chat . && cd -
# set project and [environment] id (the sft-chat id) in configs/distill.toml, then
flash train configs/distill.toml        # keep it running
```

## Verified run

See the table in [../README.md](../README.md). The verified run used the local teacher with
`Qwen/Qwen3.5-0.8B` (the instruct model) teaching `Qwen/Qwen3.5-0.8B-Base`; a larger hosted
teacher is the realistic setup.
