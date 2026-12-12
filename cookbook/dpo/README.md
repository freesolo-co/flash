# dpo: offline DPO from preference pairs (and where online DPO lives)

**Algorithm:** `custom` (`dpo.py`) · **Model:** `Qwen/Qwen3.5-0.8B-Base` · **Expected cost:**
about $0.15 metered for 8 steps; the GPU session is billed while it is open, so keep the
script's setup short (`flash train configs/dpo.toml --cost`)

## What and why

DPO trains directly on preferences, no reward model and no sampling: raise the likelihood of
the chosen reply relative to the rejected one, measured against a frozen reference so the
policy cannot drift arbitrarily. Use it when you have (prompt, better, worse) triples from
human labels, a judge, or A/B logs.

- `make_dataset.py` writes 128 training triples and 32 held-out prompts. The chosen reply is the
  right number; the rejected one is a wrong number or the right number buried in filler.
  Any jsonl with `input` and `metadata.chosen` / `metadata.rejected` works unchanged.
- `environment.py` serves the triples and a reward (1.0 when a reply equals the chosen one)
  used for held-out accuracy and by online DPO.
- `dpo.py` encodes each pair as two completion-only rows
  (`flash.custom.rl_losses.completion_datum`), takes the reference logprobs with one `forward`
  at step 0 (stored in `algorithm_state`, so a Spot resume keeps the same reference), then
  trains `flash.custom.rl_losses.dpo_loss_fn` (beta 0.1, lr 2e-5, 8 pairs per step, chosen-NLL
  anchor `sft_weight = 1.0`). It logs the DPO loss, margin and pair accuracy per step, and greedy
  held-out accuracy before and after with sample replies.
- Why the anchor: without it the live run widened the margin by also lowering the chosen
  replies, including the end-of-turn token both replies share, so replies stopped ending and
  held-out accuracy fell 0.56 to 0.06. With it: 0.56 to 0.94.

## Online DPO

`flash custom init --project <uuid>` writes the online-DPO starter (`flash/custom/starter.py`):
it samples two replies per prompt, ranks them with `env.reward`, and trains toward the better
one. Point its `[environment] id` at this recipe's environment to run it on the same data.

## Run

```bash
pip install 'freesolo-flash>=1.5.48' freesolo     # the controller runs on your machine
cd cookbook/dpo
flash env test . --split preferences
flash env push --project <project-uuid> --name dpo .
# set project and [environment] id in configs/dpo.toml, then
flash train configs/dpo.toml --cost
flash train configs/dpo.toml                      # keep it running; Ctrl-C cancels the run
```

The script is torch-free (`gradients=True` losses), so the CLI's "torch is not installed"
warning does not apply to it.

## Verified run

See the table in [../README.md](../README.md).
