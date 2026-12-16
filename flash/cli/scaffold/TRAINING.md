# TRAINING.md — how to actually improve a model with Flash

> **If you are an AI agent asked to train a model here, read this first.**
> `flash env setup` dropped this file next to your `environment.py` and `configs/`.
> It is the playbook Freesolo's own training agents follow to turn a _finished_
> run into a model that _measurably improved_. The mechanics live in the hosted
> docs (https://docs.freesolo.co); this file is the judgment that sits on top of them.

A run that reaches `done` is **not** the same as a run that worked. Submitting a run
is not a result. The whole job is to design the learning signal, read what the run
actually produced, and decide — honestly — whether the model got better.

---

## Using Flash

Flash is a **managed** training service with a thin CLI/client. You author an
environment (the task + its reward), publish it, and submit SFT or GRPO runs from a TOML config. Flash allocates the cheapest fitting managed GPU class, runs the job,
streams logs back, and serves the result. You never handle infrastructure credentials —
you authenticate once with a freesolo API key, and everything below is a `flash` CLI
command.

### Install & authenticate

```bash
pip install 'freesolo-flash[env]'   # the `flash` CLI plus the freesolo SDK `flash env test` needs
export FREESOLO_API_KEY=fslo_...     # create a key at https://freesolo.co
flash login                          # validates and stores the key without exposing it in argv
flash whoami                         # confirm the identity behind your key
flash projects create "my project"     # prints the canonical project UUID
flash models list                     # supported base model ids
flash gpus                           # managed GPU classes with estimated $/hr
```

**Install the CLI with its `env` extra so the `freesolo` SDK lands in the _same_ interpreter.**
Your `environment.py` imports `freesolo`, and `flash env test` loads that module in the
CLI's **own** interpreter. A plain `freesolo-flash` install has no dependencies at all, so
an isolated install (`pipx`, `uv tool install`) runs `flash` fine but cannot run
`flash env test`, even when `python -c "import freesolo"` works in your shell. The `env`
extra declares the SDK:

```bash
uv tool install 'freesolo-flash[env]'        # isolated tool venv, SDK included
pipx install 'freesolo-flash[env]'           # same with pipx
uv venv && uv pip install 'freesolo-flash[env]'  # or a project venv; then use ./.venv/bin/flash
```

`uv venv` first is not optional: with no virtual environment active, `uv pip install`
installs nothing and exits with _"No virtual environment found; run `uv venv` to create an
environment"_. (The `uv tool` and `pipx` lines manage their own venv.)

Because the SDK is a declared dependency of the extra, `uv tool upgrade` and a reinstall keep
it as long as the command names `[env]`. If the SDK is missing, `flash env test` says so and
prints the exact install command for the interpreter it runs in (for a `uv tool` install:
`uv tool install 'freesolo-flash[env]' --force`).

**`flash whoami` before you create anything.** `flash login` writes a machine-wide
credential to `~/.flash`, but `FREESOLO_API_KEY` in your environment — including one
picked up from a `.env` file you sourced — **silently overrides it**. Because both
credentials are valid, a mismatch does not surface as an auth failure; it surfaces later
as `project '<uuid>' does not belong to the authenticated organization`, or as a project
quietly created in the wrong org. Pin the key explicitly for a run rather than relying on
ambient state:

```bash
flash whoami                                    # which org/key am I actually using?
FREESOLO_API_KEY=fslo_... flash train ...       # pin this run's identity
env -u FREESOLO_API_KEY flash train ...         # or force the `flash login` credential
```

**Run visibility follows the key that submitted the run, not the org.** If you rotate API
keys, runs submitted by the old key return `unknown run_id` from the new one — same
account, same org, same user. You cannot re-serve, re-deploy, or re-evaluate those runs
from the new key, so **archive baseline results to disk** rather than planning to
regenerate them. (`init_from_adapter` is unaffected: it resolves server-side at submit.)

### The project layout (`flash env setup` created this)

```text
environment.py          # the task: how to prompt the model and how to score it
dataset/train.jsonl     # training rows, one JSON object per line: {"input": ..., "output": ...}
configs/sft.toml        # an SFT run config
configs/rl.toml         # a GRPO (RL) run config
TRAINING.md             # this file
```

`flash env setup` scaffolds into the **current directory** and takes no positional name —
`flash env setup my-env` is an error. The name is supplied later, at `flash env push
--name`. It also bakes `--project` into every generated config, so **create the project
first**, then `cd` into an empty folder and scaffold:

```bash
mkdir my-env && cd my-env
flash env setup --project <project-uuid>
```

**Dataset rows: put per-example state under `metadata`.** A `TaskExample` exposes `input`,
`output`, `metadata`, and the untouched source row as `.record`. Extra top-level keys do
survive to the worker on `.record`, but `id`/`_id` are always **ignored and replaced** with
an auto-generated positional handle, and individual consumers may project a row onto the
canonical columns. Reading `example.metadata["board"]` (or `example.record["board"]`) is
stable; assuming an `example.board` attribute is not. Assert the shape in your own test so
the constraint is enforced rather than remembered — an environment that reads a field the
worker does not carry fails **remotely, on a paid run**, long after `flash env test` passed.

### 1. Author the environment

`environment.py` defines the task. A single-turn env subclasses
`EnvironmentSingleTurn`, turns a row into a prompt, and scores the model's response
with a `RewardResult` (see _Reward design_ below). `load_environment()` is the entry
point Flash calls:

```python
from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult


class MyEnv(EnvironmentSingleTurn):
    dataset = load_jsonl("dataset/train.jsonl")  # rows -> TaskExample(input=..., output=...)

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        expected = str(example.output if example.output is not None else "").strip()
        score = 1.0 if expected and expected in response_text else 0.0
        return RewardResult(score=score, threshold=1.0)


def load_environment(**kwargs) -> MyEnv:
    return MyEnv()
```

For tool use, dialogue, or games, subclass `EnvironmentMultiTurn` instead and drive the
conversation across turns. The reward is the same `RewardResult` contract either way.

**Native tool calling (multi-turn GRPO).** Declare the tools the model may call as
`tool_schemas` on the environment — a list of OpenAI function declarations (the `tools` array of
a chat request), as a class attribute or a zero-argument method. Do not render them into the system
prompt yourself and do not parse `<tool_call>` text yourself:

```python
class RetailEnv(EnvironmentMultiTurn):
    tool_schemas = [
        {
            "type": "function",
            "function": {
                "name": "get_order_details",
                "description": "Look up one order by id.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    def step_episode(self, example, messages, assistant_response):
        turn = messages[-1]  # {"role": "assistant", "content": ..., "tool_calls": [...]}
        replies = [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": run_tool(
                    call["function"]["name"], json.loads(call["function"]["arguments"])
                ),
            }
            for call in turn.get("tool_calls", [])
        ]
        return EnvironmentStepResult(done=not replies, messages=tuple(replies))
```

- Declarations are validated exactly as a serving chat request's `tools` are (closed object schemas:
  an omitted `additionalProperties` is closed, any value but `false` is refused; no `strict`); a
  malformed one fails at load.
- Flash renders them with the chat template's own `tools=` into the first prompt, every
  generation prefix, and the glue for every environment reply, so the policy trains on exactly the
  prompt serving renders for the same conversation (and that SFT renders for a row's `tools`).
- After each turn Flash parses the text with the serving tool-call parser. `messages[-1]` is the
  OpenAI assistant message: `content` is the text before the call (`""` when none) and
  `tool_calls[].function.arguments` is a JSON string. `assistant_response` stays the raw text, so
  for a call it no longer equals `messages[-1]["content"]`. Text that is not a well-formed call of a
  declared tool stays plain `content` with no `tool_calls`, as serving would return it.
- Reply with `{"role": "tool", "tool_call_id": ..., "name": ..., "content": ...}` messages (and/or
  `user` messages); the template renders them in its native tool-response format. Only environment
  replies carry these fields — the initial prompt stays role/content.
- Supported on multi-turn GRPO, text and image-bearing alike: an image prompt (and any
  image-bearing reply from an `image_observations` environment) renders through the processor with
  the same `tools=`, so it is the text render plus the image placeholders. Single-turn runs with
  `tool_schemas` are refused at startup, as are `[train].stop_sequences` that overlap the tool-call
  grammar. A dataset row may also carry `tools` (as SFT rows do), but it must equal `tool_schemas`.

If the environment class can return image-bearing user observations from `step_episode`, declare
`image_observations = True` on that class. This is a class capability, not a TOML setting: Flash uses
it to reject a text-only model before model work. Set it only for environments that
can actually emit images. The capability does not by itself enable per-turn image rollout wiring.

### 2. Publish the environment

A managed run references a **published** environment by id — so push your folder first:

```bash
flash env push --project <project-uuid> --name my-env .       # uploads this project; prints an env id like "your-org/your-project/my-env"
flash env list                       # local env sources you can push
```

To train against an env someone else published, just set its slug as `[environment] id` —
no separate step is needed. Paste the returned id into `[environment] id` in **both** configs.
Re-push after any
edit to `environment.py` or `dataset/` so the managed run uses your change.

**Self-hosted plane?** `flash env push` publishes to Freesolo's managed environment hub, which
your plane cannot write to, and a bare `your-org/your-project/my-env` slug resolves against that same hub. Use
the git form instead — commit this folder to a repo your plane can read, then name it directly:

```toml
[environment]
id = "github:OWNER/REPO@REF:environment.py"    # REF is a branch/tag name without `/`, or a commit
                                               # sha; the path is the file, or a directory holding
                                               # environment.py. For a branch, use the repo's
                                               # actual DEFAULT branch -- check it rather than
                                               # assuming `main`, since it depends on how the repo
                                               # was created. A ref that does not exist fails with
                                               # GitHub's "No commit found for SHA: <ref>".
```

The ref is resolved at submit time, so re-pushing the repo and re-submitting picks up your edits
the same way `flash env push` does on the managed plane. Pin a commit sha instead of a branch when
you want a run to stay reproducible.

A `github:` id is accepted only by a plane running with `FLASH_STANDALONE=1`. An identity-backed
plane takes managed hub ids only and answers this form with a 400 naming the id.

**A private repository needs `GITHUB_TOKEN` on the plane, not in your shell.** The ref is fetched by
the control plane, which authenticates with its own `GITHUB_TOKEN` and forwards no credential of
yours — so a private repo that you can clone locally still resolves as missing unless the plane
itself holds a token that can read it. Either keep the environment repo public, or export a
`GITHUB_TOKEN` with read access in the control plane's environment.

`flash env eval` does not accept a `github:` id. It grades against a _published_ environment so the
report can be filed under that identity, and refuses any reference that names no hub page — so on a
standalone plane, the two commands below that mention it (`env eval` with `--split`/`--param`, and
the held-out-suite workflow) are unavailable. `flash env test` is unaffected and remains the local
gate.

**Validate locally before you push** — but know what the local gate does and does not
cover:

```bash
flash env test .                     # imports environment.py, loads the dataset, runs the scorer
flash env pull your-org/your-project/my-env -o ./pulled   # -o must be a FILE for a single file, a DIR for a
                                             # whole env; a new path is created for you, but an
                                             # existing non-empty dir is refused
```

**Validate the parameters your run actually trains on.** Left alone, `flash env test` calls
`load_environment()` at its _defaults_ — potentially a different dataset file than your run
uses, so the gate can pass while the real training path is broken, or fail while the real
path is fine. Pass the run's own `[environment.params]` instead: `--split` sets the split,
and `--param KEY=VALUE` (repeatable, values parsed as TOML scalars) sets every other kwarg.
For a run configured as

```toml
[environment.params]
split = "train_sft"
difficulty = "hard"
max_turns = 4
```

validate it with the matching invocation:

```bash
flash env test . --split train_sft --param difficulty=hard --param max_turns=4
```

Values keep the types `[environment.params]` would give them — `max_turns=4` arrives as an
int, `strict=true` as a bool, and anything that does not parse as a TOML scalar as text.

`flash env eval` takes the same two flags, for the same reason: a held-out suite scored
against a differently-configured environment is not measuring your run.

For a multi-turn environment, `flash env eval` still defaults to one prompt and one reply, which is
a valid first-action check. Set `grades_episodes = True` on a suite to play one generation per turn.
A scorer with the recommended `score(case, response, state)` signature receives the finished
transcript state; otherwise the scorer receives only the episode's final response text.

An environment with `tool_schemas` is evaluated the way GRPO trains it: every request sends the
declarations as `tools`, each turn reaches `step_episode` with the parsed call in
`messages[-1]["tool_calls"]` (and the raw call text as `assistant_response`), its `role: "tool"`
replies go back on the next request, and the episode ends on `done` or the turn budget. A
single-reply suite also receives the raw call text. An uploaded episode case records the whole
transcript (calls and tool results included) as its input. Image cases send their images alongside
the `tools`, which needs a deployment whose serving accepts tools on image-bearing requests.

**It is also a three-example smoke test, not a dataset audit.** `flash env test` runs the
contract checks against the **first 3 rows only** (`_DEFAULT_EPISODES = 3`, and it iterates
`dataset[:episode_count]`), so a malformed prompt, a scorer that raises, or a bad episode
shape anywhere past row 3 sails through a green local gate and is first exercised by the
paid worker. On a heterogeneous dataset — mixed sources, mixed difficulty, a long tail of
odd rows — loop your own scorer over **every** row before you pay for a run. The local pass
means "this env imports and the contract holds for a sample", not "every row is safe".

**A hash comparison against the published env is not a valid staleness check.** `flash env
push` injects a small `sys.path` import shim into `environment.py` at publish time, so
`environment.py` **always** hashes differently after a round-trip while `dataset/` files
pass through byte-identical. Diff the content — the reward logic, constants, and episode
contract should be identical — and hash the dataset files for the data half.

### 3. Configure the run (TOML)

```toml
model = "Qwen/Qwen3.5-9B"   # see `flash models list`
project = "PROJECT_UUID"  # required UUID from `flash projects create`
algorithm = "sft"           # "sft" (supervised) or "grpo" (RL)
# thinking = true           # opt-in reasoning mode, for models that support it
# seed = 42                 # the run's one seed; omitted defaults to 42

[environment]
id = "your-org/your-project/my-env"      # the id printed by `flash env push`
                            # self-hosted plane: "github:OWNER/REPO@REF:environment.py" (see above)
# params = { split = "train" }    # kwargs passed to load_environment(); the table is
                                   # `params` — NOT `args`
# secrets = ["SERPAPI_API_KEY"]   # only the NAMES of env vars your environment reads;
                                   # values are pulled from your shell/.env at submit time,
                                   # never stored in the spec
# pip = ["pymongo>=4.6"]          # third-party packages your scorer imports, installed on the
                                   # worker alongside Flash's own requirement (never instead of it)

[train]
epochs = 1                  # one pass over the retained train rows
max_examples = 2            # rows to train on (the starter dataset has 2)
# max_steps = 100           # positive values set the exact optimizer-update horizon
# save_at_steps = [10, 50, 100]  # requires max_steps; overrides save_every
lora_rank = 32              # lora_alpha defaults to 2 x lora_rank; set it to override
# All knobs live under [train]. Do not add [sft] or [grpo] tables.

[wandb]
# new scaffolds set `project` from the selected Freesolo project and `run_name` from the folder
# plus algorithm. edit either value as needed; only `project` and `run_name` are allowed.
# project  = "my-project"
# run_name = "sft-run-1"
```

**Knobs are scoped by algorithm.** `[train]` is one flat table shared by the built-in algorithms,
but a knob the run's algorithm cannot consume is REJECTED at parse time rather than silently
ignored. Everything in the block above (`epochs`, `max_examples`, `max_steps`, `save_every`,
`save_at_steps`, `lora_rank`, `lora_alpha`, `learning_rate`, `max_context_tokens`,
`init_from_adapter`) applies everywhere. These do not:

| knob                                                                                                            | sft      | grpo     |
| --------------------------------------------------------------------------------------------------------------- | -------- | -------- |
| `batch_size`                                                                                                    | yes      | rejected |
| `prompts_per_step`                                                                                              | rejected | yes      |
| `group_size`, `temperature`, `max_completion_tokens`, `kl_penalty_coef`, `stop_sequences`, `structured_outputs` | rejected | yes      |
| `thinking_length_penalty_coef`, `credit_assignment`                                         | rejected | yes      |
| `policy_loss`, `loss_agg_mode`                                                                                  | rejected | yes      |

**The optimizer batch has a different name per algorithm because it is a different quantity.**
Under SFT, `batch_size` is an input to the packaged-dataset estimate, which resolves it against the
selected row count into the optimizer batch (and pins it to 1 when packing is off). Under
GRPO there is no profile: `prompts_per_step` IS the optimizer batch, straight through to verl's
`data.train_batch_size` and `ppo_mini_batch_size`. They were one key once, which meant the standard
SFT out-of-memory workaround `batch_size = 1`, copied into an RL config, silently trained one prompt
per update. Now it is a parse error naming the key you want.

So `credit_assignment` (multi-turn GRPO defaults to one reward per rollout; `"per_turn"` gives
turn-level credit, needs `per_turn_rewards` metadata, and is unsupported for tool-calling envs —
see below) belongs on a `grpo` run, and setting it on `sft` is a submit-time error.

**Key placement that is easy to get wrong.** Every one of these is a real submit-time
error or a wrong-config-that-still-runs; `--dry-run` catches the loud ones for free.

| You might write                               | The schema wants                               | What happens                                                             |
| --------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------ |
| `[environment] args = {...}`                  | `[environment] params = {...}`                 | rejected as an unknown `[environment]` key                               |
| `[wandb] name = "..."`                        | `[wandb] run_name = "..."`                     | `[wandb] unknown key(s): name`                                           |
| `[train] thinking = true`                     | top-level `thinking = true`                    | rejected under `[train]`; misplacing it trains the wrong mode            |
| `[train] lora_alpha` with `init_from_adapter` | omit it for a warm start only                  | rejected — the source adapter's alpha is authoritative                   |
| `[train] max_tokens = 512`                    | `max_completion_tokens` / `max_context_tokens` | rejected as an unknown `[train]` key                                     |
| `[sft]` / `[grpo]` tables                     | `[train]`                                      | rejected — allowed tables are `environment`, `train`, `gpu`, and `wandb` |

`WANDB_API_KEY` is a default runtime secret, but it is only read from the process
environment or a `.env` **next to your CWD or the config** — not from a `.env` one
directory up. Verify what the server actually recorded rather than trusting the file: the
submitted spec is echoed back, so confirm e.g. `"thinking": false` there before you spend.

**SFT requires an explicit `[train] max_examples`**, even for an uncapped run — set it to
the dataset's exact row count. Count records, not newlines: `wc -l` is off by one when the
final JSON object has no trailing newline (silently dropping that last row from training)
and over-counts if the file has blank lines. Count the way the loader reads it:

```bash
python -c "print(sum(1 for l in open('dataset/train.jsonl') if l.strip()))"
```

That line is right only when your environment serves exactly that file unmodified. The
worker never reads `dataset/train.jsonl` — it calls `env.dataset()` and slices the result
(`train[:max_examples]`). If `[environment.params]` selects a different split, or
`load_environment()` filters, dedupes, or generates rows, the file count is the wrong
number: too low and you silently train on a subset, too high and you have mispriced the
run. Count what the worker will actually get, with the **same params as the submitted
config**:

```python
from flash.envs.loading.base import load_environment

env = load_environment("<your-env-id>", params={...})  # the [environment.params] you submit
print(len(env.dataset()))
```

There is no "all" sentinel, so this number is duplicated from the data into the config and
**can drift**: if the dataset later grows, a stale `max_examples` silently trains on a
subset instead of erroring. Re-check it whenever the dataset or the params change.

Select Spot directly in your editable training TOML:

```toml
[gpu]
spot = false # set true for Nebius Spot; false uses regular training
```

Spot only uses Nebius preemptible VMs, with RTX Pro 6000, H100, H200 and B200. Each has one rate
per GPU-hour, which is what Spot charges. It is recomputed every 3 days as 1.7× the median of the
cheapest Nebius price for that GPU over the previous 3 days (without price history: $1.56 for RTX
Pro 6000, $1.26 for H100, $2.06 for H200 and $2.66 for B200). A run is billed at the rates in force
when it was submitted, so a later update never reprices it. Flash buys
the GPU-hours itself and follows the market: a queued run waits up to 90 minutes for a price near
the last 3 days' low (its price bar rises fast at first, then levels off), except that a run whose
quoted expected cost is under $1.00 starts on the cheapest fitting live price right away (set
`wait_for_low_price = true` under `[gpu]` to make it wait too; the quoted rate is charged either
way). No run ever starts above the 90th percentile of
a GPU pool's own price over the last 7 days, and a running VM's max price sits 2% above the highest price of the last 7 days,
so only a new weekly high stops it (the run then requeues and resumes from its last checkpoint).

- **Which card:** a queued run waits for every class that fits its plan (an H100 run also takes an
  H200 or a B200). Among those, it launches on the one with the lowest estimated
  cost for the whole job (price × step time), so a cheaper but slower card wins only when it
  really finishes for less.
- **After an out-of-memory failure:** the retry is only offered cards with more memory than the
  one that ran out. The same card is never offered again.
- **Evictions:** a Spot eviction requeues the run on the same plan and resumes from its last
  checkpoint. Cancellation and the run deadline bound the wait, not the retry budget.
- **No capacity:** if every affordable class and region refuses the run twice, Flash keeps
  trying for up to 8 hours. It then ends the run as `spot_capacity_exhausted`, an infrastructure
  failure that is not charged. A pinned Spot run never falls back to Modal.
- **Model weights:** each Spot region keeps a shared, read-only cache of base-model weights, so a
  model another run already loaded starts without downloading it again. Weights are cached per
  exact commit, and a run asking for `main`, a branch or a tag gets the commit that name pointed
  to when its VM staged the weights.

GPU allocation and Azure artifacts are **managed**: the allocator picks the cheapest fitting
shape (class, card count, and provider), and `train.hf_repo` remains platform-managed. GPU
class and card count are not user-configurable: `type`, `count`, and `providers` are rejected
at parse time. `[gpu] provider = "<name>"` optionally pins where a run trains (`modal`, `spot`,
or `lambda` on a self-hosted plane with Lambda credentials -- managed Flash has no Lambda training
provider); omit it for automatic allocation, which never picks Spot or Lambda.
`spot = true` is the legacy spelling of `provider = "spot"`. `max_count` caps the card count. Run artifacts are stored in a
private environment-scoped repo with content-addressed Flash code snapshots. Set `seed` only at the
top level: a run has exactly one seed, and if a host fails Flash executes another attempt of that
same run rather than a new one, so every attempt trains on the seed you set here.
Compose or tweak configs without editing files: `--config extra.toml` (deep-merge) and
`--set key=value` (e.g. `--set train.epochs=3`); repeats resolve left to right.

### 4. Submit

```bash
flash train configs/sft.toml --dry-run     # validate the config on the server — no GPU, no charge
flash train configs/sft.toml --cost        # pre-flight USD estimate (expected + total), then exit
flash train configs/sft.toml               # submit and follow logs (Ctrl-C detaches)
flash train configs/sft.toml --background  # submit and return immediately
```

`--cost` shows two numbers:

- **EXPECTED:** the typical charge, fitted to measured runs (usually within about 15%).
- **TOTAL:** a conservative estimate. Your balance is checked against it before submit.

Neither one is a spending limit. You are billed for metered training time only: from the first
optimizer update to the end of training, at the rate of the card you actually rented. Setup
(provisioning, model download, initialization, publishing) is never billed.

> **Killing `flash train` does NOT cancel the run.** Submission happens server-side; the
> command then merely _streams_ status. Interrupting it — or wrapping it in `timeout` —
> kills only the client-side stream while the run keeps billing on its GPU, and re-running
> the command creates a **second** run. Two GPUs then bill in parallel for the same
> experiment.
>
> - Never wrap `flash train` in `timeout`, and use `--background` when you do not want to
>   watch.
> - A submit that ended unconfirmed (a timeout or dropped connection before any run id was
>   printed) is the exception: re-running the identical command within 24 h attaches to
>   that same submission instead of creating a second run. Once a run id was printed, a
>   rerun is a new run.
> - After any interrupted submit, reconcile with `flash runs list` **before** re-running.
>   The list shows only run id, state, algorithm, cost, GPU and model — not `max_examples`
>   or `[wandb] run_name` — so identify the live duplicate by running `flash runs status`
>   on each recent candidate id, and cancel the one you did not mean to keep.
> - Probe affordability with `--dry-run`: it starts no GPU job and incurs no training
>   charge. It _does_ persist a run record, so expect a `dry_run` entry to appear in
>   `flash runs list` — don't mistake it for a live duplicate during that reconcile.
> - A cancel lands in `cancelled` whether the run was still in setup or already training;
>   it is not reclassified as `failed`. Either way billing stops.

### 5. Monitor

```bash
flash runs status <run-id>            # state + accrued cost
flash runs log <run-id>               # reward/loss trend + worker console/error logs + any traceback
flash runs log <run-id> --follow      # stream a live run to completion
flash runs list                  # all your runs and their state/cost
flash runs cancel <run-id>            # stop a run
```

Live GRPO metrics update at the managed HEARTBEAT cadence, not after every optimizer step.
The terminal heartbeat carries the latest bounded metric backlog so short runs still surface data.

**A run that looks frozen usually is not.** Reporting is on a fixed multi-minute cycle, and
some stages are announced once and then do un-instrumented work — so an unchanging stage
label, a flat step counter, or an idle GPU **prove nothing on their own**. Two distinct
situations produce an identical-looking `status`:

- _Normal quiet._ The last heartbeat is recent; the worker is simply between reports.
- _Preemption._ The worker died mid-stage and stopped heartbeating. The control plane keeps
  serving the **last** heartbeat it received, so `status` still reports `running` at
  whatever stage was announced, with a stale GPU snapshot attached.

**Heartbeat _age_ is the useful signal — but it is not proof on its own, and quiet is
normal.** Uploads are deliberately throttled: during training the worker publishes at most
about once every **900 s** (15 min), so a timestamp that has not moved for several minutes
is the _expected_ steady state, not a symptom. Upload failures can stretch the gap further.
`flash runs status` says so itself once the heartbeat passes 5 minutes — _"heartbeat uploads
are throttled; quiet is not dead"_.

- _ under ~15 min:_ tells you nothing is wrong. Do not act.
- _ well past ~15 min:_ suspicious, still not conclusive. Corroborate before deciding —
  check the provider/attempt state, and your `[wandb]` run if you configured one. A retry that has
  already started will show a new attempt.

**`flash runs log` is not a live feed of worker stdout, and it is not the whole log.** The
orchestration lines stream as they happen, but the worker's own console output is snapshotted to
the artifact repo about **once an hour**, plus a final flush when the run ends. Each snapshot
uploads only the **last 64 KB** of console and overwrites the previous one, so a chatty run loses
its earlier output permanently, including setup.

Two consequences worth knowing before you read a quiet log as a broken run:

- A run shorter than the upload interval shows almost no worker output until it finishes, then
  delivers a batch at the end. A healthy short run can legitimately produce a couple of dozen
  lines that jump straight from `sft_model_load` to a late step. That is the upload cadence, not
  a resumed or skipped run.
- On a long or verbose run, early lines are simply gone. Their absence is the 64 KB window, not
  evidence the stage never ran.

For progress _while_ a run is live, use the `status` panel's heartbeat age and W&B. Use
`runs log` for the most recent console tail and a terminating traceback.

**Before the first heartbeat there is a cold start.** From submission to the worker's first
heartbeat typically takes 10-12 minutes (GPU allocation, instance boot, worker image pull, model
load). Until the first training heartbeat, `status` shows a `startup` row (`startup` in the JSON /
API) naming the stage Flash last observed, and the run log prints `starting: ...` lines with the
time since launch. That is normal progress, not a stall. When you cancel a run, the log says
`cancelled by user request at <time>` and `status` carries `cancel_reason`; the instance teardown
that follows is the cancel, not a spot preemption.

**A failed run says whose failure it was.** `status` carries `failure_class`: `infra` when the run
ended on a provider, machine, or dependent-service fault after Flash's infrastructure retries, and
`job` when the run's own code, config, or memory needs ended it. An environment whose external
service (a browser farm, a sandbox, a remote grader) stays unreachable after the environment's own
retries -- a connection error, timeout, or HTTP 408/429/5xx anywhere in the raised exception's
chain, including a `raise RuntimeError(...)` inside the handler of that error -- is an `infra`
fault: Flash resumes the run from its last checkpoint on a fresh worker. Any other exception your
environment raises stays a `job` failure.

**Exception — startup is exempt from all of the above.** While the run is warming up
(`status` shows a `warmup` row: initializing the model, vLLM, and training kernels) a long
quiet stretch at 0% GPU is the normal case, not a stall. `status` itself calls this out and
says _"setup is not billed; do not cancel"_. It can run far longer than the panel's
"typically several minutes, sometimes 15-20 min" — 40+ minutes before the first step is
something we have measured on a real run. Do not start the ~15 min clock until you have seen
step 0 advance to step 1; before that, the only thing worth watching is the `status` panel's
heartbeat age (and W&B, if configured) — not worker stdout, which lands only on the hourly snapshot
described above.

Never derive seconds-per-step from total elapsed time (early steps include one-time warmup
that can dominate a short run).

A stale heartbeat alone does not identify the failure. Check the provider/attempt state and
wait for a terminal result or a retry decision for a supported failure category. Retries work
like this:

- **Spot eviction:** Flash requeues the run and resumes it from the last checkpoint.
- **Other providers' preemptions:** terminal. Flash does not restart the job; preserve any
  published checkpoints for an explicit follow-up run.
- **Stall** (the worker goes silent): one retry on the **same** card from the last checkpoint. A
  second stall ends the run, because a hang that repeats is in the code or data, and moving to a
  bigger card only repeats it at a higher price. GPU quota or capacity refusals between the two
  attempts don't reset this.
- **Modal GPU quota full:** the run is requeued, not failed. Nothing was provisioned, so the
  requeue is free. An idle GPU during model loading can be normal.

### 6. Deploy & chat

```bash
flash runs checkpoint <run-id>       # deployable per-step RL checkpoints
flash models deploy <run-id>/final            # serve the trained adapter
flash models deploy <run-id>/step-N     # serve an intermediate checkpoint
flash models chat <run-id>/final -m "hello"   # chat with the deployed adapter
flash models deployments                # active serving endpoints
flash models undeploy <run-id>/final          # tear the endpoint down
flash models export --adapter-id <run-id>/final --repository <you>/<repo>  # copy adapter weights to your HF repo
```

> **`flash models deploy` returns before the revision is servable.** It returns
> `state: deploying`, and while the new revision reconciles, `flash models deployments` can
> still show `ready` for the **previous** one. An eval harness that polls for `ready` and
> starts immediately will hit an endpoint that rejects its requests with _"deployment is
> reconciling"_ — and if the harness records per-row errors but still prints an aggregate,
> you get a confident, entirely wrong number. This exact race turned a healthy checkpoint
> into an apparent catastrophic regression (mean 0.07 vs its true 0.68).
>
> Before evaluating: poll until `state == ready` **and** the reported step equals the step
> you are evaluating. After evaluating, apply the error-count check from "Don't let your own
> harness lie to you" below.

**Before exporting, confirm your HF token can write to the target repository.** A token that
is valid — and that works everywhere else — may resolve to a different account or org than
the `--repository` you pass, or may simply be read-only or a fine-grained token scoped to
other repos. Either way the export fails on permissions, or silently lands in the wrong
namespace.

Check **write access to the exact destination**, not identity. `whoami()` happily returns
the right account and org memberships for a token that cannot write anything, so it does not
establish the precondition:

```python
from huggingface_hub import HfApi

api = HfApi(token="<the same token the export will use>")

# 1. create the destination if it is missing. private=True matches what
#    `flash models export` does: it always creates the repo private first, so the
#    destination is never transiently public.
api.create_repo("<you>/<repo>", repo_type="model", exist_ok=True, private=True)

# 2. THEN actually write. Step 1 alone does not prove write access on a repo that
#    already exists (see below); a real commit does.
api.upload_file(
    path_or_fileobj=b"ok",
    path_in_repo=".flash-write-probe",
    repo_id="<you>/<repo>",
    repo_type="model",
    commit_message="write probe",
)
```

**Why the second step is not redundant.** On an existing repo, `create_repo(exist_ok=True)`
is not a write test. The server rejects the create, and `exist_ok` is precisely the flag that
swallows the rejection — by two different routes, neither of which checks whether you can
write:

- **409 (already exists):** swallowed unconditionally and returned as success. No permission
  is consulted at all.
- **403 (no write permission on the namespace):** swallowed too, then retried as
  `repo_info()` — a _read_. If the read succeeds, the call returns a repo URL and looks like
  it passed.

So a read-only or wrongly-scoped token sails through against any destination that already
exists, which is the normal case for a repo you export to more than once. Only the upload
exercises the permission the export actually needs. (Verified on the 1.2.0 floor and on
current hub — both swallow paths are present in every version Flash supports.)

Two more details that make the difference between a probe and a placebo:

- **Pass the same token the export will use.** Prefer `HF_TOKEN` in the environment or a local
  `.env` / `.env.local`; `--api-key` still wins when supplied, but exposes the token in process
  listings. Flash forwards exactly the resolved value. `huggingface_hub` does none of that; with
  no `token=` it falls back to your ambient cached login, so the probe can pass on one credential
  while the export fails on a different one. Pass the resolved token explicitly to the probe.
- **Ask for `private=True`.** The real export creates the repo private and only flips it
  public afterwards if you passed `--public`. A probe that omits this can leave a brand-new
  repo publicly visible until the export catches up, and it fails outright under an org
  policy that permits private repos but not public ones.

The probe leaves a `.flash-write-probe` file behind; delete it with
`api.delete_file(".flash-write-probe", "<you>/<repo>", repo_type="model")` once it passes, or
just let the export overwrite the repo contents around it.

`create_repo` and `upload_file` work on every `huggingface-hub` version Flash supports. There is also
`auth_check("<you>/<repo>", write=True)`, which checks write access without creating
anything — but the `write=` argument only exists in **hub ≥ 1.5.0** (Flash's floor is
1.2.0). On an older hub it raises `TypeError: ... unexpected keyword argument 'write'`,
and dropping the argument to silence that turns it back into a read-only check that a
token with no write access still passes. Verify your version before relying on it. It takes
`token=` too, and needs it for the same reason.

Do this _before_ the run finishes, not after. If several tokens are in play, identify them
by fingerprint rather than by printing them.

### Loading an exported adapter locally (transformers + peft)

Flash trains the Qwen3.5/3.6 family against the full multimodal module tree, so adapter
weights saved by the worker carry a `language_model.` infix in their tensor keys
(`base_model.model.model.language_model.layers.*`). During `flash models export`, adapters that
can be represented in the text-only namespace are normalized to
`base_model.model.model.layers.*`. When an export retains non-LM tensors, it keeps the
multimodal namespace instead. Do not infer the namespace solely from whether `flash models export`
was used: inspect the keys. For normalized keys, load with vanilla peft and
`AutoModelForCausalLM`:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-9B")  # qwen3.5 causal-lm class
model = PeftModel.from_pretrained(base, "<you>/<repo>")
```

**Before you trust any local eval, check the key namespace matches the model class you
loaded.** peft does NOT error on mismatched keys — it emits a `UserWarning` about missing
adapter keys and silently applies _nothing_, so you would benchmark the bare base model
believing it is your adapter. If the inspected keys carry the `language_model.` infix,
load the base with the multimodal class whose parameters live under that namespace instead:

```python
# infixed keys (base_model.model.model.language_model.layers.*) need the multimodal class:
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-9B")
# qwen3.5/3.8 dense models resolve to Qwen3_5ForConditionalGeneration
# qwen3.6-35b-a3b (moe) resolves to Qwen3_5MoeForConditionalGeneration
model = PeftModel.from_pretrained(base, "<you>/<repo>")
```

To check which form you have, read the safetensors key names (stdlib, no torch needed):
the JSON header of `adapter_model.safetensors` lists every tensor key. Rule of thumb:
`model.layers.*` keys pair with `AutoModelForCausalLM`; `model.language_model.layers.*`
keys pair with the `*ForConditionalGeneration` class. After loading, confirm the adapter
actually applied: outputs (or a probe metric) must differ from the bare base model.

The rest of this file is about doing the above _well_ — designing a reward that teaches,
and deciding honestly whether a run improved.

---

## The loop

Work in tight, attributable iterations. Each one is a hypothesis:

```
1. Reconstruct state — what's the best run so far, and what have you already tried?
2. Form a hypothesis — pick ONE lever and say WHY it will move the metric.
3. Change that ONE lever.
4. Validate with `flash train configs/sft.toml --dry-run`. This server-side preview checks
   config/schema, model+algorithm compatibility, LoRA rank, runtime-secret presence, warm-start
   source, serving context cap, and cost for free, with no GPU or charge. It does not import or run
   `environment.py`; dataset loading, episode shapes, reward/scorer, worker imports, model load, and
   GPU/training are first exercised on the worker after cold-start.
5. Submit — `flash train configs/sft.toml`.
6. Judge — read the metric trend AND a sample of real rollouts (see below).
7. Keep the best run; revert the change if it didn't beat the noise band. Repeat.
```

**Lever priority (highest impact first):** reward design → data / curriculum →
training knobs. The reward is the teacher; spend your effort there before touching
hyperparameters.

**One controlled change at a time.** Bundling changes makes the effect
unattributable. Never re-run a setting that already failed at a negligibly
different value.

---

## Before you trust a run — the checklist

A run is only evidence of improvement when **all** of these hold:

- [ ] The run reached `done` (confirmed via `flash runs status <run-id>`), not merely submitted.
- [ ] The SFT loss fell or the reward trend rose (GRPO `reward`) — **beyond the noise band**, not within it.
- [ ] You **probed the trained adapter on real inputs** (`flash models deploy` + `flash models chat`), including cases it should fail — not just the metrics.
- [ ] The score is real behavior, not empty/truncated/templated outputs, skipped rows, leakage, a swallowed exception, or a format-only win.
- [ ] If you track a clean success signal separately from the shaped reward (an explicit `RewardMetric`), _that_ moved too.

If any box is unchecked, the run is not done improving — keep training, don't declare success.

---

## Common Flash issues and mitigations

Most bad Flash runs fail in a small number of predictable ways. Check these before
spending another GPU run:

| Issue                                                        | Symptom                                                                                                                                                                                  | Mitigation                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Environment id is blank or stale                             | A blank id fails config validation. A stale published id can pass `flash train --dry-run` because dry-run does not import or run `environment.py`; the worker then uses old reward/data. | Run `flash env push --project <project-uuid> --name my-env .` after every environment/data edit and paste the returned id into every config you submit. **Self-hosted:** `env push` targets the managed hub, so instead commit the edit and re-point `[environment] id` at the new ref -- see "Publish the environment" above.                                                                                                  |
| Local-only env path in config                                | Config validation says there is no local path mode                                                                                                                                       | Publish first, then use the returned slug in `[environment] id`. `flash train` only runs published env ids, not local paths.                                                                                                                                                                                                                                                                                                    |
| Config knobs are in the wrong table                          | Validation rejects `[grpo]`, `[sft]`, or unknown `[train]` keys                                                                                                                          | Put `epochs`, `group_size`, `max_completion_tokens`, `temperature`, `max_context_tokens`, LoRA, and other training knobs under `[train]`.                                                                                                                                                                                                                                                                                       |
| GPU selection is not what you expected                       | The allocator may select a different fitting class as prices or capacity change | Expected: GPU classes are managed cheapest-fit and not user-selectable. Read the `allocated ...` line in `flash runs log` to see what was chosen. `train.hf_repo` remains platform-managed. |
| A run stops after an infrastructure or OOM failure           | No candidate with strictly more usable VRAM remains, even if another provider offers the same-size GPU                                                                                   | Reduce the workload footprint (context length, completion length, or LoRA rank). Flash preserves allocator order among larger candidates and never retries an equal-size shape. A managed shared-cache `no_capacity` or `poll_error` gets one cacheless same-shape retry before this rule applies. A stall is the exception: it retries once on the same shape, then stops.                                                                                    |
| Secrets are not available on the worker                      | Reward code works locally but remote logs show missing API keys or auth failures                                                                                                         | List secret names under `[environment] secrets = [...]`, export those env vars locally before submit, or put them in local `.env` / `.env.local`. Never hard-code secret values in the config.                                                                                                                                                                                                                                  |
| Scorer dependency is missing on the worker                   | Reward code works locally but every reward is `0.0` remotely; the import your scorer needs is installed in your venv, not the worker's                                                   | List the packages your scorer imports under `[environment] pip = ["pymongo>=4.6"]`. They are installed alongside Flash's own worker requirement. `flash env test` names the failing import locally before you spend a GPU on it. Entries name packages only: pip options and URLs with inline credentials are rejected, because the spec is stored and uploaded in plaintext (put the credential in `[environment] secrets`).   |
| Wrong model / thinking setting                               | Config validation fails, or chat behavior does not match the run                                                                                                                         | Config validation is authoritative for model and thinking compatibility. Thinking is a run-level choice, and `flash models chat` does not expose an override flag.                                                                                                                                                                                                                                                              |
| Thinking reward grades the wrong text                        | Rewards accidentally score hidden reasoning, or ignore reasoning you meant to inspect                                                                                                    | By default, score the answer text. In thinking mode the response object is still string-compatible, but also exposes `.completion`, `.thinking`, and `.raw` when a reward intentionally needs those fields.                                                                                                                                                                                                                     |
| All-zero or flat GRPO reward                                 | `reward` stays near 0 and outputs do not improve                                                                                                                                         | Make the reward dense: give partial credit for parse/format/execution/correctness tiers, and log a separate clean `success` metric. Do not keep rerunning an all-zero reward.                                                                                                                                                                                                                                                   |
| Reward rises but behavior is worse                           | Short, templated, malformed, or reward-hacked outputs score well                                                                                                                         | Deploy the adapter and probe real examples. Add hard validity gates before judge calls, penalize degenerate shortcuts, and judge the outcome rather than the surface string.                                                                                                                                                                                                                                                    |
| Output is truncated                                          | Correct-looking answers cut off mid-response or JSON is incomplete                                                                                                                       | Increase `max_completion_tokens` for GRPO rollouts or `max_context_tokens` for total prompt+completion context only after seeing truncation. Oversizing them by default just burns memory/cost.                                                                                                                                                                                                                             |
| Infrastructure, CUDA, OOM, vLLM, or kernel failure           | Run errors before useful metrics, often during setup/model load                                                                                                                          | Read `flash runs log <run-id>`. Flash advances a single executed-width-aware usable-VRAM floor for candidate-bound infrastructure and OOM failures, then retries only a strictly larger fitting candidate while keeping infrastructure and OOM budgets separate. Reduce `max_context_tokens`, `max_completion_tokens`, or `group_size` when no larger candidate remains.                                                        |
| Run looks stuck after disconnecting                          | Terminal stopped streaming but the job may still be alive                                                                                                                                | Ctrl-C detaches. Use `flash runs log <run-id> --follow` to reattach, `flash runs log <run-id>` for the console/error output, or `flash runs cancel <run-id>` if you intentionally want to stop it.                                                                                                                                                                                                                              |
| Two runs training the same thing                             | `flash runs list` shows a live run you thought you had killed, on top of the one you just submitted                                                                                      | Killing the `flash train` client only detaches; it never cancels. Always `flash runs list` and cancel the stale run _before_ re-submitting, and never wrap `flash train` in `timeout`.                                                                                                                                                                                                                                          |
| Wrong identity spends the money                              | Push/train lands in an org you did not expect, or a run id you know is valid comes back "unknown"                                                                                        | `FREESOLO_API_KEY` in the environment silently overrides `flash login`. Run `flash whoami` first. Run visibility is scoped to the key that created the run, so archive result baselines to disk rather than relying on `flash runs list` to find them later.                                                                                                                                                                    |
| `flash env test` passes but the run trains on the wrong data | Local validation is green; the remote run loads a different split                                                                                                                        | `flash env test` loads `environment.py` with **no** `[environment.params]`, so a params-driven split selection is not exercised. Assert the split inside your own test, or default to the split you actually train on.                                                                                                                                                                                                          |
| Final checkpoint regresses                                   | Last step is worse than an earlier checkpoint                                                                                                                                            | Run `flash runs checkpoint <run-id>`, deploy a specific step with `flash models deploy <run-id>/step-N`, and compare with held-out probes before exporting or relying on the final adapter.                                                                                                                                                                                                                                     |
| Export fails before upload                                   | CLI says no HuggingFace token                                                                                                                                                            | Set `HF_TOKEN` in your shell, `.env`, or `.env.local`, then run `flash models export`; avoid `--api-key` because argument values are visible in process listings. Exports are private unless you pass `--public`.                                                                                                                                                                                                               |
| Exported adapter is a silent no-op locally                   | peft warns about missing adapter keys and local eval matches the bare base model                                                                                                         | The adapter's key namespace does not match the loaded model class. `model.layers.*` keys pair with `AutoModelForCausalLM`; `model.language_model.layers.*` keys pair with `Qwen3_5ForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration` (via `AutoModelForImageTextToText`). See "Loading an exported adapter locally".                                                                                              |
| SFT loss improves but quality does not                       | Train loss falls while held-out behavior stalls or degrades                                                                                                                              | Keep a held-out split outside training. Deploy and score that split; if quality drops, reduce epochs or improve data instead of adding more passes.                                                                                                                                                                                                                                                                             |
| Cost surprises                                               | A quick experiment uses more GPU time than intended                                                                                                                                      | Start with `--dry-run` and `--cost`, keep `epochs` and `max_examples` small for smoke tests, and scale only after reward/data wiring is proven. Setup time is reported for observability; customer cost is based on training-loop GPU time.                                                                                                                                                                                     |

---

## Judge the run, don't just finish it

- **Judge the trend, not a single number.** The proof of training is the curve:
  loss falling (SFT) or `reward` rising over steps (GRPO). Record the base/early
  value and the final value. A flat or noisy trend with no improvement is not success.
- **Read the model's outputs, not just the metrics.** A rising reward (or falling loss)
  can come from reward-hacking or a degenerate output the metric still credits — metrics
  alone never establish that the model got better. For GRPO, `flash runs log` surfaces a
  handful of full (untruncated) sample completions at the heartbeat cadence — GRPO shows
  each completion's reward — with the first sample-bearing update
  forced through, so you can catch skipped reasoning or a parroted prompt placeholder by
  step 1-2. These are bounded diagnostics, not every rollout or a held-out
  evaluation, so still **deploy the adapter and probe it**: `flash models deploy <run-id>/final` then
  `flash models chat <run-id>/final -m "..."` on at least a few real inputs, including ones it should
  get wrong.

  ```bash
  flash runs status <run-id>            # state + accrued cost
  flash runs log <run-id>               # metric trend + worker console/error logs (+ traceback)
  flash runs log <run-id> --follow      # stream a live run until completion
  flash models deploy <run-id>/final            # serve the adapter, then `flash models chat` it to read real outputs
  ```

- **Decide with the noise band — and size it for a _difference_.** Record the eval-split
  size `N` and the metric's sampling noise, then treat a gap _inside_ the band as **no
  change** — neither improvement nor regression. A within-noise gain is not a win. But use
  the right band: `1.96·√(p(1-p)/N)` is the error bar on **one** measurement, and comparing
  two runs involves two noisy measurements, so the band for their difference is wider.

  - _Two runs evaluated separately:_ `1.96·√(2p(1-p)/N)` — a factor of √2 ≈ 1.41 wider. Using
    the single-run band here is not a rounding error: simulating two identical models at
    `N = 200, p = 0.6`, a pure-noise gap clears the single-run band **~17%** of the time
    versus ~5% for the correct one. That is one in six "improvements" being nothing at all.
  - _Both evaluated on the same rows_ (the usual case, and the better one): compare **per-row**
    and use a paired method — a paired bootstrap over rows, or McNemar on the
    one-right/other-wrong counts. Pairing cancels the shared row-difficulty noise, so it
    resolves smaller real differences than either unpaired band.

  Either way, the independent unit is the **row**, not the sample. With `k` samples per row,
  extra samples do help — they average out the model's own sampling noise — but only down to
  a floor set by how much the rows themselves differ. Simulating `N = 200` rows: going from
  `k = 1` to `k = 16` shrinks the metric's sd from `0.035` to `0.009` when every row is
  equally hard, but only from `0.035` to `0.018` once rows vary in difficulty (sd `0.25`).
  The remaining half is between-row variance, and no amount of resampling the same 200 rows
  removes it. So `k` buys you a bounded improvement; **more rows** is what actually buys
  precision. To use the `k > 1` gain rather than throwing it away, resample _rows_ (a cluster
  bootstrap: draw rows with replacement, keep each drawn row's `k` samples together) instead
  of assuming the simple `√(p(1-p)/N)` forms above.

---

## Reward design (GRPO) — your highest-impact lever

The reward defines what the model learns; its quality sets the ceiling on what GRPO
can reach. Rewards are rubric / `score_response` functions in your `environment.py`.

### Make it graded and dense — avoid the all-zero cold start

If `reward` is flat at ~0.000, every rollout in the group scored the same, the
advantage is zero, and the policy gets **no gradient**. That is a reward-design bug,
not a model to keep training. Reshape the reward to credit **ordered partial
progress** so even an untrained base model earns a small nonzero score and better
attempts score strictly higher:

```text
well-formed / parses → schema- & safety-valid → executes / runs → correct / relevant
```

Gate only the **top** tiers against gaming; keep the lower tiers dense. GRPO needs
_within-group variance_ to learn — if every rollout in a group scores identically,
there is nothing to optimize.

### Separate the shaped reward from a clean success signal

A good GRPO reward is usually **shaped** — partial credit so the model always has a
gradient to climb. But a shaped score is the wrong thing to judge _final quality_ on:
it can rise from reward-hacking while the outcome you care about stays flat. Report the
shaped value as `score`, and surface the clean pass/fail as an **explicit
`RewardMetric`** so it shows up in the run's metric breakdown — a bare `threshold` is
used for grading but is _not_ logged on its own, so it gives you nothing to judge:

```python
from freesolo.environments import RewardResult, RewardMetric


def score_response(self, example, response_text) -> RewardResult:
    score = graded_score(example, response_text)  # shaped 0-1 — what GRPO optimizes
    return RewardResult(
        score=score,
        threshold=1.0,  # success = score >= threshold
        metrics=(RewardMetric(name="success", score=float(score >= 1.0)),),  # logged: judge on this
    )
```

`score` is what GRPO optimizes (it becomes the run's `total`). In standard (single-turn)
GRPO, each `RewardMetric` is averaged across scored completions and logged by name at
the managed heartbeat cadence, which is not guaranteed to be every optimizer step. That
is how the clean success rate becomes visible. Multi-turn scoring currently reports only
the scalar reward. Use the shaped `score` to confirm the model is learning _at all_, and
judge the run on the explicit `success` metric.

When `thinking = true`, score the final answer unless you intentionally need the
reasoning trace. Flash passes a string-compatible response object to `score_response`;
`str(response_text)` is the answer text, while `response_text.completion`,
`response_text.thinking`, and `response_text.raw` are available for rewards that
explicitly inspect the separated completion, reasoning, or original raw model output.

### Relative LLM judge (RULER-style group ranking)

When quality is easy to recognize but hard to score in code (open-ended answers, agent
trajectories, writing), let Flash judge each GRPO group **together** instead of writing an
absolute judge into `score_response`. Following OpenPipe ART's
[RULER](https://art.openpipe.ai/fundamentals/ruler), one judge call sees all `group_size`
rollouts of a prompt (the shared prompt once, each rollout's tail tagged by id) and returns a
0-1 score per rollout. GRPO centres rewards within the group, so only the judge's _relative_
order and spacing matter — no calibrated scale is needed, and a cheap judge works.

```python
class MyEnv(EnvironmentSingleTurn):  # or EnvironmentMultiTurn: whole episodes are judged
    relative_judge = {
        "rubric": "Correct and complete beats partial; partial beats wrong. Penalize padding.",
        # optional — every key below has a default:
        # "model": "openai/gpt-oss-120b",   # default: FREESOLO_JUDGE_MODEL, else gpt-oss-120b
        # "judge_weight": 1.0,              # reward = score_weight * score_response
        # "score_weight": 0.0,              #        + judge_weight * judge score
        # "api_key_env": "OPENROUTER_API_KEY", "base_url": None (OpenRouter),
        # "max_attempts": 3, "timeout_s": 120, "max_concurrency": 8, "max_tokens": 8192,
    }
```

`relative_judge = True` uses RULER's default rubric; a string is a rubric. The judge goes through
the Freesolo SDK's judge client (`freesolo.utils.judge`, OpenRouter-compatible), so add
`secrets = ["OPENROUTER_API_KEY"]` under `[environment]` — a missing key fails the run at
launch, before any GPU work.

- **When to use it:** no verifiable answer, or a rule-based reward that is flat across most
  groups. Keep a deterministic `score_response` when you have one: set `score_weight` to mix
  it in (e.g. `score_weight = 1.0` with a hard validity gate), so the judge breaks ties instead
  of carrying the whole signal. `score_response` always runs, so its `RewardMetric`s (your
  `success` metric) keep logging; return a cheap `0.0` there if you have nothing to compute, and
  do not also call a paid judge from it.
- **Group size:** `4`-`8` (RULER's recommendation). `16` is allowed with a warning; one prompt
  then holds 16 rollouts, which costs more and ranks less reliably.
- **What it changes:** the run is scheduled synchronously (never APRIL), and it cannot be
  combined with `credit_assignment = "per_turn"`. `thinking_length_penalty_coef` applies
  through `score_weight`. Each finished rollout waits for its siblings — the step waits for them
  anyway — plus one judge call per group (`max_concurrency` at a time).
- **Never fails the run:** a provider error or malformed judge JSON is retried
  (`max_attempts`), then the whole group gets an equal neutral judge score (`0.5`), which adds
  zero advantage. Single-turn runs log `relative_judge.score`, `.failed` (failure rate),
  `.cache_hit` and `.latency_s` beside your own metrics; every run prints a
  `[relative-judge]` summary line (groups, calls, cache hits, failure rate, mean latency).
  A rising failure rate means the judge is giving you no signal — fix it, don't wait it out.
- **Cache:** judgments are cached on disk keyed by (judge model, rubric, rollouts), so a
  resumed run does not pay again for groups it already judged. Fresh samples rarely repeat, so
  do not expect hits otherwise.
- **Cost:** one call per group per step, i.e. `prompts_per_step` calls per step (64 by
  default), each ~`group_size x` completion length of input. Check one step's spend on your
  provider dashboard before a long run.

### Reward rules that prevent silent failure

- **Return `0.0` explicitly — never let scoring raise.** An uncaught exception in
  scoring fails the whole run. Guard every parse and lookup and return
  `RewardResult(score=0.0, error=...)` for missing evidence, a parse failure, or an
  unsafe/unsupported output.
- **Gate LLM judges behind the hard checks.** Run deterministic validity checks first
  and return `score=0.0` on any parse/schema/safety failure, so the policy can't
  reward-hack a lenient judge with malformed-but-plausible text.
- **Judge the realistic outcome, not the raw string.** Give a judge the runtime
  output, tool result, or executed-query records. For database / search / retrieval
  tasks, grade the _returned records_, not the query text — the query is only
  secondary validity evidence.
- **A small format penalty beats a hard zero for shaping.** A useful trick:
  `reward = format_coef * (correct_format - 1) + correct_answer` with `format_coef≈0.1`
  — a tiny penalty for bad formatting, full credit for a correct, well-formatted answer.
- **Anti-patterns.** Don't reward length or verbosity. Don't ship a reward that is
  always 0 or always 1 (no signal). Simpler rewards usually beat clever ones — a
  mediocre _stable_ reward beats a "perfect" reward you keep tweaking. Changing the
  reward resets progress, so keep the best checkpoint before you do.

---

## SFT conventions

Pick SFT when you already have good answers and want the model to imitate them.

- **Data quality is the ceiling.** SFT can only be as good as the answers you show it.
  A small set of high-quality examples beats a large mediocre one. Keep response format
  consistent (if you want JSON, _every_ example is JSON) and keep the prompt format the
  same as inference time.
- **Watch the loss fall — and check overfitting yourself.** Flash SFT logs **training
  loss only**; it runs no mid-training held-out eval (evaluation is deferred to the
  deploy/serving side). A falling train loss alone can be memorization, so keep an eval
  split the run never trains on, then **deploy the adapter and score it on that split**
  (`flash models deploy` + `flash models chat`). If held-out quality stalls or drops while train loss
  keeps falling, reduce `epochs` or add more data — not more passes.
- **Start `max_context_tokens` small and grow it on evidence.** Begin from the smallest
  `max_context_tokens` that plausibly fits prompt + completion, and only raise it when you see
  truncation (outputs cut off mid-thought, degraded loss). A bigger context just costs
  more.
- **Multi-turn targets train on the assistant turns only.** When `sft_completion` returns a
  full target transcript (assistant turns interleaved with the environment's tool/user
  observations), Flash supervises the assistant turns and masks the observations out of the
  loss — the model is trained to produce its own replies, not to predict the environment's.
  For every ChatML target, including a single assistant turn, control strings `<|im_start|>` and
  `<|im_end|>` are reserved in every message field the active template renders into the body,
  including text content, reasoning, and tool-call serialization. They are indistinguishable from
  structural turn delimiters after tokenization. The run logs role-aware masked rows and any
  completion-only fallback rows separately.
- **Image observations can stay in a multi-turn target.** A browser or GUI trajectory can be one
  row: the first turns in `prompt_messages` and `output = {"messages": [assistant, user(text +
  screenshot), assistant, ...]}`. Images in the target's **user** messages are model input: they
  are tokenized in conversation order exactly like prompt images and masked out of the loss, so
  only the assistant turns are supervised. Images in assistant (or tool) messages are rejected.
  The image limits (32 images, total source and decoded bytes) apply to the whole conversation.
  An image row may carry `tools` like a text row: the processor renders the same tool block, the
  same tool calls and tool results, plus the image placeholders, and the loss stays on the
  assistant turns.
  When the row exceeds `max_context_tokens`, it is trimmed to the longest prefix that ends on a
  whole assistant turn instead of being cut mid-screenshot; raise `max_context_tokens` to keep
  later turns.
- **Thinking SFT requires reasoning in every assistant target, preserved by the
  chat template.** With `thinking = true`, provide nonempty `reasoning_content` or a
  leading `<think>...</think>` span, including in assistant replies after tool results.
  Flash rejects missing reasoning and reasoning removed during formatting before training.
  Qwen3.5 strips reasoning before the last ordinary user message: split a K-turn
  conversation into K rows, each with earlier messages in `prompt_messages` and one
  assistant target in `output`. Tool continuations may remain together when every
  assistant target has reasoning and the template preserves all of it. For answer-only
  targets, set `thinking = false`. Truncation is reported separately; increase
  `max_context_tokens` when the reasoning or answer does not fit.
- **SFT is a great warm start for GRPO.** SFT first to teach the format and a competent
  baseline, then GRPO to optimize past it. Across that lineage keep the **same base
  model**. Warm-start CONTINUES one adapter in place — the next run keeps training the
  same LoRA (VL and text-only alike), so it trains and serves at the source
  adapter's rank-`r` and just has to fit the selected model's serving `max_lora_rank` (some
  serving models allow rank 128, larger serving paths cap at 64). Do **NOT** set `lora_rank`
  or `lora_alpha` for a warm-start: the source adapter's rank/alpha metadata is authoritative.
  Flash reads the rank from the source adapter and uses it for cost, GPU allocation, and
  GRPO-sleep sizing, so setting either alongside `init_from_adapter` is rejected at submit; it
  also rejects a source adapter whose rank exceeds the serving cap.
- **Any algorithm can warm-start from any other.** All nine source/target combinations are
  supported — SFT and GRPO can read adapters from SFT or GRPO runs,
  including same-algorithm continuation (`sft` → `sft` to keep training on more data, `grpo` →
  `grpo` to extend a run). The source is named the same way in every case, and the only
  cross-run requirements are the shared base model and the rank/alpha rules above.

```toml
# configs/rl.toml — warm-start GRPO from the SFT run's adapter
algorithm = "grpo"

[train]
# use the source run's permanent final checkpoint, or /step-n for a specific checkpoint
# listed by `flash runs checkpoint <run-id>`. the source may be an sft or grpo run,
# and `algorithm` above may be sft or grpo.
init_from_adapter = "<source-run-id>/final"
# do NOT set lora_rank or lora_alpha for a warm-start: the source adapter's rank and alpha
# metadata are authoritative, and setting either alongside init_from_adapter is rejected
```

SFT and GRPO accept **epoch-driven** configs (`epochs`). For GRPO,
an epoch is one pass over the retained prompt pool after `max_examples` and prompt-budget filtering;
optimizer-step counts are derived from those epochs. A positive `[train] max_steps` replaces that
derived count with an exact update horizon for every algorithm. `[train] save_at_steps`
requires a positive `max_steps` so its horizon is authoritative even when SFT packing changes the
realized batch shape. For Modal, non-empty exact save steps suppress periodic `save_every` checkpoints, and the
run fails if a requested exact save cannot be saved and published.

---

## GRPO knobs that matter

Set these in `[train]`. Each is `None` by default — the worker's tuned recipe fills
in a sensible value, so only override with a reason.

| Knob                           | Convention                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `group_size`                   | Completions sampled per prompt. GRPO accepts exactly `2`, `4`, `8`, or `16` and defaults to `8`; Flash never changes the configured value. More completions can improve the within-group comparison but multiply rollout cost.                                                                                                                                                                                    |
| `max_completion_tokens`        | Completion cap for each model turn, not the whole episode. In multi-turn runs every turn gets the full cap again, while the whole transcript (all model turns plus environment replies) must fit inside `max_context_tokens`. Size `max_context_tokens` for the whole episode, not just one turn; an undersized turn cap silently truncates good answers and poisons the reward.                                  |
| `temperature`                  | Rollout sampling temperature. Keep it near 1.0 for GRPO — too low collapses diversity (and the model can collapse within a few steps); raise it to widen exploration against uniform-reward groups.                                                                                                                                                                                                               |
| `kl_penalty_coef`              | Keeps the trained model from drifting too far from the base. Raise it to anchor against entropy collapse; lower it for more freedom to move.                                                                                                                                                                                                                                                                      |
| `thinking_length_penalty_coef` | Per-reasoning-token reward deduction — curb overthinking, but watch it doesn't push the model into terse degeneracy.                                                                                                                                                                                                                                                                                              |
| `learning_rate`                | Change it in small steps. Too high destabilizes RL and degrades output quality; if the model is collapsing, lower it.                                                                                                                                                                                                                                                                                             |
| `prompts_per_step`             | The optimizer prompt batch. It defaults to `64`. Flash preserves the authored positive integer in the job spec and admission checks and never rounds it. At execution, after `max_examples` and prompt-budget filtering, the effective value clamps to the number of retained valid prompts when fewer remain. Too small and the reward trend is pure noise.                                                      |
| `structured_outputs`           | Guided decoding for every GRPO rollout: a JSON schema (inline table or JSON string), `regex`, or `choice`. The sampler then _cannot_ emit off-format text, so the reward measures content instead of formatting. Works with `thinking = true`: the grammar is held until the `</think>` boundary (via a reasoning-aware decoding gate), so the model reasons freely first and only its answer is constrained. |
| `policy_loss`                  | The policy-gradient loss. Default `"ppo"` (PPO-clip, ratio clip 0.2 with dual clip 3.0; what every run used before this key). `"importance_sampling"`: unclipped `-(pi/pi_old) * A`. `"cispo"`: clipped, stop-gradient IS weight on `A * log pi` (upper clip 0.2, no lower clip), so clipped tokens still learn. `"gspo"`: one length-normalized sequence ratio per response, clipped at 3e-4/4e-4. `"sapo"`: a smooth sigmoid gate instead of a hard clip. `"clip_cov"` / `"kl_cov"`: exempt or KL-penalize the few highest-covariance tokens to resist entropy collapse. Anything else is rejected at submit. See "Choosing a policy loss" below. |
| `loss_agg_mode`                | How per-token losses reduce to one number. Default `"seq-mean-token-sum-norm"` (Dr. GRPO: no per-response length bias); `"gspo"` and `"sapo"` default to `"seq-mean-token-mean"` (`"sapo"` accepts only that). Also `"token-mean"` and `"seq-mean-token-sum"`.                                                                                                                                                      |

### Choosing a policy loss

Flash makes one optimizer update per rollout batch. For dense text models the update reuses the
sampler's own log-probs as `pi_old` (no recompute), so every loss sees the ratio
`pi_train / pi_sampler`: it starts near 1, and what the losses disagree on is how they treat the
tokens where trainer and sampler differ, and (under APRIL) tokens sampled by a slightly older
policy. With fp8 KV cache, fused-expert MoE models, or images, `pi_old` is recomputed instead (the
ratio is then exactly 1 at the update) and a truncated importance weight (cap 2.0) corrects for the
sampler. The loss choice never changes which of the two applies, the advantages (group-mean
centered, no std scaling), multi-turn masking, `credit_assignment`, or `kl_penalty_coef`.

Start with the default. Reach for `"cispo"` when PPO clipping discards too much signal, `"gspo"` for long responses or MoE models where token ratios are noisy, and
`"clip_cov"` / `"kl_cov"` when entropy collapses early. `actor/pg_loss` is not comparable across
losses, so compare runs by reward and held-out score, not by loss curve.

The default GRPO step is `64 * 8 = 512` completions. Every configured step must satisfy
`prompts_per_step * group_size <= 512`; admission checks the authored values, or their defaults when
omitted, before GPU lookup or allocation. The exact ceiling passes and the first value above it is
rejected. A later retained-data clamp cannot rescue an oversized authored shape. At execution only
the effective prompt count may clamp to the retained valid prompts; `group_size` is never changed.
Rollout generation, reward work, and cost multiply by the effective execution product.

For thinking models, each turn's `max_completion_tokens` is shared between `<think>` reasoning and
its final answer or action, so undersizing it can truncate the action and teach the model to stop
reasoning. In multi-turn runs, also size `max_context_tokens` for the accumulated transcript or later
turns can run out of context. GRPO's `truncation_rate` comes from verl's episode-level clipping, so a single turn hitting the cap does not raise it on its own: that turn
ends the episode early, which leaves the concatenated response short of the widened capacity verl
measures against. On multi-turn GRPO, treat a zero rate as "no episode filled its response budget",
not as "no turn was cut off", and read episode length against the environment's turn limit instead.

This metric does not detect the other way `max_context_tokens` shortens an episode. When an environment
reply would leave no room to generate, the multi-turn loop stops _before_ dispatching the next
turn. The last model turn ended normally, so nothing is counted as truncated and the episode simply
ends early. A run can therefore train on systematically shortened trajectories at
`truncation_rate = 0`. If episodes are ending sooner than the environment's turn limit, suspect the
context budget rather than the turn cap.

> **On a derived horizon, `prompts_per_step` buys optimizer steps cheaply.** `prompts_per_step`
> overrides the tuned prompts-per-step. Total generated tokens are
> `steps x prompts_per_step x group_size x max_completion_tokens`, so when the step count
> is _derived_ from the data, lowering `prompts_per_step` raises it and leaves the token bill
> roughly flat — the spend that buys 5 steps at the default batching buys ~80 at
> `prompts_per_step = 4`. A single-digit-step run is weak evidence either way: usually too few
> updates to show that a setup works, but — as the `temperature` row above notes — not too
> few to destabilize one. Read a flat result at 5 steps as "not measured yet" rather than
> "no effect," and check your batching before concluding you are under-funded. When you do
> lengthen the horizon, evaluate the checkpoints along the way rather than only the last
> one; jumping straight to ~80 steps without reading the short run trades one uninformative
> run for a longer, more expensive one.
>
> Three things break the flat-cost approximation, so treat it as a hypothesis to check, not a
> rule. **The equation counts one model turn per prompt**: in a multi-turn run every turn gets
> the full `max_completion_tokens` again, so an episode generates up to that cap times its turn
> count (bounded by `max_context_tokens`), and the real token bill is a multiple of the estimate.
> **`[train] max_steps` overrides the derived horizon**: with it set the step count is
> exactly what you asked for, lowering `prompts_per_step` does not add steps at all, and you
> simply train on fewer prompts. And per-step cost is not purely token-proportional —
> GRPO reward waves add latency per step, so multiplying steps can
> multiply that overhead into a materially larger GPU bill. Smaller batches also mean
> noisier per-step gradients. Compare concrete `--cost` estimates before and after the
> change and let those numbers, not the ratio, decide.

Multi-turn generation requests carry no per-request deadline or retry. GRPO does not
time out an individual generation or an environment call, and there is no
episode elapsed-time cutoff. A wedged generation is caught by the training stall watchdog,
which tears the run down after 25 minutes without progress. That watchdog measures whether
training is advancing rather than how long one request has taken, so a slow-but-live engine
is never killed for being slow.

> **The reward-hacking signature:** a smoothed reward rising while mean generated
> length collapses. Whenever any shortness or format pressure is active, verify the
> gate by scoring a few truncated or opener-only probe responses — they should score low.

---

## Multi-turn environments — two silent traps

### `credit_assignment = "per_turn"` is inert unless your environment emits `per_turn_rewards`

**First, check that per-turn credit is available to you at all.** It is supported on the
pure multi-turn rollout path — an `EnvironmentMultiTurn` that drives its own turn loop
(including one that declares native `tool_schemas` and executes the calls in `step_episode`). An
environment whose **callables Flash would execute** (trl-style function calling) is not supported
at all: the worker raises
`verl grpo does not support openai function-calling tool environments; this env reports
is_tool_env` and the run dies at startup. Nothing catches this earlier —
`flash train --dry-run` accepts the config, because the check depends on the environment
object, not the spec.

On the pure multi-turn path, setting `credit_assignment = "per_turn"` is only _half_ the
request. The trainer reads the
turn-level signal from `RewardResult.metadata["per_turn_rewards"]`; **when that key is
missing it silently falls back to episode-level credit.** The config validates, `flash runs
status` echoes `per_turn` back, and nothing in the CLI, the status output, or the worker log
says the setting was dropped. You get a full-price run of the default scheme wearing the
label of the one you asked for — and the natural reading of that result ("per-turn credit
doesn't help") is a wrong conclusion drawn from a setting that never applied.

Emit the list from `score_episode`, and derive the episode scalar from that same list so the
two cannot disagree:

```python
import math

# exactly one finite reward per GENERATED assistant turn - assert it here as an early
# author-side guard: downstream layers do check the length, but they react by silently
# discarding the vector and falling back to episode credit (see below), so a mismatch
# costs the per-turn signal rather than failing. this is where it surfaces loudly.
# count episode.turns, NOT episode.messages: messages starts out holding everything
# start_episode() returned, so any assistant few-shot demo in the prompt inflates the
# count. turns starts empty. it does collect your own env replies alongside the
# generated turns, so this filter is exact only while those replies are not assistant-role.
assistant_turns = sum(1 for t in episode.turns if t.role == "assistant")
assert len(turn_scores) == assistant_turns, (len(turn_scores), assistant_turns)
assert all(math.isfinite(s) for s in turn_scores)

return RewardResult(
    score=episode_score,  # unchanged episode scalar
    metadata={"per_turn_rewards": [float(s) for s in turn_scores]},
)
```

**The length is a hard contract.** The extractor validates only that the value is a
non-string iterable of floats; it never compares the count to the rollout's turns. The
layers behind it do, and both mismatch directions take the same exit: a vector that does not
match the turns cannot be aligned to tokens, so it is discarded and the rollout falls back to
episode-level credit. `scoring.py` is normally the one that catches it and warns `per-turn
rewards unavailable (received N reward(s) for M assistant turn(s))`; the verl child
(`per-turn rewards (N) do not match emitted turns (M)`) and the advantage shim sit behind it
as backstops. Nothing raises, and no turn is ever paired with another turn's reward.

That fallback is not scoped to the episode that caused it. Per-turn advantages are centred
turn by turn against the rest of the group, so one row that cannot be aligned takes its whole
group back to episode credit rather than leaving the others centred against a smaller sample.
**One short vector costs the per-turn signal for every episode that shares its example**,
which is why a mismatch is worth ruling out even though it never fails loudly.

The hard turn cap is not the exception it looks like. `state["turn"]` is incremented inside
`env_reply`, _after_ it calls `step_episode`, so on the capped turn the counter is still one
below the cap when `rollout_done` is checked — the turn gets its `step_episode` call like any
other, and one reward per `step_episode` is already the right count. Adding a compensating
reward for a call that was never missing overshoots by one, and a too-long vector lands in the
same fallback as a too-short one. Count the assistant entries in `episode.turns`, not the
number of steps you took and not the assistant messages
in `episode.messages` (those include any few-shot demo the prompt carried in). If your
`step_episode` returns assistant-role observations, they land in `episode.turns` too and inflate
this count, so tell them apart by something you control rather than by whether the turn parses.
A malformed sampled turn is still a sampled turn: score it low, but score it, or you land in the
same short-vector fallback by a different route.

**Do not verify this by the absence of a warning** — a missing key produces no output at
all. There are three distinct silent-fallback layers on this path, two of which emit
nothing. The positive marker is the one-shot log line `[rl] multi-turn per-turn
group-relative credit is active`, but `flash runs log` returns only a bounded tail window,
so a marker printed early in training scrolls out of reach and its absence proves nothing.
The reliable check is local: feed a `RewardResult` through the extractor and confirm you get
per-turn values rather than `None`.

### Scoring must not depend on state accumulated in `step_episode`

The capped turn does get its `step_episode` call, as above — but there is one turn the
environment never sees at all. A turn that hit `max_completion_tokens`, decoded empty, or
carried a replacement character is unusable, and the bridge returns **before**
`record_model_turn`, so it enters neither the transcript nor `step_episode`. An environment
that accumulates state inside `step_episode` therefore scores the position before that turn
on exactly those episodes, silently under- or over-crediting the model — and only on the
episodes that ended badly, which is a hard bias to spot in aggregate.

Make scoring a pure function of the transcript: re-derive state from the assistant turns on
every hook call. That is correct whether the episode ended by succeeding, by an env-signalled
done, by hitting the cap, or by a turn that never reached you, and it also means concurrent
rollouts sharing one environment instance cannot corrupt each other.

### `messages` already ends with the turn you are being asked to apply

Replaying the transcript is the right pattern, but it has one sharp edge worth stating
explicitly, because getting it wrong produces an environment that looks healthy in every
check you are likely to run while quietly stepping the wrong state.

In `step_episode(example, messages, assistant_response)`, the action to apply arrives in
`assistant_response`, and `messages[-1]` is **that same turn, already appended**. The worker
records the model's turn onto the transcript first, then steps the environment with the full
list. The two arguments describe one action, not two.

So a replaying environment must stop before the final message, and take the newest action
from `assistant_response`. The simplest case is an environment whose opening prompt contains
no assistant message and whose own replies never use the assistant role: every assistant
message in the transcript is then a real action, and the newest turn is the only bound you
need. Both halves matter, because Flash appends your `step_episode` replies to the same
transcript, so an assistant-role observation comes back to you looking like a move.

```python
def step_episode(self, example, messages, assistant_response):
    state = self.initial_state(example)
    # every assistant turn EXCEPT the newest: messages[-1] is assistant_response
    for message in messages[:-1]:
        if message["role"] == "assistant":
            state = self.apply(state, message["content"])
    state = self.apply(state, assistant_response)  # the newest action, exactly once
    ...
```

That version takes each turn's text as the action verbatim, which only holds if your
environment runs without `thinking` and your models emit nothing but the action. Two things
break it, and both are ordinary.

If your `start_episode` **does** seed an assistant message (a worked example, a demonstration
turn), that message is sitting in `messages` looking exactly like a move, and the loop above
would apply your own demo to the real state. The cleanest fix is to not seed one: put worked
examples in the **user** text of the prompt, where no replay loop can mistake them for actions.

Prefer the user turn over a system one. Flash carries the training contract as the system
prompt, and it yields to yours: `with_system_prompt` returns the list untouched the moment it
finds a system message that already has content, so a non-empty system turn of your own
replaces the contract rather than joining it, and the model loses its action and grading
instructions. If you do want a system turn, `start_episode` is handed the contract text as its
second argument — put it in yourself.

Do not reach for a prompt length instead. Flash may prepend that system message, so
`len(self.start_episode(...))` can come out one short of the real prefix, and the offset then
leaks the demo back in silently.

And once `thinking` is on, a turn arrives as reasoning wrapped around the action rather than
the action alone, so the text is no longer something `apply` can take as given.

Parse the transcript instead, and parse it the same way on both paths:

```python
import re

ACTION = re.compile(r"<move>(.*?)</move>", re.DOTALL)  # your own action syntax
FINAL_ACTION = re.compile(r"<move>(.*?)</move>\s*\Z", re.DOTALL)


class MyEnv(EnvironmentMultiTurn):
    # whether YOUR model's chat template pre-opens the reasoning block. this is not the
    # same as `thinking = true`: Flash derives its own flag as (thinking AND the rendered
    # prompt ends inside <think>), and does not pass it to your hook. render one prompt
    # with your model's tokenizer to check, and keep this in step with the model you run.
    PROMPT_OPENS_THINKING = True

    def _answer_of(self, content: str) -> str:
        """The committed answer, with any reasoning span removed.

        Mirrors how Flash splits a turn for grading, including the flag: the LAST </think>
        wins, text before an unclosed <think> is still an answer, and a wholly tagless turn
        is "" only when the template pre-opened the block -- there it is unfinished
        reasoning that Flash also grades as empty, so accepting an action from it would
        advance state the scorer never credited. Under a template that does NOT pre-open,
        the same turn is a genuine tagless answer and Flash grades it as one.
        """
        if "</think>" in content:
            return content.rsplit("</think>", 1)[1]
        if "<think>" in content:
            return content.split("<think>", 1)[0]
        return "" if self.PROMPT_OPENS_THINKING else content

    def _action_of(self, content: str, state) -> Move | None:
        """The action in a turn, or None if it carries none this state can use.

        Exactly one action, and it has to be the last thing said: two tags is a model
        talking itself out of a move, and a tag mid-sentence is a model still thinking.
        A tag match is not a valid move either -- `<move>bad</move>` matches, and a
        legal square may already be taken -- so validate before `apply` sees it.
        """
        answer = self._answer_of(content)
        if len(ACTION.findall(answer)) != 1:
            return None
        found = FINAL_ACTION.search(answer)
        return self.parse_move(found.group(1), state) if found else None

    def step_episode(self, example, messages, assistant_response):
        state = self.initial_state(example)
        for message in messages[:-1]:
            if message["role"] == "assistant":
                action = self._action_of(message["content"], state)
                if action is not None:  # unusable turns changed nothing then; keep it so
                    state = self.apply(state, action)
        newest = self._action_of(assistant_response, state)
        if newest is None:
            # nothing to apply. reply with the error and let the reward do the teaching
            return EnvironmentStepResult(
                done=False,
                messages=[{"role": "user", "content": "Reply with one <move>(r,c)</move>."}],
            )
        state = self.apply(state, newest)  # the newest action, exactly once
        ...
```

`parse_move` is yours: it returns the move when the payload names one this state can accept and
`None` otherwise. That covers malformed payloads, out-of-range coordinates, and moves that are
well-formed but illegal right now, which is why it takes the reconstructed `state` rather than
the payload alone. Keeping validation there rather than inside `apply` is what makes both call
sites safe at once, since a replayed turn gets the same verdict it got when it was live.

**Parse the answer, not the raw turn.** With `thinking = true` the transcript keeps the turn
exactly as the model emitted it, so a prior action reaches you as
`<think>...</think><move>...</move>`. A start-anchored pattern matches none of those and the
loop silently rebuilds nothing but the newest move. Searching the raw text is not the fix
either: a model that weighs `<move>left</move>` in its reasoning before committing to
`<move>right</move>` hands the first match to a plain search, and the wrong action is then
replayed as history on every later call.

`_answer_of` above mirrors how Flash itself splits a turn for grading: the **last** `</think>`
wins, and text before an unclosed `<think>` is still an answer, so a turn that acted and then
reopened a thought it never closed is read the same way the scorer reads it.

A turn that simply ran out of budget mid-thought never reaches you at all, which is worth
knowing before you write defenses against it. Both bridges classify a completion that hit
`max_completion_tokens` as truncated and return **before** `record_model_turn`, so it enters
neither the transcript nor `step_episode`. Its tokens are masked out of the loss and it takes no
turn span. The tagless-answer rule above therefore matters for turns the model _finished_ while
leaving a `<think>` open, not for the ones the cap cut off.

One case does stay genuinely ambiguous, and it is the reason the parser above demands a
`</think>`. When the chat template pre-opens the reasoning block, the model never emits
`<think>` itself, so a turn that never closed one carries no tag at all and reads as a plain
answer. Flash resolves this with a flag it derives from the rendered template and sets on the
adapter; that flag is not passed through to your hook, so your environment cannot see it. Do
not hardcode a guess either, because the same environment needs a different answer under a
different model.

That matters beyond the truncated case, because a turn can end this way and still reach you.
A model that emits its action and then stops on EOS or an accepted stop without ever closing
`</think>` is **not** truncated, so it passes the gate above and arrives at `step_episode`
looking like a committed action. Flash grades that same turn with
`strip_think(..., prompt_opened_thinking=True)`, which finds no `</think>` and returns an
empty answer. Apply the trailing action and your state advances on a turn the scorer just
graded as saying nothing: the board moves, the reward does not, and the episode continues from
a position the reward never credited.

Under a pre-opening template, therefore, require a visible `</think>` before you accept any
action — that is what `_answer_of` returning `""` for a tagless turn buys you. It costs you the
turn where a model skipped reasoning entirely, which under such a template cannot be told from
unfinished reasoning anyway. Prefer that trade: an unparsed turn takes the error-observation
path and the model can correct itself, while a wrongly-applied one desynchronises state from
reward for the rest of the episode.

Gate that on the template, not on `thinking`. Flash's own flag is `thinking` **and** "the
rendered prompt ends inside `<think>`" (`flash/engine/worker/train/rl/launch/inputs.py`), so under
`thinking = true` with a template that does not pre-open, a tagless `<move>...</move>` is a
valid answer that Flash grades as one — rejecting it there desynchronises state from reward in
the opposite direction. Render one prompt with your model's tokenizer to see which case you are
in, and set `PROMPT_OPENS_THINKING` to match the model you actually run.

What the parser above does instead is require the action to be the **last** thing in the turn.
That is why `FINAL_ACTION` is anchored: reasoning that was still weighing options usually runs
on past the move it names, so `Maybe <move>left</move>, or maybe` fails the anchor and counts as
no action. What survives is a turn that stopped immediately after a closing tag, which nothing
available to an environment can tell from a committed answer. Ask for the action last in your
prompt, and keep `max_completion_tokens` clear of your typical turn length so the model is not
routinely cut off mid-decision.

**Give `apply` one representation.** The replayed turns and `assistant_response` have to arrive
in the same shape. Passing the unwrapped payload for replayed turns and the raw text for the
newest one gives a single action two meanings, so the transition it produces depends on which
call is looking at it.

**Do not raise on a turn you cannot use.** A model emitting junk is ordinary, especially early
in GRPO exploration, and it is the reward's job to teach otherwise. Nothing between your hook
and the trainer catches the exception: `env_reply` calls `step_episode` without a guard, so a
`ValueError` from your parser, your validator, or your transition leaves the multi-turn bridge
and can take the run down over one malformed sample. Return an error observation, or end the
episode with a low score, but let the episode reach the reward. That covers more than a missing
tag: an action that parses but names something illegal has to land in the same branch, which is
why validation belongs before `apply` rather than inside it.

The same shape covers a seeded assistant demo: an unparsable turn is skipped on replay, which is
exactly right, because a demo written in prose changed nothing when it was "played" either. That
still leaves a demo written in your own action syntax indistinguishable from a move, so keep
demos in prose or a visibly different form.

Either shape rebuilds state from the actions alone, which is right when your observations are a
deterministic function of them. If an observation carries information the actions do not (a
sampled outcome, a tool result, anything external), replay it too, matching it the way you
match actions rather than branching on role alone: the user-role messages include the entire
opening prompt from `start_episode`, and a loop that treats every user message as an
observation will try to fold your task description into the state.

**`apply` must be pure.** Replay calls it once per earlier action on **every** step, so anything
it does to the outside world happens again on each turn: an HTTP call is re-issued, a charge is
re-charged, a file is rewritten. That is not the double-application bug below, it is the cost of
reconstructing state from a transcript, and it does not go away by getting the bounds right.
Keep `apply` a pure reducer over recorded actions and replay the recorded results alongside
them. When a turn genuinely has to touch a real service, do that once for the newest action
only, outside the replay loop, and make the call idempotent (an idempotency key, a
conditional write) so a retried episode cannot double it.

Replaying all of `messages` and then applying `assistant_response` again applies the **newest**
action twice on every call. Earlier actions still appear once; it is the turn you were handed
that gets duplicated. What that does to your state depends on the transition:

- **Self-inverse** (a toggle, a parity or XOR update): the two applications cancel, so the
  state `step_episode` works from is one action behind the transcript. The action does land on
  the next call, where it is no longer the newest, so the episode advances but always trails by
  one, and a terminal condition checked at the moment it should first hold is missed. A
  `score_episode` that replays the finished transcript applies each action once and is not
  itself off by one; what reaches the reward is the damage `step_episode` already did, an
  episode that ran past the turn it should have ended on.
- **Idempotent** (a set insert, an overwrite-with-the-same-value): the duplicate is absorbed
  and the state is correct. This one is genuinely harmless.
- **Anything else** (a counter, an append, a charge, a move that composes): the newest action
  is over-applied, and the state runs ahead of the transcript.

None of these raise. The self-inverse case is the one that bites hardest, because "off by one
action, forever" reads as a model that never solves the task rather than as a broken
environment: on a Lights Out board, where each press is its own inverse over GF(2), gold
trajectories ran the full turn cap and scored 0.60-0.65 instead of 1.0.

The usual checks do not catch this. `flash env test` does not require a gold trajectory to
terminate or to score well; it checks that your hooks run to completion and returns finite
rewards. Its blocking reward gate is narrow by design: it fires only for GRPO, and only when
every **eligible** replayed gold episode scores exactly zero, and then, probing the first of
those episodes, no per-turn signal separates it and a deliberately wrong answer scores at least
as well. A single eligible gold episode collecting partial credit stops the gate before it ever
reaches that comparison, so `overall: PASS` is expected here rather than surprising.

Eligible is narrower than it sounds, and it cuts both ways. Two kinds of episode are left out
of the gate's totals: a gold answer written in `<think>` markup, which this command replays
verbatim and cannot grade the way a thinking run would, and a multi-turn replay whose reference
turns run out before the rollout does, which is then part reference and part junk. Their rewards
are still printed and still warned about. So an excluded episode scoring well does not save you
from the gate, and if every zero-scoring reference happens to be excluded the gate has nothing
left to judge and does not fire at all.
Your own tests can miss it from the other side: one that calls `step_episode` directly with
`messages[:-1]` is exercising a call shape the trainer never produces.

So check the turn count, not just the verdict. A gold trajectory should terminate in about the
number of turns the task needs, and one that always runs to the cap on a task with a short
known solution is the symptom worth chasing; a `PASS` beside it does not make it less wrong.
Drive that check through the real rollout path (`flash env test`, or the loader plus the
adapter hooks) rather than by calling `step_episode` yourself, so the convention under test is
the one training uses.

**Measure efficiency against each example's own optimum, not the turn budget.** A reward
like `1 - turns_taken / max_turns` makes perfect play unreachable: an example whose best
solution needs 5 turns caps at `1 - 5/12 = 0.58` even when played perfectly, so "perfect
across the dataset" is undefined and your gold trajectories never score 1.0. Use
`minimal_steps / turns_used` instead — a minimal solve scores exactly 1.0 and detours
degrade smoothly.

**Gate that ratio on success and clamp it.** Applied unconditionally it is an active
hazard, not just imprecise: an episode that gives up after one turn still collects
`minimal_steps / 1`, so on a five-step example quitting immediately scores **5.0** —
strictly better than solving it. GRPO optimises exactly that, and you get a run that
learns to terminate. Score failures at zero, divide only after a solve, and bound the
result to your reward range:

```python
reward = min(1.0, minimal_steps / turns_used) if solved else 0.0
```

Assert both ends in a local test: a gold trajectory scores 1.0, and a one-turn give-up
scores 0.0.

---

## Curriculum — start easy, scale up

Starting too hard produces zero learning signal; the model never succeeds, the reward
stays at 0, and there is nothing to climb. Start where the base model can _partially_
succeed, then raise difficulty as it improves. The "Goldilocks zone" — where most
rollouts score somewhere between all-fail and all-pass — is where GRPO has the most
signal.

- If nearly every prompt is solved (most groups score ~1.0): **increase difficulty** —
  harder prompts, tighter format/reward, more epochs, or more data.
- If nearly nothing is solved (most groups score ~0.0): **decrease difficulty** —
  easier or few-shot prompts, a more lenient (denser) reward, or warm-start with SFT.
- In between: good signal — keep iterating at this difficulty.

---

## Diagnose before you re-run

When the reward stalls, a chunk of outputs fail, or the checkpoint underperforms,
don't treat failures as one bucket. Read a sample of the **actual failing
generations** (raw outputs, not just scores), classify the dominant mode, and apply a
targeted fix rather than leaning on the reward gate to slowly select against it. Then
**re-measure that mode** to confirm it dropped.

| Failure mode                                        | What you see                                                                             | Targeted fix                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Repetition / looping collapse                       | the same phrase repeats until truncation                                                 | repetition or length penalty. Then split the cause before touching `temperature`: if loops appear from the start and the outputs are incoherent, sampling is too hot — lower it. If they _emerge_ over steps while the loss looks fine, this is entropy collapse, and lowering `temperature` sharpens the dominant tokens further and strips the within-group diversity GRPO needs. Fix that one with fewer steps / an earlier checkpoint, a lower `lora_rank`, or a KL anchor — not with colder sampling. |
| Overthinking / verbose reasoning                    | reasoning eats the whole token budget                                                    | `thinking_length_penalty_coef`; tighten the prompt with a _hard, specific_ budget ("reason in at most N sentences, then act") — a vague "be brief" can backfire on a thinking model and lengthen the tail                                                                                                                                                                                                                                                                                                                                |
| Completion truncation                               | answers cut off mid-thought                                                              | raise `max_completion_tokens` / `max_context_tokens`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Unparsed / over-escaped output                      | reward can't read the answer                                                             | robust parser; return `0.0` on parse fail; format gate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Wrapper / markdown around structured output         | prose around the JSON/answer                                                             | a format gate; `stop_sequences`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Uniform-reward groups                               | every rollout in a group scores the same → no gradient                                   | shape the reward for partial credit; raise `temperature`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Too-hard prompts                                    | the base never succeeds, reward stays at 0                                               | curriculum / easier prompts; warm-start with SFT                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Judge-rewarded degenerate output                    | short, templated answers a judge still rates well                                        | a minimum-substance zero-gate ahead of the judge                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

---

## When a run stalls

A plateau is not automatically a capability ceiling. Before you call it one:

1. **Probe with best-of-N.** Run a best-of-N / pass@k probe at a coverage temperature
   (well above greedy) on a less-fitted checkpoint.
2. **Read the result.** High best-of-N but a collapsed greedy output and low sample
   diversity is **entropy collapse**, not a ceiling — and it's fixable: anchor harder
   with `kl_penalty_coef`, lower the `learning_rate`, or widen exploration. Only if the
   probe shows no headroom is it a genuine ceiling.
3. **Change a different lever.** If there's real headroom, try a _different_ lever from
   the one that just failed — a different knob, reward shape, or data family — one
   controlled change at a time.

Actively research established GRPO/SFT techniques (exploration / entropy control, KL
scheduling, reward shaping, curriculum / difficulty filtering, rejection-sampling SFT
on high-reward rollouts) rather than guessing — and count a technique as helpful only
on a beyond-noise improvement.

---

## Scale the evidence

- **A smoke test is not proof.** A single-digit derived step count, a tiny dataset, or a handful
  of rollouts only validates the wiring. Scale `epochs`, the dataset size,
  and `group_size` to the model and the data you actually have before you trust a
  result. Don't cite budget alone as the reason for an underpowered run.
- **Use the data you have.** Deliberately assign every usable row to training or to a
  held-out eval split; if a planned holdout is so small that one example swings the
  metric by several points, enlarge it during split design rather than gating on noise.

---

## Don't let your own harness lie to you

Every item here produced a confident, _wrong_ conclusion that survived until someone went
looking. None were Flash defects — they are analysis bugs, and they are the most expensive
kind because the run itself looks fine.

- **Never join eval results to your dataset by index.** If the harness _samples_ rows
  (`random.sample`, a shuffled loader) the output order is neither a prefix nor file order.
  Zipping `results[i]` to `dataset` line `i` mismatched **78 of 150** rows and produced a
  detailed, entirely wrong root-cause analysis of where the model was failing. Carry an
  explicit row id through scoring and join on it.
- **Check the error count before you read any aggregate.** A harness that records per-row
  errors and still averages over what is left will happily print a number computed from a
  handful of rows. Discard a result file with a non-trivial error count instead of
  interpreting it.
- **Served evals are not reproducible even at temperature 0.** Re-evaluating the same
  checkpoint yields a small spread, so a "best checkpoint" chosen on a gap narrower than
  that spread is choosing noise. Establish the spread by evaluating one checkpoint two or
  three times, then require a gap larger than it. Write each result to a distinct path —
  two jobs writing the same output file silently overwrite each other.
- **Sanity-check a metric against its neighbours.** A metrics dict reading `accuracy: 0.0`
  next to `mean_shaped_score: 0.979` is worth stopping on — but it is not proof of a bug.
  If success requires the shaped score to _reach_ 1.0, then a run of consistent near misses
  produces exactly that pair, and it is real evidence (of near misses, or of reward hacking
  that farms partial credit without solving). Resolve it before acting: check a couple of
  rows individually and see whether the per-row pass/fail agrees with the per-row shaped
  score. Only a row that is marked failed while its own shaped score clears the success
  threshold proves the reader is broken. One common cause of a genuinely broken read here:
  `RewardMetric` carries its number in `.score`, while `.value` is a separate optional field
  that is often `None` — pulling `.value` yields zeros for every row.
- **Verify the split you evaluate is the split you think.** Confirm gold answers score
  1.0 through your own scorer before trusting any number derived from it, and re-check for
  overlap between train and eval rows.
- **Re-grade stored completions instead of resampling** when you fix a parser or scorer.
  That keeps old and new numbers apples-to-apples; resampling confounds the parser change
  with sampling noise. Archive the pre-fix results rather than overwriting them.
- **A judge that is itself a reasoning model breaks naive parsing.** Its `<think>` block can
  consume the token budget and truncate the verdict, and it often floats a candidate score
  mid-reasoning before settling on a different one — so a regex taking the _first_ match
  reads a discarded intermediate as the verdict and mis-grades silently. Strip the reasoning
  block, search the post-reasoning answer, take the **last** match, and give the judge
  enough tokens to finish.
- **State the noise band before you compare.** With a small eval split, differences of a few
  points are not distinguishable from noise; see the noise-band formula above, and treat an
  in-band difference as _no change_ rather than a weak win.

---

## Treat crashes as infra, not model size

> A CUDA / OOM / vLLM / kernel / infrastructure error is an **infrastructure** problem, not a
> sign the model is too big. Lower `max_context_tokens`, `max_completion_tokens`, or `group_size` to shrink
> the run's footprint and let the allocator retry onto the next fitting GPU class — do
> **not** switch to a smaller model to make a crash disappear. That silently destroys
> quality.

---

## Multi-GPU training

Flash auto-sizes every run to the cheapest geometry-safe shape that can hold it; fitting shapes
compete on dollars per optimizer step, so there is no multi-GPU setting. The fit test is per
algorithm: GRPO can need a wider combination than SFT because rollout memory raises the whole-run
floor.

To see what a submit actually chose, read the `allocated 2x <class> on <provider> at $N/hr` line at
the top of `flash runs log`: the runner writes it when it places the run, so it is there before a
worker exists and stays there for the life of the run. A single card is spelled without the `Nx`
prefix.

Do **not** read the allocated count off `spec.gpu.count` in `flash runs status`: an auto-sized
public spec retains a digest-stable integer placeholder rather than the selected shape.
`gpu_status.device_count` is a genuine worker-side observation, but it is not a reliable place to
look either: the mid-run heartbeats (`sft_train`, `rl_step`) collect diagnostics without torch, and
each heartbeat _replaces_ `gpu_status` wholesale, so the field is usually absent while a run is live
and reappears only on the terminal heartbeat.

GRPO and SFT shard across the selected count with no backend key to set, and both shard
by **data**: one rank per card, with each rank holding whole sequences. Sequence parallelism is not
used, because it is wrong for the catalog's GatedDeltaNet models, whose linear attention and causal
conv carry state along the sequence and so cannot be split mid-sequence across cards. Weights,
gradients and optimizer state still shard across every card, so multi-card capacity is unchanged.

How the batch reaches those ranks differs. GRPO bounds work by tokens, so the scheduler
balances the same global batch across the ranks and any card count is usable. SFT splits a fixed
batch instead, which gives it two things to watch, and the card count has to divide **both** or some
cards go
unused: `[train] batch_size`, because a batch verl cannot split evenly would starve a rank, and the
number of rows the profile retains, because verl's sampler drops the remainder from every epoch
rather than padding it. The worker trains on the largest number of cards that divides both and
prints `[sft][warn] training on N of M allocated cards` when that is fewer than you allocated.

The unused cards are still billed, so if you see that line, act on the input the warning names:
raise `batch_size` to a multiple of the card count, or use a dataset row count that divides it.
Raising `batch_size` only helps when the rows already divide the card count — batch 8 on 4 cards
uses all four at 12 retained rows, but only two at 10.

---

## Command reference

```bash
flash whoami                          # confirm which identity/org you are about to spend money as
flash env setup                       # scaffold environment.py, dataset/, configs/, this file
flash env test .                      # load + run the environment locally, before any GPU spend
flash env push --project <project-uuid> --name my-env .        # publish the environment; paste the returned id into [environment]
flash env pull your-org/your-project/my-env        # download a published environment into the current folder
flash env delete --project <project-uuid> your-org/your-project/my-env -y   # delete a published environment
# ^ push/pull/delete act on Freesolo's managed hub. On a self-hosted plane they do not apply:
#   your environment lives in your own git repo, named directly by [environment] id.
flash train configs/sft.toml --dry-run # validate the config on the server (no GPU, no charge)
flash train configs/sft.toml --cost    # pre-flight USD estimate, then exit
flash train configs/sft.toml           # submit and follow logs (Ctrl-C detaches; --background to skip following)
flash runs status <run-id>                 # state + accrued cost
flash runs log <run-id>                    # reward/loss trend + worker console/error logs
flash runs log <run-id> --follow           # stream a live run to completion
flash runs list                       # list your runs and their state/cost
flash runs cancel <run-id>                 # stop a live run
flash runs checkpoint <run-id>            # list deployable RL checkpoints
flash models deploy <run-id>/final                 # serve the trained adapter
flash models deploy <run-id>/step-N          # serve a specific RL checkpoint
flash models chat <run-id>/final -m "probe"        # stream a reply from the deployed adapter
flash models deployments                     # list active serving deployments
flash models undeploy <run-id>/final               # tear down an active deployment
flash models export --adapter-id <run-id>/final --repository <you>/<repo>  # export final adapter
flash models export --adapter-id <run-id>/step-N --repository <you>/<repo>  # export a checkpoint
```

See the full reference at https://docs.freesolo.co.

LoRA+ and entropy-quantile filtering have been removed, including their stored configuration
fields and resume support. Configs and stored job payloads containing either removed field are
rejected as unknown settings; no legacy optimizer or loss shim is installed.

### Spot recovery checkpoints

With `[gpu] provider = "spot"` (or `spot = true`), Flash uses Nebius Spot and manages recovery checkpoints automatically.
A greedy scheduler uses the latest step duration, targeting at most 10 minutes of
unsaved training: 5-minute steps save every 2 steps; 1-minute steps every 10.
The first and final completed steps also save. Steps lasting 10 minutes or longer save after every step. Slow steps or uploads can exceed
the recovery target. Omit `train.save_every`. Set `spot = false` for regular training.
An optional `train.save_at_steps` schedule adds model exports to those automatic
saves; it cannot disable them. After preemption, the replacement Nebius Spot VM
resumes the latest fully uploaded trainer checkpoint. An interrupted upload is
not a valid resume point.

### Lambda Cloud on-demand

Self-hosted planes only: Lambda needs the plane's own Lambda credentials, and managed Flash has
none, so it refuses `provider = "lambda"` and names the providers it does have.
With `[gpu] provider = "lambda"`, Flash rents a Lambda Cloud on-demand VM (A10, A100 SXM 40GB,
H100 or B200; Lambda sells no H200) at Lambda's live list price, picking the cheapest instance
type that fits and currently has capacity. It cannot be combined with `spot = true`, and
unpinned runs never use Lambda. When Lambda has no capacity the run stays
queued until it does or the run deadline passes. `max_count` still bounds the card count.
