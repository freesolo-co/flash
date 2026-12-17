# Nebius spot GPU serving

> **Status (2026-12-17): implemented and tested live on Nebius (see "Live test" below); off by
> default (`FLASH_VM_NEBIUS_SPOT=off`), not yet switched on anywhere.** Design revision 2, after review:
> on-demand pools only (reserved 9B Base slots untouched), share the training Nebius projects,
> $2.00/h cap, H100 and H200, and streams cut by a preemption are **resumed** on another
> worker, not failed.

## Live test (2026-12-17, `scripts/live_nebius_serving.py`, run in the Flash container)

| Check | Result |
|---|---|
| Spot GPUs ≤ $2.00 right now | only **H100 in eu-north1 ($1.767)**. us-central1 has no Spot H100 (H200 $2.062), other H200s $2.10–2.50, so the US-first order finds nothing today |
| Launch (fleet code, real CLI) | placed on `second/eu-north1`, skipped sites without an offer, created in 63–70 s, bid $2.00 |
| Network | default Nebius security group accepts the router's TLS on :8443; nothing to configure |
| Boot to serving | cold (no cache filesystem) **14.1–14.3 min**; restart of a stopped VM (weights on its disk) **3.1–4 min** |
| Serving (Azure → eu-north1) | 32-token generate 0.62 s; stream TTFT 0.26 s, 203 tok/s |
| Preemption seen | a real `Preempt Instance` 29 min after create (price unchanged, under the bid) |
| Drain | SIGTERM reaches the worker 4–5 s after `stop`/`delete` (`/health` `draining`); a stream that finishes within the grace completes on the draining worker |
| Resume (real router, 2 workers) | 3 runs: migrated after ~5,600 tokens, continued on the other worker, client saw **no error**, largest pause **0.9–1.0 s**, all 12,000 tokens, usage prompt 38 / completion 12,000, final text = streamed text, counted 1…2191 with **no break** across the seam |
| Fleet lifecycle | launch → inspect `active` → serve → stop → `preempted` logged, inspect `terminated` → reap deleted the VM |
| Bug found live | the price API returns currency `"usd"`; the fleet dropped every price (fixed, with a test) |

Not exercised live: a worker vanishing with no SIGTERM at all (Nebius `stop` and `delete` both
drain first); the router path for it (resume from the tokens received) is covered by unit tests.

## Why

| | $/GPU-hour | Can vanish |
|---|---|---|
| Nebius preemptible H100 (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`) | catalog $1.26, live varies | yes, 60 s notice |
| Nebius preemptible H200 (`gpu-h200-sxm`) | catalog $2.06, live varies | yes, 60 s notice |
| Lambda on-demand H100 / H200 | $3.79–4.89 (H100) | no |
| Modal | per second, highest | no (cold starts) |

Every on-demand serving pool (every model, except 9B Base while its reserved slots hold it
`exclusive`) launches Lambda on-demand workers today. Spot at ≤ $2.00 halves or better that
cost whenever Nebius has capacity.

**Out of scope:** the reserved 9B Base Lambda slots (`vm/reserved.py`) stay exactly as they are.

## What exists today

- **Serving host** (cpu-services, `flash/serving/vm/`): `VmEnginePool` has one `LambdaPool` per
  model, `SharedCapacity` (`lambda_cloud/pool_capacity.py`) sizes it, `Fleet`
  (`lambda_cloud/fleet.py`) launches it, and the Modal GPU engines are the fallback.
- **Provider-neutral parts** (reused as is): `LambdaPool`, `SharedCapacity`, `WorkerTransport`
  (HTTPS on public IP :8443, pinned self-signed cert, bearer token, generation leases), the worker
  (`lambda_cloud/worker.py`, same engine code as the Modal engines), the SQLite ledger, and the
  digest-pinned runtime image `freesolo-flash-serve`.
- **Lambda-specific parts** (need a Nebius twin): `Fleet`, `config.select_region`, and two lines
  of `bootstrap.user_data` (wait for the `/data/hosting-cache` Lambda filesystem; `docker run`
  flags).
- **Nebius training provider** (`flash/providers/nebius/`), reusable without change: the pinned
  `nebius` CLI per account profile (`client.py`), platforms and presets (`pricing.py`), live and
  7-day spot prices (`prices.py`, `market.py`), the find-or-create pricing policy
  (`api.pricing_policy`), live per-project preemptible counting (`capacity.py`), and STOPPED-VM
  deletion (`api.stopped_preemptible`, `request_delete`). The rest is tied to a training run (run
  id, attempt, deadline, write-once claim blob, `shutdown -h`, `flash-owner=flash-training`).
- **Mid-stream failure today:** a worker failure before any output is retried once on another
  replica. After output it is a client-visible error (`transport.py` clears `retryable` after the
  first event), and a generation is never moved to another provider (`provider_selection.py`).

## Quotas (read 2026-12-16 from `nebius quotas quota-allowance list`)

The same four Flash accounts as training. Spot VMs (`compute.instance.preemptible.count`) are
8–16 per region per account and are **shared with training**: `capacity.preemptible_in_use`
counts every preemptible VM in a project, whoever owns it (main eu-north1 was at 13/16 when read).
Public IPv4 (`vpc.ipv4-address.public.count`) is 3 by default, but 10 sites already have more and
almost none in use:

| Account (profile) | Regions with ≥ 10 public IPv4 |
|---|---|
| main (`flash`) | eu-north1 (15) |
| second (`flash-2`) | eu-north1, eu-south1, uk-south2, us-central1 |
| third (`flash-3`) | eu-north1, eu-south1, eu-west1, uk-south2, us-central1 |
| fourth (`flash-4`) | none (3 everywhere) |

The serving host is in Azure East US, so **us-central1** (second, third) is the first choice.
EU sites add about 90 ms to each round trip: about 100 ms more time-to-first-token over a
kept-alive connection, and no effect on token rate once streaming.

## Design

### 1. Shape: a second fleet behind the same pool

Each `LambdaPool` replica gets a **provider** (`lambda` | `nebius`). The pool launches through a
`FleetChooser` that tries Nebius first and Lambda on `NoCapacityError`. Routing, leases,
heartbeats, idle retirement, `SharedCapacity` and Modal fallback do not change, because a ready
replica is a ready replica.

- **Launch order:** Nebius spot (H100 or H200, whichever the model allows and is cheaper, ≤
  $2.00) → Lambda on-demand → Modal as today.
- **Retire order:** among idle replicas above the floor, retire Lambda before Nebius.
- **Rebalance:** while a pool holds a Lambda replica and Nebius has a site, launch one spot
  replica as a surge (`HANDOFF_SURGE` already allows +1). When it is ready, drain and retire one
  Lambda replica. At most one rebalance in flight per model.
- **9B Base:** while `FLASH_VM_RESERVED_H100=serve` makes its pool `exclusive`, nothing is
  launched for it, so spot does not touch it. If reserved is `off`, 9B Base is an ordinary
  on-demand pool and gets spot like every other model.

### 2. `flash/serving/nebius_cloud/` (new)

| File | Content |
|---|---|
| `fleet.py` | `NebiusFleet`, the same surface host, pool and capacity use: `launch`, `inspect`, `heartbeat`, `release`, `reap`, `allocated_count`, `ready_count`, `environment`, `ledger`. Same ledger table (`leases`); the record gains `provider`, `site`, `gpu`, `bid_usd`. |
| `config.py` | Serving sites (§5), GPU placements per model, cap. |
| `bootstrap.py` | Thin wrapper over `lambda_cloud.bootstrap.user_data`: Nebius mount step and docker flags (§4). |

**Naming and ownership:** name `flash-{env}-{owner32hex}` (as Lambda), labels
`flash-owner=flash-serving`, `flash-environment`, `flash-replica=<owner>`. Training's ownership
check (`flash-owner=flash-training`) never matches, so training sweeps never touch serving VMs,
and the serving reaper only touches `flash-serving` VMs of its own environment.

**Launch:**
1. Ledger-first, at most once per owner, exactly as `Fleet.launch`.
2. Candidates: every (site, GPU) with the GPU allowed for the model (its resolved Lambda
   placements, `lambda_cloud.config.placements`, ∩ {H100, H200}; an empty `lambda_gpus` policy
   means the qualified defaults, not none), a live price ≤ `FLASH_VM_NEBIUS_MAX_USD` ($2.00), a free public
   IP, and preemptible headroom: `in_use + 1 ≤ preemptible_vm_limit − training_reserve` and the
   site's serving VMs below `serving_vm_limit`. Cheapest first, then site order (US first). With
   none, raise `NoCapacityError` and the chooser takes Lambda. At $2.00, H200 is used only when
   its live price drops under the cap.
3. Bid `min(market.bid(...), $2.00)`, then find-or-create the pricing policy. A VM whose market
   rises above its bid is stopped by Nebius, which is the same path as a preemption (§3).
4. `nebius compute instance create`: preset `1gpu-16vcpu-200gb`, the site's existing
   `image_id`/`subnet_id`, `public_ip_address: {}`, the site's serving cache filesystem if
   configured (§4), `preemptible.on_preemption: STOP`, `recovery_policy: FAIL`, and cloud-init (§4).
5. A quota or stock refusal skips that (site, GPU) for 10 minutes and tries the next candidate.
   An ambiguous create keeps the record for reconciliation (as Lambda).

**Inspect:** RUNNING → active with its public IP; settled STOPPED, ERROR or DELETING →
`terminated`, so `_wait_ready` and the heartbeat raise and the replica ends. **Release:** delete,
verified by `reap`. **Reap** (every 60 s, as today): lapsed leases, plus every `flash-serving` VM of
this environment that is STOPPED (preempted: deleted immediately, since stopped VMs still hold
preemptible quota and their public IP) or has no record.

**Locking:** the host's single `fleet_call` lock serializes every launch and release, and a
Nebius create takes up to 300 s. The lock becomes per fleet; Lambda keeps its own pacing. CLI calls
run in `asyncio.to_thread`.

**Training stays first:** `training_reserve` (default 2 per site) keeps headroom that serving never
takes, and `serving_vm_limit` (default 4 per site) bounds serving. Training's own placement counts
serving VMs as used slots (it already counts every preemptible VM), so it simply sees fewer slots.

### 3. Preemption and resume

Nebius sends SIGTERM to a preemptible VM about 60 s before it stops it (`stop` and `delete` do
the same; measured: the worker sees it 4–5 s after the API call). Goal: **no client-visible
error** for a preempted generation.

**Worker (`lambda_cloud/worker.py`), on SIGTERM:**
- `draining`: `/health` reports it, and `/lease` refuses a new generation with a retryable 503
  `draining`, while leases of running generations keep renewing. The container runs with
  `--stop-timeout 55` and dockerd with `shutdown-timeout` 55, so nothing is killed mid-drain.
- Generations that finish within `DRAIN_GRACE_SECONDS` (20 s) finish normally.
- After 20 s the engine hands each remaining stream back with `{"type": "migrate"}`. It does this
  **between native output batches only** (`migrate_check`) and never once a choice has finished,
  so a completed batch and its terminal events are always delivered. Buffered `/generate` calls
  are refused with a retryable 503 `migrate`.

**Router (`vm/host.py`, `vm/resume.py`):**
- A refused lease or a migrated stream takes the replica out of routing at once
  (`mark_draining`), and a `draining` health does the same at the next heartbeat. The pool then
  treats it as gone and launches a replacement.
- `StreamProgress` keeps the completion token ids of every `delta` **and** `usage_progress`
  event (a tool call being parsed sends its tokens as `usage_progress`), plus the visible text.
  On `migrate`, **or on any failure after output started** (a dropped connection, or a stream
  ending without `final`), it resumes:
  - on another replica of the pool, waiting up to `RESUME_WAIT_SECONDS` (60 s). When the pool
    has no other replica, a Modal engine takes it (the same engine code), except for an
    `exclusive` (reserved) pool, which never falls back to Modal;
  - with the same generation id and the original payload plus
    `resume: {"token_ids": [...], "text": "..."}`, feeding the new events into the same client
    stream. The resumed engine's second `ready` is dropped;
  - at most `MAX_STREAM_RESUMES` (2) times. Then, or when the target refuses the resume, the
    client gets the original failure, as before.
- Usage stays that of one request: prompt tokens once, completion tokens = all tokens. The
  original engine's prompt-cache counts and first-token and queue timings are kept on every
  resumed event, and inference time continues from where it was.
- A failure before any output is retried once on another replica, as before.

**Engine (`src/engine/generation.py`), `resume`:**
- The prompt becomes the rendered prompt token ids + the resumed token ids, and `max_tokens` is
  reduced by their count. Usage subtracts them from the prompt again (`prompt_offset`).
- The tool-call parser and the reasoning-token counter are fed the resumed tokens first. Text the
  earlier worker generated but had not released yet (partial UTF-8) is emitted first, so the
  client's text is complete.
- **Refused (the client gets the original failure):** structured outputs and forced tool choice
  (the grammar would restart), frequency or presence penalties (vLLM applies them to output
  tokens only), image prompts, `n > 1`, no tokens left, and a resume point that may
  sit inside a stop sequence (the generated text ends with a proper prefix of a stop string: vLLM
  matches stops only against its own output).
- Seeded sampling: the continuation is a valid sample, not bit-identical to an uninterrupted run.

### 4. Worker boot on Nebius

Same cloud-init as Lambda (identity, `worker.env`, GitHub tarball at the deployment SHA, pinned
`freesolo-flash-serve` image, `uv.lock` check, `python -m flash.serving.lambda_cloud.worker`),
except:

- **Cache mount:** per serving site, an optional shared filesystem `flash-serving-cache-{env}` is
  attached with mount tag `flash-serving-cache` and mounted over virtiofs at `/data/hosting-cache`
  (the same path as Lambda). It holds HF weights plus vLLM and FlashInfer compile caches, so boots
  after the first skip the download and compile. Without it, the path is a directory on the
  279 GiB boot disk: slower cold start, still correct.
- **Docker:** `--stop-timeout 55` (§3). The site's host image already has Docker and the NVIDIA
  toolkit (training boots the same `image_id`). H200 needs nothing extra.
- The worker never receives cloud credentials (no Nebius profile, no Lambda key).

### 5. Networking, credentials, config

- **Public IP + inbound:** each serving VM has a public IPv4 (counted live against
  `vpc.ipv4-address.public.count`). Only sites with ≥ 10 are configured (table above). A
  security group on the serving VMs allows TCP 8443 **only from cpu-services (13.82.139.55)**,
  tighter than Lambda's 0.0.0.0/0 firewall rule. Egress stays open (GitHub, GHCR, HF, Azure Blob).
- **Credentials on cpu-services:** the serving container gets the pinned `nebius` CLI
  (0.12.302, as the Flash control-plane image) and a read-only `/root/.nebius` with the
  `flash-2` and `flash-3` (and `flash`) profiles. Same accounts as training, read and create
  rights in the serving sites' projects only.

| Variable (serving host env) | Meaning |
|---|---|
| `FLASH_VM_NEBIUS_SPOT` | `off` (default) · `shadow`: one spot replica per enabled model, qualified, never routed (soak) · `serve`: Nebius is the first launch provider |
| `FLASH_VM_NEBIUS_SPOT_MODELS` | comma list; default every on-demand model |
| `FLASH_VM_NEBIUS_SITES` | JSON, same shape as training's `FLASH_NEBIUS_ACCOUNTS` (profile, tenant, per region: project, subnet, image, filesystem) plus `serving_vm_limit`, `training_reserve`, site order |
| `FLASH_VM_NEBIUS_MAX_USD` | bid and entry cap per GPU-hour, **2.00** |

`serve` requires `FLASH_VM_LAMBDA_CONTROL=1`, like the other switches. Dev (port 8101) runs it
against the same sites with its own `flash-environment` label. `/internal/serving-host` gains
per-replica `provider`, `site`, `gpu`, `bid_usd`, live price, and per-model counters
(preemptions, migrations, resumes, `resume_unsupported`, resume failures). There is no serving
GPU billing today, so the hourly price is for ops visibility only.

### 6. Storm guard

- A site that preempts ≥ 2 serving VMs within 30 min is skipped for 2 h.
- A model that loses ≥ 3 spot replicas in 1 h launches only on Lambda for 2 h. Running spot
  replicas keep serving until they go.

### 7. Switching on (operator)

Decided 2026-12-16: all four existing CLI profiles (`flash`, `flash-2`, `flash-3`, `flash-4`),
`training_reserve` 2 and `serving_vm_limit` 4 per site, US sites first, cap $2.00.

1. Merge to `dev`, promote to `main` (the serving host image then carries the `nebius` CLI).
2. On cpu-services, copy the four profiles (the deployment host's Flash container `/root/.nebius`)
   to `/etc/flash-serving/nebius` (root-owned, 0600), and set `FLASH_VM_NEBIUS_SITES` in
   `/etc/flash-serving/main.env` from training's `FLASH_NEBIUS_ACCOUNTS`, adding
   `public_ip_limit` per site (only sites with ≥ 10, table above).
3. `FLASH_VM_NEBIUS_SPOT=shadow`, recreate the container; watch `/internal/serving-host` for one
   qualified Spot replica per enabled model and its preemptions for a day.
4. `FLASH_VM_NEBIUS_SPOT=serve`; watch Lambda vs Nebius replica-hours, resumes and the client
   stream error rate. Back to `off` at any time: existing Spot workers drain and are deleted.

`scripts/live_nebius_serving.py` re-runs the live checks above from the Flash container.
