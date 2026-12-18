# Nebius Spot GPU serving

On-demand serving pools can run their workers on Nebius preemptible (Spot) H100/H200 VMs instead
of Lambda on-demand VMs. Off unless `FLASH_VM_NEBIUS_SPOT=serve`. Reserved 9B Base slots
(`vm/reserved.py`) are never affected.

| | $/GPU-hour | Can vanish |
|---|---|---|
| Nebius Spot H100 / H200 | live price, capped at $2.00 | yes, about 60 s notice |
| Lambda on-demand H100 | $3.79–4.89 | no |

## How it works

- **Same worker.** A Spot worker runs the Lambda worker (`lambda_cloud/worker.py`) with the same
  cloud-init, pinned image, TLS pin and bearer token. The router dials its public IPv4 on :8443.
- **Launch order** (`nebius_cloud/chooser.py`): the provider with the cheapest current price per
  GPU-hour for the model first (the cheapest Spot site and class under the cap, against Lambda's
  cheapest approved offer with capacity; Spot on a tie), the other when it has no capacity, then
  Modal as before. When the model's Modal engine GPU (its cheapest class, at the Flash catalog's
  list price) costs less per GPU-hour than every VM it could launch, no VM is launched; when it
  also costs less than every worker the model already runs, traffic goes to Modal (unless it is
  backlogged) and those workers drain as they go idle. A launch never takes a VM dearer than the
  next option still open (an untried provider or Modal). Quotes are reused for a minute; a failed
  price or site lookup keeps the VM decision. Idle Lambda workers retire before Spot ones. While a pool holds a ready Lambda
  worker and Spot is the cheaper, one Spot worker is launched as a surge (one over the limit) and
  replaces it once ready.
- **Placement** (`nebius_cloud/fleet.py`): every configured site and GPU class the model's Lambda
  placements allow (∩ {H100, H200}), at a live price ≤ `FLASH_VM_NEBIUS_MAX_USD`, with a free
  public IPv4, fewer than `serving_vm_limit` Flash serving VMs, and `training_reserve` preemptible
  slots left free for training. Cheapest first, then site order (US regions first). The bid is
  1.2 × the live price rounded up to $0.06, never above the cap. A refused create skips that site
  and class for 10 minutes.
- **Ownership:** VMs are named `flash-{env}-{owner}` and labelled `flash-owner=flash-serving`,
  `flash-environment`, `flash-replica`. Training's sweeps own only `flash-training`; the serving
  reaper deletes only its own environment's VMs. Leases are in table `nebius_leases`.
- **Preemption:** a preempted VM stops; `inspect` then reports it terminated and `reap` deletes it.
  A site with 2 preemptions in 30 min, or a model with 3 in 1 h, gets no new Spot launches for 2 h.
- **Switching off** keeps managing existing Spot workers: they drain and are deleted.

## Preemption without client errors

**Worker, on SIGTERM:** `/health` reports `draining`, and `/lease` refuses new generations
(retryable 503) while running ones keep renewing. After `DRAIN_GRACE_SECONDS` (20 s), the engine
hands each running stream back with a `migrate` event, between output batches and never after a
choice finished; buffered calls get a retryable 503 `migrate`. Docker and dockerd stop timeouts
are 55 s, so nothing is killed mid-drain.

**Router** (`vm/host.py`, `vm/resume.py`): a draining worker leaves routing at once and is
replaced. `StreamProgress` keeps the token ids and text sent so far. On `migrate`, or any failure
after output started, the request runs again on another replica (waiting up to 60 s; a Modal
engine when the pool has no other replica, except reserved pools) with
`resume: {"token_ids", "text"}`, at most twice. Usage stays that of one request: the original
prompt-cache counts and timings are kept.

**Engine** (`src/engine/generation.py`): the resumed tokens are appended to the prompt and count
as completion tokens; the tool-call parser and reasoning counter see them first, and text the
earlier worker had not released yet is emitted first. Refused, so the client gets the original
failure: structured outputs, frequency or presence penalties, image prompts, `n > 1`, no tokens
left, or a resume point that may sit inside a stop sequence.

## Configuration (serving host env)

| Variable | Meaning |
|---|---|
| `FLASH_VM_NEBIUS_SPOT` | `off` (default) or `serve`. Needs `FLASH_VM_LAMBDA_CONTROL=1`. |
| `FLASH_VM_NEBIUS_SITES` | JSON in the shape of training's `FLASH_NEBIUS_ACCOUNTS`: per account `profile`, `tenant_id`, `regions`; per region `project_id`, `subnet_id`, `image_id`, `preemptible_vm_limit`, `public_ip_limit`, optional `serving_vm_limit` (4), `training_reserve` (2), `filesystem_id` (a shared weight and compile cache, mounted over virtiofs). |
| `FLASH_VM_NEBIUS_SPOT_MODELS` | comma list; default every on-demand model |
| `FLASH_VM_NEBIUS_MAX_USD` | price cap and maximum bid per GPU-hour, default `2.00` |

The serving image carries the pinned `nebius` CLI. The profiles `flash`, `flash-2`, `flash-3`,
`flash-4` (the accounts training uses) go in `/etc/flash-serving/nebius` (root, 0700), mounted
read-only at `/root/.nebius`; workers never receive them. List only regions whose public IPv4
quota is at least 10:

| Account (profile) | Regions |
|---|---|
| main (`flash`) | eu-north1 |
| second (`flash-2`) | us-central1, eu-north1, eu-south1, uk-south2 |
| third (`flash-3`) | us-central1, eu-north1, eu-south1, eu-west1, uk-south2 |

`/internal/serving-host` reports `nebius_spot` (mode, sites, storm-guard blocks) and each
replica's `provider` and `site`.

## Measured (2026-12-17)

- At ≤ $2.00 only eu-north1 offered Spot H100 ($1.77); us-central1 had no Spot H100.
- Create 63–70 s; cold boot to serving about 14 min (no cache filesystem).
- From the Azure router to eu-north1: time to first token 0.26 s, 203 tok/s.
- Preempting a worker mid-stream (12,000 tokens, through the real router): the stream continued on
  the other worker with no client error, a pause of about 1 s, and the full text with no gap.

`scripts/live_nebius_serving.py` repeats the live check from the Flash control-plane container.
