# Nebius spot H100 serving (design)

> **Status (2026-12-16): design only, nothing implemented.** Proposes running the existing Lambda
> serving worker on Nebius preemptible H100s as the cheapest tier of the serving host's GPU pools,
> ahead of on-demand Lambda and the Modal fallback. Open questions are at the end.

## Why

| | $/h per H100 | Can vanish |
|---|---|---|
| Nebius preemptible H100 (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`) | catalog $1.26 (live price varies; dynamic rate = 1.7x 3-day median) | yes, 60 s notice |
| Lambda on-demand H100 (pool + reserved slots) | $3.79–4.89 | no |
| Modal H100 | per-second, highest | no (cold starts) |

The 4 reserved 9B Base slots alone are about $15–20/h. The same capacity at the $1.26 catalog rate is about $5/h,
provided preemptions are rare enough and we can absorb them.

## What exists today

- **Serving host** (cpu-services, `flash/serving/vm/`): `VmEnginePool` has one `LambdaPool` per
  model. Capacity is decided by `SharedCapacity` (`lambda_cloud/pool_capacity.py`), launches go
  through `Fleet` (`lambda_cloud/fleet.py`), and the Modal GPU engines are the fallback. Reserved
  9B Base slots (`vm/reserved.py`) make that pool `exclusive`.
- **Provider-neutral parts** (reused as is): `LambdaPool` (scale, route, heartbeat, retire),
  `SharedCapacity`, `WorkerTransport` (HTTPS on public IP :8443, pinned self-signed cert, bearer
  token, generation leases), the worker (`lambda_cloud/worker.py`), the SQLite ledger, the
  digest-pinned runtime image `freesolo-flash-serve`.
- **Lambda-specific parts** (what needs a Nebius twin): `Fleet` (naming, tags, launch, inspect,
  release, reap via the Lambda REST API), `config.select_region` (offers, cheapest region), and
  two lines of `bootstrap.user_data`: wait for the Lambda filesystem at `/data/hosting-cache`,
  and the `docker run` flags.
- **Nebius training provider** (`flash/providers/nebius/`): drives the pinned `nebius` CLI
  (0.12.302) as a per-account profile. It knows the H100/H200 platforms and presets,
  preemptible create (`on_preemption: STOP`, `spot_pricing_policy`), live spot prices and 7-day
  history (`prices.py`, `market.py`), per-project preemptible quota (`capacity.py`), and cleanup
  of STOPPED VMs. Everything else in it is tied to a training run (run id, attempt, deadline,
  write-once claim blob, `shutdown -h` at exit, `flash-owner=flash-training`).

## Design

### 1. Shape: a second fleet behind the same pool

Each `LambdaPool` replica gets a **provider** (`lambda` | `nebius`). The pool launches through a
`FleetChooser` that tries the Nebius fleet first and the Lambda fleet on `NoCapacityError`.
Everything downstream (routing, leases, heartbeats, retry before output, idle retirement,
`SharedCapacity`, Modal fallback) is unchanged, because a ready replica is a ready replica.

Rejected alternative: a separate "spot pool" tier with its own routing. It would duplicate
`LambdaPool` and `SharedCapacity` and need a three-way `choose`, and it adds nothing a provider
tag does not.

Pool behaviour that changes:
- **Launch order:** Nebius spot (cheapest affordable site) → Lambda on-demand → (Modal, as today).
- **Retire order:** among idle replicas above the floor, retire Lambda before Nebius.
- **Rebalance:** while a model holds Lambda replicas and a Nebius replica could be launched, launch
  one spot replica (as a surge, `HANDOFF_SURGE` already allows +1). Once it is ready, retire one
  Lambda replica through the normal drain. At most one in flight per model. So the pool drifts
  to spot whenever spot is available and falls back to Lambda when it is not.

### 2. `flash/serving/nebius_cloud/` (new)

| File | Content |
|---|---|
| `fleet.py` | `NebiusFleet`, the same public surface `LambdaPool`/`SharedCapacity`/host use: `launch`, `inspect`, `heartbeat`, `release`, `reap`, `allocated_count`, `ready_count`, `environment`, `ledger`. Same ledger table (`leases`), record gains `provider`, `site`, `bid_usd`, `public_ip_id`. |
| `config.py` | Serving sites from `FLASH_VM_NEBIUS_ACCOUNTS` (same JSON shape as training's `FLASH_NEBIUS_ACCOUNTS`, but its own projects and subnets, see §5), placements (H100 only), caps. |
| `bootstrap.py` | Thin wrapper over `lambda_cloud.bootstrap.user_data` with the mount step and docker flags for Nebius (§4). |

It reuses from `flash/providers/nebius/`, unchanged: `client.call` (CLI subprocess, run in
`asyncio.to_thread`), `prices.affordable_offers`, `market` (bid), `api.pricing_policy`, the
platform/preset table in `pricing.py`, and `api.stopped_preemptible`/`request_delete`. Any
helper that hardcodes `flash-owner=flash-training` gets an `owner` parameter. Training behaviour
stays identical, and is covered by its existing tests.

**Naming and ownership:** name `flash-{env}-{owner32hex}` (as Lambda), labels
`flash-owner=flash-serving`, `flash-environment`, `flash-replica=<owner>`. Training's `_owned`
never matches them, so training sweeps never touch serving VMs, and the serving reaper only
touches `flash-serving` VMs of its own environment.

**Launch** (`NebiusFleet.launch`):
1. Ledger-first, at most once per owner, as `Fleet.launch`.
2. Pick a site: for each configured serving site with `gpu-h100-sxm`, live price
   ≤ `FLASH_VM_NEBIUS_MAX_USD` (default $2.50: above that Lambda on-demand is barely worse and
   never preempts), preemptible slot free (`capacity.preemptible_in_use < preemptible_vm_limit`), and
   public IP free (below). Cheapest wins. No site → `NoCapacityError` → the chooser tries Lambda.
3. Bid `min(market.bid(...), FLASH_VM_NEBIUS_MAX_USD)`, find-or-create the pricing policy.
4. `nebius compute instance create`: preset `1gpu-16vcpu-200gb`, boot disk from the site's
   `image_id` (the same Docker + NVIDIA host image as training), `public_ip_address: {}`, the
   site's serving subnet, the serving cache filesystem (§4), `preemptible.on_preemption: STOP`,
   cloud-init from §4.
5. A 4xx quota/stock refusal → mark the site unavailable for 10 min (in memory, like
   `_capacity_rejections`) → `NoCapacityError`. Anything ambiguous keeps the record for
   reconciliation, as Lambda does.

**Inspect:** `nebius compute instance get` maps RUNNING → active (with its public IP), and a
settled STOPPED/ERROR/DELETING → `terminated`, so `_wait_ready`/heartbeat raise and the replica
ends. **Release:** delete the VM (fire-and-forget, then verified by `reap`), drop the record.
**Reap** (every 60 s, as today): lapsed leases, plus any `flash-serving` VM of this environment that is
STOPPED (preempted) or has no record. Deleting STOPPED VMs promptly matters, because they keep counting
against the preemptible quota.

**Locking:** the host's single `fleet_call` lock serializes every launch and release across all
models. A Nebius create takes up to 300 s, so the lock becomes per fleet (Lambda keeps its own, so
its pacing is unchanged).

### 3. Preemption

Nebius sends SIGTERM to the VM 60 s before stopping it (ACPI shutdown, so systemd stops Docker,
which stops the container). Today the worker container runs with Docker's default 10 s stop
timeout, and `/health` has no draining state. Changes:

- **Worker:** on SIGTERM, set `draining`. `/lease` returns a retryable 503, `/health` reports
  `draining: true`, and in-flight generations keep running. Uvicorn's graceful shutdown already
  waits for them. The container is started with `--stop-timeout 55`. This works for Lambda workers too.
- **Host:** a `draining` health or a retryable lease refusal takes the replica out of routing
  immediately. The pool counts it as gone and launches a replacement (Nebius first, else Lambda).
  Until a replacement is ready, `SharedCapacity.choose` sends overflow to Modal as it already does.
- **Requests:** a request that has not produced output yet is retried once on another replica (as
  today). A stream that is still running 55 s after the notice fails with the existing 502 error event. No
  resume. Most completions finish within 55 s, and we measure the rest (§7).
- **Storm guard:** if one site preempts ≥ 2 serving VMs within 30 min, it is skipped for 2 h. If
  spot has been preempted ≥ 3 times for a model in 1 h, that model launches on Lambda only for 2 h.

### 4. Worker boot on Nebius

Same cloud-init as Lambda (identity, `worker.env`, GitHub tarball at the deployment SHA, pinned
`freesolo-flash-serve` image, `uv.lock` check, `python -m flash.serving.lambda_cloud.worker`),
with two differences:

- **Cache mount:** Lambda mounts its filesystem at `/data/hosting-cache`. On Nebius, one shared
  filesystem per serving site, `flash-serving-cache-{env}`, is attached (`mount_tag
  flash-serving-cache`) and mounted with virtiofs at the same path. It holds the HF weights and vLLM/FlashInfer compile
  caches, so the second boot onwards skips the ~18 GB download and compile. Without a filesystem
  id in the site config, the cache path is a directory on the 279 GiB boot disk (slower cold start, still
  correct).
- **Docker:** add `--stop-timeout 55` (§3). The host image already has Docker and the NVIDIA
  toolkit (training uses the same `image_id`).

The worker still never receives cloud credentials (no Nebius profile, no Lambda key).

### 5. Networking and quota

- **Public IP:** the router dials the worker, so each serving VM needs a public IPv4. Nebius
  defaults to about 3 per region (`vpc.ipv4-address.public.count`), and training custom sessions
  use the same quota. Ask Nebius to raise it in the serving regions. The site config gets
  `public_ip_limit`, counted live like preemptible VMs.
- **Inbound:** a security group on the serving subnet allowing TCP 8443 **only from cpu-services
  (13.82.139.55)**. This is tighter than Lambda's 0.0.0.0/0 firewall rule. Egress is open (GitHub,
  GHCR, HF, Azure Blob).
- **Quota vs training:** `capacity.preemptible_in_use` counts every preemptible VM in a
  project, whoever owns it, so serving and training sharing a project would starve each other at
  random. Serving therefore uses **its own project** in a Nebius account (its own preemptible limit and IP
  quota), configured separately from training's `FLASH_NEBIUS_ACCOUNTS`.
- **Credentials on cpu-services:** the serving container gets the pinned `nebius` CLI (as the
  Flash control-plane Dockerfile installs it) and a read-only mount of a serving-only
  service-account profile at `/root/.nebius`. The serving host is the only place that holds it.

### 6. Switch, config, visibility

| Variable (serving host env) | Meaning |
|---|---|
| `FLASH_VM_NEBIUS_SPOT` | `off` (default) · `shadow`: launch and qualify one spot replica per enabled model, never routed (soak test) · `serve`: Nebius is a launch provider as above |
| `FLASH_VM_NEBIUS_SPOT_MODELS` | comma list, default `Qwen/Qwen3.5-9B-Base` |
| `FLASH_VM_NEBIUS_ACCOUNTS` | serving sites (account profile, tenant, per region: project, serving subnet, image, filesystem, `preemptible_vm_limit`, `public_ip_limit`) |
| `FLASH_VM_NEBIUS_MAX_USD` | bid and entry cap per H100-hour, default 2.50 |

Like the Lambda switch, `serve` requires `FLASH_VM_LAMBDA_CONTROL=1`. Dev (port 8101) can run it with its own
project. `/internal/serving-host` gains per-replica `provider`, `site`, `bid_usd`, live price,
and per-model preemption counters. The worker reports `configured_gpu` as it does today. There is
still no GPU-cost billing for serving, so the hourly price per replica is logged for ops visibility only.

**Reserved 9B Base slots:** while `FLASH_VM_RESERVED_H100=serve` holds the 9B Base pool
`exclusive`, that pool launches nothing, so spot changes nothing for 9B Base. Spot only becomes the 9B Base
workhorse after the reserved slots are cut (phase 3). Until then it only replaces on-demand Lambda for
the other models and for any 9B Base demand above the reserved slots (if `exclusive` is relaxed).

### 7. Rollout

1. **Code + tests (dev branch):** `NebiusFleet` against a fake `nebius` CLI (launch, ambiguous
   create, quota refusal → Lambda, preemption → replacement, reap STOPPED, label isolation from
   training), worker draining, per-fleet lock, chooser and rebalance in `LambdaPool` tests. The full
   serving and Nebius provider suites must pass unchanged.
2. **Dev soak:** dev serving host, `shadow`, one 9B Base spot H100 for 24–48 h. Measure boot-to-ready
   (cold and with the cache), preemptions/day, notice-to-stop timing, and that drain empties in-flight
   generations. Then `serve` on dev with a load test, killing the VM mid-load
   (`nebius compute instance stop`) to check retry and replacement.
3. **Main, on-demand tier:** `serve` for the non-reserved pools. Watch the ratio of Lambda to Nebius replica-hours and
   the client error rate on streams.
4. **Phase 3 (your call):** cut reserved Lambda 9B Base slots one at a time, replacing each with a
   pinned spot replica floor, and keep at least 1 reserved slot as a non-preemptible base.

## Open questions (need your input)

1. **Goal:** is the main target replacing the 4 reserved 9B Base Lambda H100s (where the money is,
   ~$15/h saved), or only the on-demand pools? This decides whether phase 3 is in scope now.
2. **Account/project:** can serving get its own Nebius project (in one of the 4 Flash accounts or
   a new one), with a preemptible-VM limit of ~8 and a public-IP quota raise? Sharing training's
   projects would make serving and training starve each other.
3. **Cap:** `FLASH_VM_NEBIUS_MAX_USD = 2.50` per H100-hour OK?
4. **Mid-stream loss:** OK to fail streams still running 55 s after a preemption notice (the client gets an
   error event, as with any worker death today)?
5. **H200:** spot H200 (catalog $2.06) for models that want it, or H100 only?
