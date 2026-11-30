# Reserved H100 serving

> **Status (2026-11-29): 8 x `Qwen/Qwen3.5-9B-Base` (slots 1–8) and no reserved `Qwen/Qwen3.8-27B` slot; cut from 10 x 9B Base (slots 1–10) + 1 x 27B (slot 11).** 27B is served by its on-demand Lambda pool with Modal fallback, like every other non-reserved model. The earlier 5 x 27B + 3 x 0.8B Base fleet is retired and its secret deleted. `reserved_h100_acquire` launches and qualifies the 9B Base H100s on Lambda; reserved routing is on in main because the workers secret exists ("Switching on" below).
>
> The cut followed "Removing a slot" below, in order, before the code change merged.

## Fleet

| Slots | Model | Mode | Engine | Instances |
|---|---|---|---|---|
| 1–8 | `Qwen/Qwen3.5-9B-Base` | exclusive | BF16, one H100 80 GB each | `flash-h100-reservation-20261127-<n>` |

- **Exclusive (9B Base):** served only by its slots, with no lease pool and no Modal fallback; routing fails open within its slots.
- **Preferred (none declared):** the code still supports preferred slots, e.g. for 27B (`reserved.LARGE_SLOTS`, empty since 2026-11-29). A preferred model keeps its on-demand Lambda pool and Modal fallback. A request, registration or score item goes to one of its slots only while that slot is in the watchdog's published `configured_slots` and its last probe passed (never fails open); otherwise it uses the on-demand pool. Registration that fails on every home slot falls back to the pool; unregister clears every configured slot (best effort) and then the pool. To re-add a 27B slot, set `LARGE_SLOTS` (e.g. `(9,)`; `SLOT_MODELS` and `PREFERRED_MODELS` follow), deploy, then list it in `target_slots`; it boots as FP8 (`Qwen/Qwen3.8-27B-FP8`) under `flash-27b-reservation-20261128-<n>`.
- Every other hosted model, including `Qwen/Qwen3.8-27B` and `Qwen/Qwen3.5-0.8B-Base`, runs on the on-demand Lambda pool with Modal fallback.
- **Reserved serving is switched on by the workers secret.** `reserved.active(env)` is the single switch. It is on only in main, and only when the Secret `flash-reserved-h100-workers-20261127` exists there.
  - Each `modal deploy` looks the secret up once and logs `reserved H100 serving ON|OFF in main …`.
  - The decision is baked into the serving, Lambda-controller and fleet-control images as `FLASH_RESERVED_H100_ACTIVE`, so remote containers follow it.
  - The lookup is rerun only by the next deploy, so creating or deleting the secret has no effect until you redeploy both the control app and serving.
- **ON:** 9B Base is served only by its slots, with no lease-pool workers and no Modal fallback; a preferred model (none now) prefers its healthy slots.
- **OFF** (secret not created yet, or dev): 9B Base and 27B use the ordinary on-demand Lambda pool and Modal fallback; no reserved proxy or watchdog is registered and the deploy references no reserved secret.
- **Source of truth:** `flash/serving/lambda_cloud/reserved.py` (`SLOT_MODELS`), `reserved_acquire.py` and `reserved_watchdog.py`.

| Kind | Name | Holds |
|---|---|---|
| Modal Secret (main) | `flash-reserved-h100-workers-20261127` | `FLASH_RESERVED_H100_WORKERS` (the worker list) and `LAMBDA_API_KEY` (reboots only) |
| Modal Dict (main) | `flash-reserved-h100-acquire-20261127` | acquisition records per slot (`slot-<n>`), `workers` (qualified, secret-shaped entries), `target_slots` |
| Modal Dict (main) | `flash-reserved-h100-health-20261127` | per-slot watchdog state and `configured_slots`, written by the watchdog |
| Lambda instances | `flash-h100-reservation-20261127-<n>` (1–8); `flash-27b-reservation-20261128-<n>` only if a 27B slot is re-added | the workers; the training provider never sweeps these name prefixes |

**Workers secret entry**, one per slot (exactly what the acquire Dict publishes under `workers`):

```json
{"slot": 1, "model": "Qwen/Qwen3.5-9B-Base", "instance_id": "…", "ip": "…", "revision": "<40-hex release>", "tls": {"cert": "…", "token": "…"}}
```

Every entry must name a declared slot (1–8) and that slot's model (`Qwen/Qwen3.5-9B-Base`). Otherwise the proxies and the watchdog reject the whole list, and the deploy serves nothing for 9B Base. In particular, never copy an old entry for the retired slots 9–11 into the secret; the acquire Dict drops such entries from `workers` itself.

## Acquisition (`reserved_h100_acquire`)
Scheduled every 120 s on the main serving app, whenever the deploy has `LAMBDA_API_KEY`. For each target slot (default the eight 9B Base slots; a re-added 27B slot only when `target_slots` lists it; undeclared slots in `target_slots` are ignored; set `target_slots` to `[]` in the acquire Dict to stop) that the workers secret does not hold:
- **Launch:** at most one per cycle, for the lowest empty slot, only on a single-H100 US Lambda shape with capacity (the cheapest offered: `gpu_1x_h100_pcie` $3.79/h or `gpu_1x_h100_sxm5` $4.89/h as of 2026-11-28). With no capacity it retries next cycle, indefinitely. Workers boot with the standard cloud-init from `bootstrap.user_data` at the deploy's `FREESOLO_DEPLOYMENT_SHA`, mounting the region's hosting-cache filesystem. The record (with the TLS pin and token, never the private key) is written before the launch request.
- **Reconcile:** records are matched to instances by name. An ambiguous launch is not resubmitted for 30 minutes. An instance with no record is never adopted. A record whose instance disappeared, or that names another model than its slot's (a slot renumbered to another model), is dropped and the slot reacquired.
- **Qualify and publish:** an active worker must report `ok`, its slot's model, the record's revision and `configured_gpu == "H100"`, then answer a one-token canary. Its entry is then published under `workers`.
- Publishing does not route anything. Nothing here terminates an instance or touches slots the secret holds.

## Switching on (operator)
1. Wait until the deploy logs show `reserved H100 acquire: {... 'published': [1, 2, 3, 4, 5, 6, 7, 8]}`, or read `workers` from the acquire Dict and check it has the entries you want switched on. A partial list is fine: 9B Base serves on the slots present.
2. Create the Secret `flash-reserved-h100-workers-20261127` in main with `FLASH_RESERVED_H100_WORKERS` = that `workers` list as JSON, and `LAMBDA_API_KEY`.
3. Re-run the "Deploy serving Modal app" workflow on main (control app, then serving).
   - Check the deploy log for `reserved H100 serving ON in main`.
   - Check the logs for `reserved H100 slot <n>: ok` for every configured slot.
   - Smoke-test a 9B Base chat and a 9B Base LoRA chat, and a 27B chat (it uses the 27B lease pool or Modal fallback).
4. The on-demand 9B Base lease workers drain and are reaped by the fleet controller.

## Health and recovery
The watchdog, `reserved_h100_watchdog`, is scheduled every 120 s on the serving app while reserved serving is on.
- **Probe:** each worker gets `/health`, which must report its slot model, plus a one-token canary admitted through the worker's dedicated canary lane. A saturated but healthy worker still answers the canary.
- **Quarantine and reboot:** two failed probes quarantine a worker. After 10 minutes unhealthy it is rebooted through the Lambda API, at most one per cycle, only if another worker passed, and with a 30 minute cooldown.
- **Load observability:** each watchdog line `reserved H100 slot <n>: ok {...} load={...}` carries the worker's `/health` load: `running` (admitted to the engine), `waiting` (queued for an admission slot), `in_flight`, `capacity` (the model's `max_num_seqs`), all counting the canary lane's one sequence, and `engine_unfinished` (vLLM's unfinished requests). On a release with `engine_stats.py` it also carries `engine_stats`: vLLM KV-cache usage (now and its 120 s max), running/waiting, cumulative prefix-cache queries/hits and preemptions. Workers report these only once re-bootstrapped at a release that has them; until then `load={}`.

## Routing
A router picks among the healthy, configured slots of the requested model (fail open within the model's slots if all are quarantined; a preferred model, none declared now, never fails open). Source: `reserved_watchdog.HealthView`, `reserved_routing.py`.

- **Why load-aware:** the earlier router round-robined a checkpoint over its 3 rendezvous-hash home slots and base-model requests over every slot, ignoring load. Hot checkpoints whose homes overlapped saturated a few GPUs while others idled (2026-11-29: per-slot nvidia-smi busy 14–95 %; simulated p95 queueing 14 s). It was removed once load-aware routing replaced it.
- **Policy:** consistent hashing with bounded loads. A checkpoint goes to the first healthy slot in its full rendezvous order whose in-flight count is below `max(FLOOR, ceil((1 + EPSILON) * (in_flight + 1) / slots))`. A checkpoint therefore stays on its first slot until that slot holds FLOOR (or, on a busier fleet, the average-based bound) in flight, so each engine holds about 1/N of the adapters; a hot one spills along its own order across as many slots as it needs. A base-model request (no adapter) goes to the least-loaded healthy slot, ties rotated.
- **Load** is a request count (token weighting was simulated on the same trace and evened busy % slightly without lowering p95 or the slot count), router-local: each router container counts its own generations and streams in flight per slot, released on every exit path (error, timeout, cancellation, client disconnect). There is no shared counter, so N routers each balance their share. Worker `/health` load is logged but not used for routing.
- **Knobs** (repo variables, forwarded into the router's runtime secret by the deploy workflow; empty = default; an invalid value fails the deploy and router boot): `FLASH_RESERVED_LOAD_EPSILON` (default 0.1, 0–10), `FLASH_RESERVED_LOAD_FLOOR` (default 4, 1–64: a checkpoint stays on its first slot until that slot holds this many in flight, so small bursts load its adapter on one slot, not one per request). They change only the routers, so flipping them needs a serving redeploy but no worker re-bootstrap.
- **Registration** goes to the checkpoint's 3 home slots, the first 3 of its order (`HOME_SLOTS`, a constant; there is no env var); a slot a checkpoint spills to loads the adapter on first use from the forwarded record.
- **Fast failover** (`reserved_failover.py`): between watchdog probes (every 120 s, two failures to quarantine), a router that gets a *connection* failure from a slot (TCP connect or TLS handshake to the worker refused, reset or timed out, so no request was sent: `WorkerError.connect_failed`) excludes that slot from its own routing for `FLASH_RESERVED_FAILOVER_SECONDS` and retries the request once on the next routable slot (a checkpoint's next slot in its order, which loads the adapter on first use; a preferred model without another healthy slot uses its on-demand pool). Timeouts after the worker accepted a request, HTTP error statuses and streams that already produced an event are neither excluded nor retried. The exclusion lifts after the window or as soon as the watchdog publishes a passing probe taken after the failure. The watchdog quarantine applies first, and the exclusion fails open like it (9B Base still routes among its slots when all are excluded). Motivated by 2026-11-30: engine crashes on slots 3 and 7 left their workers refusing connections for 2–3 min of container restart, and routers kept sending them requests (1,157 of 1,224 WorkerErrors in 20 min). Knob: `FLASH_RESERVED_FAILOVER_SECONDS` (default 30, 0–300, 0 turns off the exclusion and the retry), forwarded like the others.
- **Observability:** every router logs `reserved H100 routing: {"router", "seconds", "in_flight", "picks", "spills", "excluded", "failovers"}` once per 60 s window that routed, still holds traffic, or excluded or failed over a slot (idle windows log nothing). `excluded` lists the slots this router excludes now, `failovers` counts the requests it retried off each slot in the window. A router also logs one line when it excludes a slot (`reserved H100 slot <n> excluded by this router for 30s: worker connection failed`) and when it re-admits one.
- **Simulator:** `python scripts/simulate_reserved_routing.py --trace <usage rows .json>` replays usage rows against simulated 9B Base engines (64 sequences, 16 LoRA slots, cold adapter loads) and compares the policies (utilization spread, queueing, adapter swaps, minimum slot count). The defaults came from a 5,742-request live trace (2026-11-29).

## Removing a slot (operator)
A slot that leaves `SLOT_MODELS` becomes undeclared, and `parse_workers` rejects the WHOLE workers secret if any entry names it, which would stop 9B Base serving. So switch the slot off before the code that removes it deploys:
1. Drop it from the acquire Dict's `target_slots` (no relaunch).
2. Rebuild the workers secret without its entry and redeploy serving.
3. Terminate its Lambda instance.
4. Then merge the code change. Acquisition drops undeclared published entries by itself.

The 2026-11-29 cut to slots 1–8 followed this order: `target_slots` set to `[1, ..., 8]`, the workers secret rebuilt with slots 1–8, serving redeployed, then the slot 9, 10 and 11 instances terminated, all before the code change merged.

## Ownership (ongoing)
- **Billing:** the instances are plain on-demand Lambda VMs. They run, and bill, until an operator terminates them, so treat them as a fixed monthly cost (8 x H100, all 9B Base).
- **Lost or replaced instance:** remove the slot's entry from the workers secret and redeploy (9B Base keeps serving on the other slots). Acquisition then reacquires the slot. Copy its newly published entry back into the secret and redeploy again.
- **New release:** a proxy refuses a worker whose reported `deployment_sha` differs from its entry's `revision`. Before deploying a release that changes the worker protocol, re-bootstrap each worker: edit `/opt/flash/worker.env` (`FREESOLO_DEPLOYMENT_SHA`) and `/opt/flash/setup.sh` (revision and `RUNTIME_IMAGE`), then `sudo docker rm -f flash-worker && sudo rm -rf /opt/flash-source/* && sudo bash /opt/flash/setup.sh`. Then update each entry's `revision` in the secret. SSH as `ubuntu@<ip>` with key `freesolo-serving`.

## Retiring the fleet
1. Set `target_slots` to `[]` in the acquire Dict, so nothing is reacquired.
2. Delete the Secret `flash-reserved-h100-workers-20261127` in main and redeploy (control app and serving). The deploy logs `reserved H100 serving OFF`, and 9B Base returns to the on-demand pool and fallback with no code change.
3. Wait out the 2 h router drain.
4. Terminate the instances: for each, `POST https://cloud.lambda.ai/api/v1/instance-operations/terminate` with `{"instance_ids": ["<id>"]}`, then poll `GET /api/v1/instances/<id>` until it returns 404 or `terminated`. Do not use Flash's `terminate_confirmed`: it refuses serving VMs by design.
5. Delete the acquire and health Dicts.
