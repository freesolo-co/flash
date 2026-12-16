# Reserved H100 serving

> **Status (2026-12-16): 4 x `Qwen/Qwen3.5-9B-Base` (slots 1-4; acquisition restarted 2026-12-16 after being off 2026-12-10..16; 5, 6 terminated 2026-12-08), one Lambda H100 each, run by the
> serving host on the cpu-services VM.** Off from 2026-12-02 (every reserved H100 terminated) to
> 2026-12-07. The Modal-era implementation (acquire/watchdog functions, per-slot proxies, workers
> secret `flash-reserved-h100-workers-20261127`, Dicts `flash-reserved-h100-{acquire,health}-20261127`)
> was removed with the move to the VM (#2020) and is not used.

## Fleet

| Slots | Model | Mode | GPU | Instances |
|---|---|---|---|---|
| 1, 2, 3, 4 | `Qwen/Qwen3.5-9B-Base` | exclusive | one H100 80 GB each | `flash-h100-reservation-20261207-<n>` |

- Source of truth: `flash/serving/vm/reserved.py` (`SLOTS`, `MODEL`), wired into
  `flash/serving/vm/host.py` and the 9B Base `LambdaPool` (`flash/serving/vm/lambda_pool.py`).
- Every other model, including `Qwen/Qwen3.8-27B` and `Qwen/Qwen3.5-0.8B-Base`, keeps its
  on-demand Lambda pool with Modal fallback.
- State lives in the serving host's SQLite file (`/var/lib/flash-serving/main.db`, table
  `reserved_h100`): one record per slot (`slot-<n>`: instance id, IP, revision, TLS pin and bearer
  token, never the private key; watchdog state) and recently rejected placements.
- The instances are plain on-demand Lambda VMs. Nothing in Flash terminates them: the lease
  reaper and the training provider's sweep never match their names. They bill until an operator
  terminates them (4 x H100, about $15–20/h at $3.79–4.89/h each).

## The switch: `FLASH_VM_RESERVED_H100`

Set in `/etc/flash-serving/main.env` on the cpu-services VM (main only; it needs
`FLASH_VM_LAMBDA_CONTROL=1`, and the host refuses to start otherwise). Any change needs a container
recreate: `sudo flash-serving-deploy main <deployed 40-hex sha> manual-<n>`.

| Value | Effect |
|---|---|
| `off` (default, or unset) | Nothing is acquired or routed. 9B Base uses its on-demand pool and Modal fallback. |
| `acquire` | Every 120 s: reconcile, launch, qualify and probe (below). Nothing is routed. |
| `serve` | As `acquire`, and every qualified slot is routed. While at least one slot is qualified, 9B Base is served **only** by the reserved slots: no on-demand Lambda workers (existing ones drain and are released) and no Modal fallback. |

## Acquisition (each 120 s cycle, `acquire` and `serve`)
- **Reconcile:** records are matched to Lambda instances by name. An ambiguous launch is not
  resubmitted for 30 minutes. An instance with no record is never adopted (reported "review"). A
  record whose instance disappeared is dropped, and the slot is reacquired on the next cycle.
- **Launch:** at most one per cycle, for the lowest empty slot, only on a single-H100 US Lambda
  shape with capacity (the cheapest offered). Without capacity it retries next cycle,
  indefinitely; an explicitly rejected placement is skipped for 10 minutes. Workers boot with the
  standard cloud-init at the host's `FREESOLO_DEPLOYMENT_SHA`, with the liveness-canary lane.
- **Qualify:** an active worker must report `ok`, 9B Base, its record's revision and
  `configured_gpu == "H100"`, then answer a one-token canary. It is then `serving`.

## Watchdog (each cycle, every `serving` slot)
- **Probe:** `/health` (must report 9B Base, engine alive) plus a one-token canary through the
  worker's canary lane, so a saturated but healthy worker still answers.
- **Quarantine and reboot:** two failed probes quarantine a slot (routing avoids it, failing open
  within the slots if all are quarantined). After 10 minutes unhealthy it is rebooted through the
  Lambda API (same instance, IP, certificate and token), at most one per cycle, only if another
  slot passed, with a 30-minute cooldown.

## Routing (`serve`)
- A checkpoint request goes to the first slot of its rendezvous-hash order whose in-flight count is
  below `max(4, ceil(1.1 * (in_flight + 1) / slots))` (consistent hashing with bounded loads), so a
  checkpoint stays on one slot until it holds 4 in flight, and each engine keeps a small set of
  adapters loaded. A base-model request goes to the least-loaded slot. A slot at the engine's
  sequence capacity takes nothing new; requests wait for a free sequence.
- Registration preloads a checkpoint on its first 3 slots (any one succeeding is enough); other
  slots load it on first use. Unregister clears every slot.
- A request whose worker fails before any output runs once more on another slot.
- The serving host is one process, so load is exact across all traffic.
- The same router (`flash/serving/vm/affinity.py`) places checkpoints on the on-demand Lambda
  pool when no slot is reserved, keyed by worker owner id among current-release workers (older
  releases take requests only while every current worker is full). Modal fallback engines keep
  Modal's own input routing: a Modal function call cannot be addressed to one container.
  `scripts/simulate_adapter_affinity.py` compares adapter cache hits against least-loaded routing.

## Switching on (operator)
1. Merge to `dev`, promote `dev` to `main`; the main deploy runs "Deploy serving Modal app"
   (`deploy-modal.yml`), which also deploys the serving host.
2. On the VM, set `FLASH_VM_RESERVED_H100=acquire` in `/etc/flash-serving/main.env` and recreate
   the container (`sudo flash-serving-deploy main <sha> manual-<n>`, with the sha it is running).
3. Watch acquisition: `sudo docker logs -f flash-serving-serving-main-1 | grep "reserved H100"`
   and `curl -s -H "Authorization: Bearer $FREESOLO_INTERNAL_KEY" localhost:8100/internal/serving-host | jq .reserved_h100`.
   Wait until `report.serving` is `[1, 2, 3, 4]` and every slot logs `reserved H100 slot <n>: ok`.
   One slot launches per cycle; each boots and loads the model in roughly 10–20 minutes.
4. Set `FLASH_VM_RESERVED_H100=serve` and recreate the container again.
5. Verify: `/internal/serving-host` shows `reserved_h100.slots.<n>.routed == true` for 1, 2, 3, 4 and the
   9B Base pool's replicas with `reserved_slot` 1, 2, 3, 4; smoke-test a 9B Base chat and a 9B Base LoRA
   chat and check `picks` grows. The on-demand 9B Base workers drain and are released.

## Retiring the fleet
1. Set `FLASH_VM_RESERVED_H100=off` and recreate the container. 9B Base returns to its on-demand
   pool and Modal fallback; nothing more is launched.
2. Terminate the instances: for each, `POST https://cloud.lambda.ai/api/v1/instance-operations/terminate`
   with `{"instance_ids": ["<id>"]}` (ids in `reserved_h100.report` or the Lambda console, names
   `flash-h100-reservation-20261207-<n>`), then poll `GET /api/v1/instances/<id>` until it returns
   404 or `terminated`.
3. The stale records are dropped automatically ("instance gone") the next time the switch is on.

## Notes
- **New release:** workers keep the revision they booted at; the host checks it only when
  qualifying. Before deploying a release that changes the worker protocol, re-bootstrap each
  worker (SSH `ubuntu@<ip>`, key `freesolo-serving`): set `FREESOLO_DEPLOYMENT_SHA` in
  `/opt/flash/worker.env`, the revision and `RUNTIME_IMAGE` in `/opt/flash/setup.sh`, then
  `sudo docker rm -f flash-worker && sudo rm -rf /opt/flash-source/* && sudo bash /opt/flash/setup.sh`,
  and update the slot record's `revision`. Simpler: terminate it and let acquisition replace it.
- **Lost instance:** nothing to do; the slot is dropped and reacquired, and 9B Base keeps serving
  on the other slots.
