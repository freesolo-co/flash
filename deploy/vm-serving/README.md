# Serving host (cpu-services Azure VM)

`serve.freesolo.co` (main) and `serve-dev.freesolo.co` (dev) terminate at Caddy on the
cpu-services VM (`13.82.139.55`, DNS-only A records) and proxy to the environment's serving
container. Each environment has two deploy slots; normally only one runs:

| Environment | Slot | Container | Port | Env file | State |
| --- | --- | --- | --- | --- | --- |
| main | blue | `flash-serving-serving-main-1` | 8100 | `/etc/flash-serving/main.env` | `/var/lib/flash-serving/main.db` |
| main | green | `flash-serving-serving-main-green-1` | 8110 | `/etc/flash-serving/main.env` | `/var/lib/flash-serving/main.db` |
| dev | blue | `flash-serving-serving-dev-1` | 8101 | `/etc/flash-serving/dev.env` | `/var/lib/flash-serving/dev.db` |
| dev | green | `flash-serving-serving-dev-green-1` | 8111 | `/etc/flash-serving/dev.env` | `/var/lib/flash-serving/dev.db` |

Each runs `python -m flash.serving.vm.server`: the serving router (`build_serving_app`) around
`VmEnginePool`, which owns

- the Lambda fleet (launch, heartbeat, reap, reconcile) and its lease ledger, in SQLite;
- shared capacity between Lambda workers and the Modal `*_ModalGPU` engines;
- provider choice per request (Lambda when active and ready, else the Modal GPU engine);
- in main, the DeepSeek pool floor controller (former Modal `scale_pool` cron);
- in main, the reserved 9B Base H100s when `FLASH_VM_RESERVED_H100` is `acquire` or `serve`
  ([docs/reserved-h100-serving.md](../../docs/reserved-h100-serving.md));
- Nebius Spot GPU workers ahead of on-demand Lambda when `FLASH_VM_NEBIUS_SPOT=serve`
  ([docs/nebius-spot-serving.md](../../docs/nebius-spot-serving.md): variables and the CLI
  profiles mounted at `/etc/flash-serving/nebius`).

Modal hosts only the on-demand GPU engines. Env files (mode 600, root) carry the router
credentials, `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`, `LAMBDA_API_KEY` and the switches
`FLASH_VM_LAMBDA_CONTROL`, `FLASH_VM_DEEPSEEK_SCALER` and `FLASH_VM_RESERVED_H100` (see
`flash/serving/vm/server.py`).
Dev refuses to start with production backend or Supabase wiring.

## Deploys

`deploy-modal.yml` / `deploy-modal-dev.yml` deploy the Modal GPU engines, then SSH to
`flashdeploy@13.82.139.55` with `SERVING_HOST_DEPLOY_KEY`. That key is restricted to the forced
command `/usr/local/bin/flash-serving-deploy` ([deploy.sh](deploy.sh)), which takes
`<main|dev> <sha> <deployment id>`, builds the commit's image from its GitHub tarball and records
the identity in the env file. Then, blue/green:

1. The new release starts on the idle slot while the serving slot keeps taking requests. It waits
   for the fleet control lease (`flash/serving/vm/control_lease.py`); a request reaching it
   meanwhile waits up to 30 s for the handover, then uses the Modal GPU engines.
2. Once its `/healthz` reports the new identity, the old slot gets SIGTERM (restart policy
   cleared). It closes its port, so Caddy ([serving.caddy](serving.caddy), installed under
   `/etc/caddy/sites/`, `lb_policy first`) sends new requests to the new slot; it hands fleet
   control over at once, and finishes its in-flight requests for up to 900 s. The new process
   adopts its workers and does not retire a worker that still reports requests in flight.
3. A deploy that finds the idle slot still draining waits for it (killing it at the end of its
   budget) before starting. A new release that never reports healthy is retired and the old slot
   keeps serving.

The state directory `/var/lib/flash-serving/deploy-<env>/` records the active slot and the slots
still draining.

Manual deploy on the VM: `sudo flash-serving-deploy dev <40-hex sha> manual-<n>`.

## Operations

- Health: `curl -s localhost:8100/healthz` (green: 8110); pool state:
  `curl -s -H "Authorization: Bearer $FREESOLO_INTERNAL_KEY" localhost:8100/internal/serving-host`.
- Logs: `sudo docker logs --since 10m flash-serving-serving-main-1` (or `-main-green-1`; the
  active slot is in `/var/lib/flash-serving/deploy-main/active`).
- A restart re-adopts live Lambda leases from the database; workers whose renewals stop abort
  their generations and are released by the next reap. To restart without downtime, redeploy the
  running commit (`sudo flash-serving-deploy main <its sha> manual-<n>`); `docker restart` holds
  new requests while the container drains.
