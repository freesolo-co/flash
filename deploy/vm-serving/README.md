# Serving host (cpu-services Azure VM)

`serve.freesolo.co` (main) and `serve-dev.freesolo.co` (dev) terminate at Caddy on the
cpu-services VM (`13.82.139.55`, DNS-only A records) and proxy to one container per environment:

| Environment | Container | Port | Env file | State |
| --- | --- | --- | --- | --- |
| main | `flash-serving-serving-main-1` | 8100 | `/etc/flash-serving/main.env` | `/var/lib/flash-serving/main.db` |
| dev | `flash-serving-serving-dev-1` | 8101 | `/etc/flash-serving/dev.env` | `/var/lib/flash-serving/dev.db` |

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
`<main|dev> <sha> <deployment id>`, builds the commit's image from its GitHub tarball, records the
identity in the env file, recreates the container and waits for `/healthz` to report it.
Caddy holds new requests for up to 180 s while a container restarts ([serving.caddy](serving.caddy),
installed under `/etc/caddy/sites/`).

Manual deploy on the VM: `sudo flash-serving-deploy dev <40-hex sha> manual-<n>`.

## Operations

- Health: `curl -s localhost:8100/healthz`; pool state:
  `curl -s -H "Authorization: Bearer $FREESOLO_INTERNAL_KEY" localhost:8100/internal/serving-host`.
- Logs: `sudo docker logs --since 10m flash-serving-serving-main-1`.
- A restart re-adopts live Lambda leases from the database; workers whose renewals stop abort
  their generations and are released by the next reap.
