# Nebius Spot training

Set `[gpu] spot = true` to train on Nebius preemptible VMs. Modal remains the default;
Spot never falls back to Modal or on-demand reservations.

## Operator setup

Install the pinned `nebius` CLI (published images build it in with `INSTALL_NEBIUS=true`),
mount an authenticated service-account profile at `/root/.nebius`, and set on the control
plane:

- `FLASH_NEBIUS_TENANT_ID`: the tenant that owns every Spot project. It is the ownership
  scope recorded on runs and attempt handles, so adding or removing a region never orphans
  a live VM.
- `FLASH_NEBIUS_REGIONS`: JSON object of every region Spot may use. Nebius gives each region
  its own project, subnet and host image, and counts the preemptible-VM quota per region:

  ```json
  {
    "eu-north1": {
      "project_id": "project-...",
      "subnet_id": "vpcsubnet-...",
      "image_id": "computeimage-...",
      "preemptible_vm_limit": 10
    },
    "us-central1": {"project_id": "...", "subnet_id": "...", "image_id": "..."}
  }
  ```

  `image_id` is a GPU host image in that region with Docker, a compatible NVIDIA driver,
  NVIDIA container toolkit, Python 3 and outbound registry/Azure access. Set
  `preemptible_vm_limit` to the region's `compute.instance.preemptible.count` quota so runs
  wait for a free slot instead of being refused.

  Optional `weight_cache_filesystem_id` (`computefilesystem-...`) gives a region a shared
  base-model weight cache, so a retry after a preemption doesn't download the base weights again
  on billed GPU time. Create a Nebius shared filesystem in that region's project (size it for the
  catalog models you train: about 2 GB per billion parameters per model revision; one revision of
  every catalog model is ~177 GB, so 512 GiB holds a few revisions and can be grown later) and
  set its id here. Each Spot VM in the region attaches it with mount tag `flash-weights`. While
  the worker image pulls, the VM's launcher mounts the filesystem over virtiofs at
  `/mnt/flash-weights` and fills `flash-weights-v1/<model>/<commit>` once. It fills a private
  staging directory, publishes it with an atomic rename, and uses a lease file so only one VM
  downloads a given model at a time. The worker then sees that entry at `/weight-cache`. A
  region without the setting, a create that refuses the filesystem, a failed mount or a failed
  fill all fall back to the worker downloading the weights itself, as before. The cache never
  evicts anything, so to reclaim space delete old `<commit>` directories while no Spot VM is
  running.
- `FLASH_NEBIUS_ACCOUNTS` (optional, replaces the two above): several Nebius accounts, each
  with its own tenant, quotas and `nebius` CLI profile. Nebius counts preemptible-VM and GPU
  quotas per tenant and region, so a second account adds its own slots in every region it
  lists:

  ```json
  {
    "main": {"profile": "flash-spot-main", "tenant_id": "tenant-...",
             "regions": {"eu-north1": {"project_id": "...", "subnet_id": "...",
                                       "image_id": "...", "preemptible_vm_limit": 10}}},
    "second": {"profile": "flash-spot-2", "tenant_id": "tenant-...",
               "regions": {"eu-north1": {"...": "..."}, "uk-south2": {"...": "..."}}}
  }
  ```

  Each `profile` must be a `nebius` CLI profile on the control-plane host, authenticated as
  that account (`nebius profile create <profile>`). Every account and region is its own site
  (`main/eu-north1`, `second/eu-north1`) with its own slot count and retry budget. The queue
  takes GPU classes in order of estimated job cost and, within a class, accounts in the order
  listed: H100 on the first account, H100 on the second, then H200 on the first, and so on. A
  create refused for quota or for the account rules that site and class out for the run at once,
  so the next attempt moves straight on. VMs are created, polled and deleted under the
  account that owns them. The first account is the run-level owner; keep it first when adding
  accounts so live runs stay recognized.

Keep the existing worker image, Azure artifact and runtime-secret configuration. The Nebius
profile stays on the control plane; workers receive only their runtime credentials. Use
dedicated projects for Flash training. The service account must be able to list the tenant's
projects: Flash looks for its VMs in every project of the tenant, so a VM in a region later
removed from `FLASH_NEBIUS_REGIONS` is still polled, deleted and swept, never leaked.

## Admission, prices and recovery

| GPU | Fixed estimate / charge rate and cap per GPU-hour |
| --- | ---: |
| H100 | $1.26 |
| H200 | $2.06 |
| B200 | $2.66 |
| RTX Pro 6000 | $1.56 |

The policy lives in `flash/providers/nebius/pricing.py`. Each class's rate is also its cap:
a VM is created only while Nebius's live Spot price for that class is at or below it, and
the VM runs under a Nebius Spot pricing policy whose max price is the cap, so it keeps
running up to it. Spot rents exactly one GPU per run, whatever the model: a run no single card
can hold (over 180 GB, a B200) is refused on Spot rather than spread over several cards.
me-west1 names its B200 platform `gpu-b200-sxm-a` (`SpotGpu.region_platforms`), the other
regions `gpu-b200-sxm`. RTX Pro 6000 is `gpu-rtx6000` in us-central1 and `gpu-rtx6000-a` in
eu-south1 and uk-south2; its region's `image_id` must be a CUDA 13 host image (for example
Nebius's public `ubuntu24.04-cuda13.0`).

Only custom sessions get a public IPv4 address: their controller connects straight to the VM.
Training VMs reach the registry, Hugging Face, Azure and the control plane through Nebius's
default egress gateway, so the region's `vpc.ipv4-address.public.count` quota (3 by default)
no longer caps how many training VMs can run at once.

Flash reads Nebius's public Spot prices for every configured region. A queued run waits for
every class with at least its allocated class's VRAM (an H100 run also takes an H200, a B200
or a 1-card RTX Pro 6000) and launches on the lowest estimated job cost that passes the market
entry check below: live
price per GPU-hour x cards x the cost model's step time on that class, so a faster card at a
higher hourly price can win and a cheaper but slower one only wins when it is cheaper for the
whole run. A run the cost model cannot price falls back to the cheapest live price. Class order
H100, H200, B200, RTX Pro 6000 only breaks a tie. Any configured region with a free
preemptible-VM slot qualifies. The attempt's spec names the class
rented. Allocation never reads live prices: it picks the fitting catalog shape with the
lowest catalog rate x cards, which sets only the smallest class the run accepts, so a run is always admitted and waits in the queue
until a fitting class passes the entry check. Malformed, unavailable or stale (over 15 minutes)
prices fail closed.

There is no price cap to configure: when a queued run starts, the VM's bid, and the
per-class customer rate all follow Nebius's public Spot price history
(`flash/providers/nebius/market.py`). A run waiting on price shows the queue reason
`waiting for a lower Spot price`; that wait is lifted after 90 minutes, except that no
run starts while a pool's price is far above its usual weekly range. A run whose quoted
expected cost is under $1.00 (`market.NO_WAIT_BELOW_USD`) skips the wait and takes the
cheapest fitting live offer under its pool cap at once, unless its config sets
`[gpu] wait_for_low_price = true`; either way it is charged its quoted rate. Customer rates are
reset every 3 days and recorded on each run at submission. Jobs recheck every 60 seconds without creating VMs or consuming
training retries; waiting respects cancellation and the run deadline.

A region's slot count includes preemptible VMs from other owners in that project. Two
queued runs may see the same free slot; the loser's create is refused for quota and
requeued. A definitively refused create requeues only after reconciliation finds no VM
under the attempt's name; an ambiguous create is rechecked once and otherwise requeued,
and the next attempt deletes any VM the earlier one created late before it creates.

Each region and class gets one retry per run. A preemption, a VM Nebius never gave hardware
(it never boots), or a create refused for quota or capacity counts as a failure of that
pair; after its second failure the run never asks for it again and takes the next pair in
the usual order (the cheapest live price). With eu-north1 H100 at $0.90, B200 at $0.99 in
us-central1 and me-west1 and us-central1 H200 at $1.35, an H100 run tries eu-north1 H100
twice, then each B200 region twice, then us-central1 H200 twice. When
every affordable pair has failed twice, the run keeps waiting: five minutes after its last
failure its counts are cleared and it tries every pair again, in the same order. Only after
8 hours of running out of pairs does it fail with `spot_capacity_exhausted` ("No Spot
capacity ...", an infrastructure failure); a VM that stays up for 30 minutes had real
capacity and restarts that clock. While it waits, the queue reason is
`spot_capacity_cycling` with when it retries and how long until it gives up. A run
waiting only on price still waits. Counts are kept under
`RUNS_DIR/.spot-queue/offer_failures.json`, so they survive a control-plane restart.

Every Spot quote is priced at the highest current Spot class rate, because any run may end up
on the costliest class. Each stretch is then billed at the rate, recorded at submission, of the
class it actually ran on (`flash gpus` lists the current rates), including runs that resume on
a different class after a preemption.
Heartbeats credit usage to the class the run is on at the time (newly reached training
steps, or custom-session seconds), and settlement charges the accepted quote x the
completed-work share x (usage-weighted rate / quoted rate), never more than the quote.
Rates are recorded on each run at submission, so a later 3-day reset never reprices an
accepted quote. These estimates are not Nebius invoices and exclude network, taxes and
other charges.

Each attempt owns one VM, labelled with its run, attempt, spec and source digests. Its
durable resource handle stores the **instance id**; cleanup deletes the VM and confirms it
is gone. Preemption stops the VM (`on_preemption: STOP`), which ends the attempt; Flash
deletes it and resumes a fresh attempt from its latest fully uploaded trainer checkpoint.
SIGTERM interruption is treated as Spot preemption, not a budgeted worker fault, including
custom jobs with zero retries. Workers atomically claim their attempt in private Azure
storage, preventing a duplicate or restarted host from running the same attempt twice.

Spot saves the first and final completed step, explicit `train.save_at_steps`, and
before another step of similar duration would exceed ten minutes of unsaved work.
Steps lasting ten minutes or longer save after every step. This is a recovery target;
indivisible steps and asynchronous uploads may exceed it. Do not set `train.save_every`
for Spot. Work since the latest complete upload may be repeated after preemption.

## Worker startup and custom algorithms

The cloud-init user data downloads checksum-verified launch data and the Flash capsule
from private Azure storage, so large payloads stay outside Nebius's 32 KiB user-data limit.
Runtime files are root-only; restrict access to instance metadata and the artifact
container because they contain scoped credentials. Docker image layers and training
scratch use the VM's non-replicated SSD boot disk (at least 279 GiB). Flash creates no
persistent Nebius disks. Uploaded Azure checkpoints remain the durable recovery source.

Workers stop at their absolute deadline and shut down the host on exit. The control plane
deletes the VM on normal completion, cancellation and orphan reconciliation.

`algorithm = "custom"` supports exactly one Spot GPU. The worker publishes port 8000 on the
VM's public IPv4 address and serves the existing per-attempt pinned TLS session; the
region's security rules must allow inbound TCP 8000. The controller receives the running
instance's public address, session token and certificate from
`GET /v1/runs/{id}/custom`. After preemption, it reconnects to a new attempt and invokes
`main(client)` again; continue from `client.step` and `client.restored_state`. Custom
billing still accumulates session time across attempts.

`[custom] optimizer` fixes a session's optimizer: `"adamw"` (default; one AdamW, weight decay 0,
over every trainable parameter) or `"muon"` (`torch.optim.Muon` with momentum 0.95, Nesterov,
weight decay 0 and the `match_rms_adamw` learning-rate scale on the 2-D `lora_A`/`lora_B`
matrices; AdamW on every other trainable parameter). `optim_step`'s `learning_rate` applies to
both groups on the AdamW scale and gradient clipping stays global. Checkpoints record the
optimizer; restoring one into a session with a different optimizer fails instead of loading
mismatched optimizer state (checkpoints without the field are AdamW). `client.optimizer` and the
session status report the active one.

To qualify a configured account with paid resources, prepare a disposable private
Azure artifact repository and run:

```sh
python scripts/smoke_nebius_sft.py --run-paid-test --repo owner/private-test-dataset
```

This rents one H100 at a time and deletes the first VM after checkpoint 1 is durable.
The small first run may finish step 2 before deletion takes effect. A new VM restores the
latest checkpoint with the target extended to step 4, proving that recovery executes
additional optimizer steps in either case. Each attempt is limited to 45 minutes. The
harness deletes its VMs; test artifacts remain in private storage. It stays queued while no
configured region's H100 price is at or below the cap.

For an explicitly paid qualification when current prices exceed the cap, pass
`--entry-price-cap` (for example `--gpu H200 --entry-price-cap 1.5`). This changes admission
only in the smoke-test process and refuses caps above that GPU's existing cap. It does not
change production pricing. `--model` selects the model to qualify.

# Hosted model capacity and providers

Edit `MODEL_POLICIES` in `flash/serving/app/inference_provider.py`. Each model has
`min_capacity`, `max_capacity`, and an optional `lambda_gpus` allowlist; redeploy after editing.
All Qwen models prefer Lambda and use Modal when Lambda capacity is unavailable.
`lambda_gpus` accepts only H100, H200 and B200; Lambda never rents A10 or A100 for serving.
For example, to keep one production 9B Base replica warm and allow up to three:

```python
"Qwen/Qwen3.5-9B-Base": ModelPolicy(
    min_capacity=1, max_capacity=3, lambda_gpus=("H100",),
),
```

The shipping settings are:

| Model | Preferred backend | Main minimum | Dev minimum | Maximum |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B-Base | Lambda H100, Modal fallback | 0 | 0 | 4 |
| Other Qwen models | Lambda H100-class, Modal fallback | 0 | 0 | 2 |
| DeepSeek | Modal four-B200 group | 0 | 0 | 4 main / 1 dev |

Capacity counts model replicas, not GPU cards, and applies independently in each
environment. Every dev GPU pool scales to zero when idle, regardless of the configured
production minimum. Requests still start workers and trigger demand-based scaling;
idle workers drain after the demand and scale-down windows expire. The router and fleet
control run on the Azure serving host, so cold requests are always admitted.

When Lambda has no capacity, hosted Qwen falls back to a scale-to-zero Modal GPU pool
that shares the model's maximum. Qwen maximums allow one temporary extra replica during
a release handoff. The fleet controller reconciles demand every
minute. Production retains the configured minimums.

`lambda_gpus` restricts the model's qualified hardware. An empty tuple permits the
existing qualified alternatives, choosing the cheapest available US instance from
Lambda's live catalog. DeepSeek retains its Modal backend and smaller dev maximum;
its main rolling deployment can temporarily double the maximum for a replacement pool.

Modal hosts only the on-demand GPU engines (`flash/serving/app/modal_app.py`, one
`*_ModalGPU` class per model, plus the DeepSeek group). The public router, Lambda fleet
control, shared capacity and DeepSeek pool scaling run in one process per environment on
the cpu-services Azure VM (`flash/serving/vm`, [deploy/vm-serving](deploy/vm-serving/README.md));
the deployment workflows deploy the GPU engines, then the serving host. `/healthz` exposes `provider_by_model`, `capacity_by_model`
(including `dev_min: 0` and the optional `dev_max`), and `gpu_by_model`.
These settings control hosted inference; training and customer-owned deployments
are separate. Lambda capacity waiting and retry intervals are unchanged.
