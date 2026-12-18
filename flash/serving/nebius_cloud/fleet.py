"""Serving workers on Nebius preemptible (Spot) VMs, leased exactly like Lambda workers.

``NebiusFleet`` has ``lambda_cloud.fleet.Fleet``'s surface (launch, inspect, heartbeat, release,
reap, allocated_count, ready_count), keyed by the same 32-hex replica owner, with its own lease
table. VMs are named ``flash-{env}-{owner}`` and labelled ``flash-owner=flash-serving``,
``flash-environment`` and ``flash-replica=<owner>``, so training's sweeps (which own only
``flash-owner=flash-training``) never touch them and this fleet never touches training's.

Placement (``_candidates``): every configured site and Spot class the model allows, at a live price
within the cap, with preemptible headroom left for training, below the site's serving limit and with
a free public IPv4; cheapest first, then site order. A refused create skips that (site, class) for
``REFUSAL_SKIP_SECONDS``; no candidate raises ``NoCapacityError`` (the chooser then uses Lambda).

A preempted VM settles in STOPPED (``on_preemption: STOP``) and keeps holding preemptible quota and
its public IP until deleted, so ``inspect`` reports it terminated and ``reap`` deletes it.
"""

import asyncio
import logging
import re
import time
from collections import defaultdict, deque
from decimal import ROUND_CEILING, Decimal

from flash.providers.nebius.client import NebiusApiError
from flash.providers.nebius.pricing import SPOT_GPUS
from flash.serving.app.inference_provider import capacity_for
from flash.serving.lambda_cloud.bootstrap import CACHE_MOUNT_TAG
from flash.serving.lambda_cloud.config import LEASE_SECONDS, NoCapacityError, placements

from .config import gpus_for

logger = logging.getLogger(__name__)

OWNER_LABEL = "flash-serving"
REFUSAL_SKIP_SECONDS = 600
PRICE_TTL_SECONDS = 120
BOOT_DISK_GIB = 279  # NRD disks come in 93-GiB units; the image plus caches fit comfortably
# Create and delete wait for the operation; deleting a running VM first drains it (about 60 s).
OPERATION_TIMEOUT_SECONDS = 300
USAGE_QUOTE_SECONDS = 30  # a price quote may count a site's VMs this stale; a launch never does
# Storm guard (docs/nebius-spot-serving.md §6).
SITE_STORM = (2, 30 * 60, 2 * 3600)  # preemptions, within seconds, skip seconds
MODEL_STORM = (3, 60 * 60, 2 * 3600)
# In transit: a fresh VM reads STOPPED while Nebius still reconciles it (``_state``), and a
# stopping VM settles in STOPPED, the only state that means stopped or preempted.
STARTING_STATES = {"CREATING", "STARTING", "UPDATING", "STOPPING", ""}


class NebiusCli:
    """The ``nebius`` CLI as each site's profile, off the event loop."""

    async def call(self, *args, body=None, timeout_s=60, profile=""):
        from flash.providers.nebius.client import call

        return await asyncio.to_thread(call, *args, body=body, timeout_s=timeout_s, profile=profile)

    async def items(self, *args, profile=""):
        from flash.providers.nebius.client import items

        return await asyncio.to_thread(items, *args, profile=profile)

    async def pricing_policy(self, gpu, project, *, region, profile, max_price):
        from flash.providers.nebius.api import pricing_policy

        return await asyncio.to_thread(
            pricing_policy,
            gpu,
            project,
            region=region,
            deadline_at=time.time() + 120,
            profile=profile,
            max_price=max_price,
        )

    async def prices(self):
        """``{(region, platform): USD per GPU-hour}`` from Nebius's public Spot price list."""
        return await asyncio.to_thread(_live_prices)


def _live_prices():
    import httpx

    from flash.providers.nebius.prices import URL

    prices, token = {}, ""
    with httpx.Client(timeout=10) as client:
        for _ in range(20):
            response = client.get(URL, params={"pageToken": token, "pageSize": 100})
            response.raise_for_status()
            data = response.json()
            for item in data["items"]:
                price = item["price"]
                if str(price.get("currency", "USD")).upper() != "USD":
                    continue
                key = (item["region"], item["computeInstance"]["platform"])
                prices[key] = Decimal(str(price["value"]))
            token = data.get("nextPageToken", "")
            if not token:
                return prices
    raise RuntimeError("too many Nebius Spot price pages")


def bid_usd(live, cap):
    """The VM's max price: 1.2 x the live price rounded up to $0.06, never above the cap."""
    step = Decimal("0.06")
    bid = (Decimal(live) * Decimal("1.2") / step).to_integral_value(ROUND_CEILING) * step
    return min(Decimal(cap), bid)


def _labels(item):
    return (item.get("metadata") or {}).get("labels") or {}


def _state(item):
    """As ``providers.nebius.api._state``: a STOPPED VM still reconciling is in transit."""
    status = item.get("status") or {}
    state = str(status.get("state", "")).upper()
    return "STOPPING" if state == "STOPPED" and status.get("reconciling") else state


def _public_ip(item):
    for nic in (item.get("status") or {}).get("network_interfaces") or []:
        address = (nic.get("public_ip_address") or {}).get("address", "")
        if address:
            return address.split("/")[0]
    return ""


def _counted(record, model):
    """Whether a lease still holds (or may hold) a worker of ``model``."""
    return record["model"] == model and not (record.get("released") and record.get("gone"))


def _has_public_ip(item):
    if _public_ip(item):
        return True
    return any(
        "public_ip_address" in nic
        for nic in (item.get("spec") or {}).get("network_interfaces") or []
    )


class StormGuard:
    """Skips a site, or Spot for a model, after repeated preemptions (process-local)."""

    def __init__(self, *, clock=time.time):
        self.clock = clock
        self.sites = defaultdict(deque)
        self.models = defaultdict(deque)
        self.site_until, self.model_until = {}, {}

    def preempted(self, site, model):
        now = self.clock()
        for events, until, key, (count, window, skip) in (
            (self.sites[site], self.site_until, site, SITE_STORM),
            (self.models[model], self.model_until, model, MODEL_STORM),
        ):
            events.append(now)
            while events and now - events[0] > window:
                events.popleft()
            if len(events) >= count:
                until[key] = now + skip
                logger.warning("Nebius Spot storm guard: %s skipped for %ds", key, skip)

    def site_blocked(self, site):
        return self.site_until.get(site, 0) > self.clock()

    def model_blocked(self, model):
        return self.model_until.get(model, 0) > self.clock()


class NebiusFleet:
    provider = "nebius"

    def __init__(
        self, settings, ledger, environment, *, cli=None, clock=time.time, owner_label=OWNER_LABEL
    ):
        if environment not in {"main", "dev"}:
            raise ValueError("Nebius fleet must use the main or dev environment")
        if not owner_label.startswith(OWNER_LABEL):
            raise ValueError("Nebius serving owner label must start with flash-serving")
        self.settings, self.ledger, self.environment = settings, ledger, environment
        # A test fleet passes its own label: it then neither reaps nor is reaped by deployed hosts.
        self.owner_label = owner_label
        self.cli = cli or NebiusCli()
        self.clock = clock
        self.sites = {site.key: site for site in settings.sites}
        self.shared_capacity = None
        self.storm = StormGuard(clock=clock)
        self._refused = {}  # (site, gpu) -> skip until
        self._prices = (0.0, {})
        self._usage_cache = {}  # site -> (clock, usage or None), read by quotes only

    # ---- identity -------------------------------------------------------------------------------
    def name(self, owner):
        if not re.fullmatch(r"[0-9a-f]{32}", owner):
            raise ValueError("invalid serving replica owner")
        return f"flash-{self.environment}-{owner}"

    def labels(self, owner):
        return {
            "flash-owner": self.owner_label,
            "flash-environment": self.environment,
            "flash-replica": owner,
        }

    def owns(self, item, owner):
        return (item.get("metadata") or {}).get("name") == self.name(owner) and _labels(item) == {
            **_labels(item),
            **self.labels(owner),
        }

    def _ours(self, item):
        labels = _labels(item)
        return (
            labels.get("flash-owner") == self.owner_label
            and labels.get("flash-environment") == self.environment
        )

    # ---- placement --------------------------------------------------------------------------------
    async def _live_prices(self):
        fetched, prices = self._prices
        if self.clock() - fetched > PRICE_TTL_SECONDS or not prices:
            prices = await self.cli.prices()
            self._prices = (self.clock(), prices)
        return prices

    async def _list(self, site):
        return await self.cli.items(
            "compute", "instance", "list", "--parent-id", site.project_id, profile=site.profile
        )

    async def _site_usage(self, site):
        """(preemptible VMs, public IPs, Flash serving VMs) the site holds now."""
        live = [row for row in await self._list(site) if _state(row) != "DELETING"]
        preemptible = sum(
            1 for row in live if (row.get("spec") or {}).get("preemptible") is not None
        )
        public = sum(1 for row in live if _has_public_ip(row))
        # Every Flash serving VM (any environment or test) counts toward the site's serving cap.
        serving = sum(
            1 for row in live if str(_labels(row).get("flash-owner", "")).startswith(OWNER_LABEL)
        )
        return preemptible, public, serving

    async def _priced(self, model):
        """``[(price, site order, site, gpu)]`` at or under the cap, cheapest first."""
        gpus = gpus_for(model)
        if not gpus:
            raise NoCapacityError(f"no Spot class is approved for {model}")
        now = self.clock()
        self._refused = {key: until for key, until in self._refused.items() if until > now}
        try:
            prices = await self._live_prices()
        except Exception as exc:
            raise NoCapacityError(f"Nebius Spot prices unavailable: {exc!r}") from None
        priced = []
        for index, site in enumerate(self.sites.values()):
            if self.storm.site_blocked(site.key):
                continue
            for gpu in gpus:
                price = prices.get((site.region, SPOT_GPUS[gpu].platform_in(site.region)))
                if (
                    price is not None
                    and price <= self.settings.max_usd
                    and (site.key, gpu) not in self._refused
                ):
                    priced.append((price, index, site, gpu))
        return sorted(priced, key=lambda c: (c[0], c[1]))

    async def quote(self, model):
        """Cheapest Spot USD per GPU-hour a launch for ``model`` could get now, or None (no
        eligible site). Site usage up to ``USAGE_QUOTE_SECONDS`` old; a failed lookup raises."""
        if not gpus_for(model):
            return None
        try:
            candidates = await self._candidates(model, quoting=True)
        except NoCapacityError as exc:
            if "prices unavailable" in str(exc):
                raise
            return None
        return candidates[0][0]

    async def _usage(self, site, quoting):
        cached = self._usage_cache.get(site.key)
        if quoting and cached and self.clock() - cached[0] < USAGE_QUOTE_SECONDS:
            return cached[1]
        try:
            usage = await self._site_usage(site)
        except Exception as exc:
            logger.warning("Nebius site %s usage unavailable: %r", site.key, exc)
            usage = None
        self._usage_cache[site.key] = (self.clock(), usage)
        return usage

    async def _candidates(self, model, *, quoting=False):
        """Sites and classes a launch may use, cheapest first; ``quoting`` stops at the first."""
        usage = {}
        candidates = []
        for price, index, site, gpu in await self._priced(model):
            if site.key not in usage:
                usage[site.key] = await self._usage(site, quoting)
            if usage[site.key] is None:
                if quoting:  # unknown, not full: a quote must not skip a cheaper site
                    raise RuntimeError(f"Nebius site {site.key} usage unavailable")
                continue
            preemptible, public, serving = usage[site.key]
            if site.preemptible_vm_limit is not None and (
                preemptible + 1 > site.preemptible_vm_limit - site.training_reserve
            ):
                continue
            if serving >= site.serving_vm_limit:
                continue
            if site.public_ip_limit is not None and public >= site.public_ip_limit:
                continue
            candidates.append((price, index, site, gpu))
            if quoting:
                break
        if not candidates:
            raise NoCapacityError(
                f"no Nebius Spot site for {model} within ${self.settings.max_usd}/h"
            )
        return candidates

    def _body(self, owner, site, gpu, policy_id, user_data):
        shape = SPOT_GPUS[gpu]
        name = self.name(owner)
        spec = {
            "resources": {"platform": shape.platform_in(site.region), "preset": shape.preset(1)},
            "boot_disk": {
                "attach_mode": "READ_WRITE",
                "managed_disk": {
                    "name": name + "-boot",
                    "spec": {
                        "type": "NETWORK_SSD_NON_REPLICATED",
                        "size_gibibytes": BOOT_DISK_GIB,
                        "source_image_id": site.image_id,
                    },
                },
            },
            "network_interfaces": [
                {
                    "name": "eth0",
                    "subnet_id": site.subnet_id,
                    "ip_address": {},
                    # The router dials the worker: it needs a public IPv4.
                    "public_ip_address": {},
                }
            ],
            "recovery_policy": "FAIL",
            "preemptible": {"on_preemption": "STOP"},
            "spot_pricing_policy": {"id": policy_id},
            "cloud_init_user_data": user_data,
        }
        if site.filesystem_id:
            spec["filesystems"] = [
                {
                    "attach_mode": "READ_WRITE",
                    "mount_tag": CACHE_MOUNT_TAG,
                    "existing_filesystem": {"id": site.filesystem_id},
                }
            ]
        return {
            "metadata": {"parent_id": site.project_id, "name": name, "labels": self.labels(owner)},
            "spec": spec,
        }

    # ---- lifecycle --------------------------------------------------------------------------------
    async def running_price(self, model):
        """Cheapest current Spot USD per GPU-hour among ``model``'s unreleased workers (the live
        price of each one's region and class, which is what it bills), or None."""
        workers = [
            record
            async for _owner, record in self.ledger.items()
            if record["model"] == model and not record.get("released")
        ]
        if not workers:
            return None
        prices = await self._live_prices()
        current = []
        for record in workers:
            site, gpu = self.sites.get(record.get("site")), record.get("spot_gpu")
            live = (
                prices.get((site.region, SPOT_GPUS[gpu].platform_in(site.region)))
                if site is not None and gpu in SPOT_GPUS
                else None
            )
            current.append(live if live is not None else Decimal(record["live_usd"]))
        return min(current)

    async def allocations(self, model, revision):
        """(allocated, occupied by ``revision``) for the shared capacity check."""
        allocated = occupied = 0
        async for _owner, record in self.ledger.items():  # noqa: PERF102 - async ledger
            if _counted(record, model):
                allocated += 1
                occupied += record["revision"] == revision
        return allocated, occupied

    async def launch(self, owner, model, user_data, revision, *, checked=False, below=None):
        """Create a Spot worker; ``user_data(site)`` renders its cloud-init for the chosen site.
        ``below``: only sites priced under it (a cheaper alternative), so a refused cheap site
        never turns into a dearer Spot worker."""
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Nebius launch requires a source revision")
        name = self.name(owner)
        previous = await self.ledger.get(owner)
        if previous is not None:
            if (
                previous["model"] != model
                or previous["revision"] != revision
                or previous.get("released")
            ):
                raise ValueError("serving owner already used")
            return await self.inspect(owner)
        if not checked:
            allocated, occupied = await self.allocations(model, revision)
            if self.shared_capacity is not None:
                await self.shared_capacity.before_launch(model, revision, allocated)
            if occupied >= capacity_for(model, "lambda")[1]:
                raise NoCapacityError("model/release replica limit reached; pending cleanup")
        for price, _index, site, gpu in await self._candidates(model):
            if below is not None and price >= below:
                break  # cheapest first: every remaining site costs at least as much
            bid = bid_usd(price, self.settings.max_usd)
            try:
                policy = await self.cli.pricing_policy(
                    gpu, site.project_id, region=site.region, profile=site.profile, max_price=bid
                )
            except Exception as exc:
                logger.warning("Nebius %s %s pricing policy failed: %r", site.key, gpu, exc)
                self._refused[(site.key, gpu)] = self.clock() + REFUSAL_SKIP_SECONDS
                continue
            record = {
                "provider": self.provider,
                "site": site.key,
                "gpu": None,
                "spot_gpu": gpu,
                "model": model,
                "revision": revision,
                "created": self.clock(),
                "heartbeat": self.clock(),
                "instance_id": None,
                "name": name,
                "live_usd": str(price),
                "bid_usd": str(bid),
            }
            await self.ledger.put(owner, record)
            # A failure after this write must never cause a blind second create.
            body = self._body(owner, site, gpu, policy, user_data(site))
            try:
                result = await self.cli.call(
                    "compute",
                    "instance",
                    "create",
                    body=body,
                    timeout_s=OPERATION_TIMEOUT_SECONDS,
                    profile=site.profile,
                )
            except NebiusApiError as exc:
                if exc.code in {"ResourceExhausted", "FailedPrecondition", "PermissionDenied"}:
                    # A definitive refusal provisions nothing: try the next site.
                    await self.ledger.delete(owner)
                    self._refused[(site.key, gpu)] = self.clock() + REFUSAL_SKIP_SECONDS
                    logger.warning("Nebius %s refused %s (%s)", site.key, gpu, exc.code or "?")
                    continue
                raise  # ambiguous: the record stays for reconciliation
            instance_id = _resource_id(result)
            if instance_id:
                record["instance_id"] = instance_id
                await self.ledger.put(owner, record)
            logger.info(
                "Nebius %s %s worker %s created at $%s/h (bid $%s)",
                site.key,
                gpu,
                owner,
                price,
                bid,
            )
            return {"id": instance_id, "status": "booting", "site": site.key}
        raise NoCapacityError(f"every Nebius Spot site refused {model}")

    async def _find(self, owner, record):
        site = self.sites.get(record["site"])
        if site is None:
            raise RuntimeError(f"Nebius site {record['site']} is no longer configured")
        if record.get("instance_id"):
            try:
                item = await self.cli.call(
                    "compute",
                    "instance",
                    "get",
                    "--id",
                    record["instance_id"],
                    profile=site.profile,
                )
            except NebiusApiError as exc:
                if exc.code == "NotFound":
                    return None
                raise
            if not self.owns(item, owner):
                raise RuntimeError("Nebius instance ownership mismatch")
            return item
        found = [row for row in await self._list(site) if self.owns(row, owner)]
        if len(found) > 1:
            raise RuntimeError("duplicate Nebius ownership")
        if found:
            record["instance_id"] = found[0]["metadata"]["id"]
            await self.ledger.put(owner, record)
            return found[0]
        return None

    def _note_preemption(self, owner, record):
        # ``ever_ready``, not ``ready_at``: a failed heartbeat clears readiness before the stop
        # is seen, and that preemption must still count for the storm guard.
        if (record.get("ever_ready") or record.get("ready_at")) and not record.get("preempted"):
            record["preempted"] = self.clock()
            self.storm.preempted(record["site"], record["model"])
            logger.warning("Nebius %s worker %s preempted", record["site"], owner)
            return True
        return False

    async def inspect(self, owner):
        record = await self.ledger.get(owner)
        if record is None or record.get("released"):
            raise RuntimeError("serving replica has no live ownership lease")
        item = await self._find(owner, record)
        if item is None:
            if record.get("instance_id"):
                return {"status": "terminated"}
            return {"status": "pending"}
        state = _state(item)
        instance = {"id": item["metadata"]["id"], "state": state}
        if state == "RUNNING":
            return {**instance, "status": "active", "ip": _public_ip(item)}
        if state in STARTING_STATES:
            return {**instance, "status": "booting"}
        if state == "STOPPED" and self._note_preemption(owner, record):
            await self.ledger.put(owner, record)
        return {**instance, "status": "terminated"}

    async def heartbeat(self, owner, health=None):
        self.name(owner)
        record = await self.ledger.get(owner)
        if record is None or record.get("released"):
            raise RuntimeError("serving replica lease has been released")
        record["heartbeat"] = self.clock()
        ready = bool(
            health
            and health.get("ok") is True
            and health.get("base_model") == record["model"]
            and health.get("deployment_sha") == record["revision"]
            and health.get("configured_gpu") in placements(record["model"])
        )
        record["ready_at"] = self.clock() if ready else 0
        record["gpu"] = health.get("configured_gpu") if ready else None
        if ready:
            record["ever_ready"] = True
        if health and health.get("draining"):
            record["draining"] = True  # a preemption notice (SIGTERM), counted at release
        await self.ledger.put(owner, record)

    async def _delete(self, site, instance_id):
        delete = ("compute", "instance", "delete", "--id", instance_id)
        try:
            await self.cli.call(*delete, timeout_s=OPERATION_TIMEOUT_SECONDS, profile=site.profile)
        except NebiusApiError as exc:
            if exc.code != "NotFound":
                raise

    async def release(self, owner):
        self.name(owner)
        record = await self.ledger.get(owner)
        if record is None:
            return
        record["released"] = True
        await self.ledger.put(owner, record)
        # By ownership, so a create whose response was lost is found and deleted too.
        item = await self._find(owner, record)
        stopping = item is not None and _state(item) in {"STOPPING", "STOPPED"}
        if (record.get("draining") or stopping) and self._note_preemption(owner, record):
            # Let go after a preemption notice (drained first): the storm guard still counts it.
            await self.ledger.put(owner, record)
        site = self.sites.get(record["site"])
        if item is not None and site is not None and _state(item) != "DELETING":
            await self._delete(site, item["metadata"]["id"])

    async def reap(self):
        """Release lapsed or preempted leases and delete their VMs and any unrecorded VM of ours."""
        listed = {}
        for site in self.sites.values():
            try:
                listed[site.key] = [row for row in await self._list(site) if self._ours(row)]
            except Exception as exc:
                logger.warning("Nebius site %s listing failed: %r", site.key, exc)
        records = {owner: record async for owner, record in self.ledger.items()}
        count, now = 0, self.clock()
        for owner, record in records.items():
            if record.get("site") not in self.sites:
                if not record.get("released"):
                    logger.error(
                        "Nebius worker %s is in unconfigured site %s", owner, record["site"]
                    )
                continue
            rows = listed.get(record["site"])
            if rows is None:
                continue  # listing failed: decide next time
            owned = [row for row in rows if self.owns(row, owner)]
            if any(_state(row) == "STOPPED" for row in owned) and not record.get("released"):
                self._note_preemption(owner, record)  # its next heartbeat sees the release
                record["released"] = True
            elif now - record["heartbeat"] > LEASE_SECONDS:
                record["released"] = True
            if not record.get("released"):
                continue
            if not owned:
                if now - record["heartbeat"] > 86400:
                    await self.ledger.delete(owner)
                    continue
                record["gone"] = True
            await self.ledger.put(owner, record)
            for row in owned:
                if _state(row) != "DELETING":
                    await self._delete(self.sites[record["site"]], row["metadata"]["id"])
            count += bool(owned)
        names = {self.name(owner) for owner in records}
        for key, rows in listed.items():
            for row in rows:
                if row["metadata"].get("name") not in names and _state(row) != "DELETING":
                    logger.warning(
                        "Deleting unrecorded Nebius serving VM %s", row["metadata"]["id"]
                    )
                    await self._delete(self.sites[key], row["metadata"]["id"])
                    count += 1
        return {"expired_owners": count}

    async def allocated_count(self, model, *, exclude_revision=None):
        count = 0
        async for _owner, record in self.ledger.items():  # noqa: PERF102 - async ledger
            count += _counted(record, model) and record["revision"] != exclude_revision
        return count

    async def ready_count(self, model, *, revision=None):
        count, fresh = 0, self.clock() - 90
        async for _owner, record in self.ledger.items():  # noqa: PERF102 - async ledger
            count += (
                record["model"] == model
                and revision in (None, record["revision"])
                and not record.get("released")
                and record.get("ready_at", 0) > max(0, fresh)
                and record.get("gpu") in placements(model)
            )
        return count


def _resource_id(result):
    if not isinstance(result, dict):
        return None
    return (
        result.get("resource_id")
        or (result.get("metadata") or {}).get("id")
        or (result.get("resource") or {}).get("metadata", {}).get("id")
    )
