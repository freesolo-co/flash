"""Live check: one Flash serving worker on a Nebius Spot GPU, driven through the real transport.

Runs where the ``nebius`` CLI profiles live (the Flash control-plane container). State (instance
id, worker TLS pin and token) is kept in ``--state`` so the steps can run separately:

  launch   create the Spot VM (public IP, standard serving cloud-init, label flash-owner=flash-serving-test)
  wait     poll until the worker answers /health with the model loaded
  probe    /generate and /stream through WorkerTransport, with timings
  preempt  start a long stream, stop the VM mid-stream (the preemption path), report what the client saw
  delete   delete the VM
"""

import argparse
import asyncio
import itertools
import json
import re
import time
import uuid
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import httpx

from flash.providers.nebius import api
from flash.providers.nebius.client import call
from flash.providers.nebius.prices import URL as PRICES_URL
from flash.providers.nebius.pricing import SPOT_GPUS
from flash.serving.lambda_cloud.bootstrap import identity, user_data
from flash.serving.lambda_cloud.transport import WorkerTransport

MODEL = "Qwen/Qwen3.5-9B-Base"
CAP_USD = Decimal("2.00")
MOUNT_WAIT = re.compile(
    r"for attempt in \$\(seq 1 60\); do\n    mountpoint.*?\nmountpoint -q /data/hosting-cache\n",
    re.S,
)


def live_price(region, platform):
    token = ""
    with httpx.Client(timeout=10) as client:
        for _ in range(20):
            data = client.get(PRICES_URL, params={"pageToken": token, "pageSize": 100}).json()
            for item in data["items"]:
                if item["region"] == region and item["computeInstance"]["platform"] == platform:
                    return Decimal(str(item["price"]["value"]))
            token = data.get("nextPageToken", "")
            if not token:
                break
    raise SystemExit(f"no live Spot price for {platform} in {region}")


def nebius_user_data(revision, tls):
    text = user_data(MODEL, revision, {}, tls)
    head, body = text.split("\n", 1)
    payload = json.loads(body)
    import base64

    for item in payload["write_files"]:
        if item["path"].endswith("setup.sh"):
            script = base64.b64decode(item["content"]).decode()
            patched, count = MOUNT_WAIT.subn("mkdir -p /data/hosting-cache\n", script)
            if count != 1:
                raise SystemExit("could not replace the Lambda filesystem wait")
            patched = patched.replace(
                "docker run -d --restart unless-stopped --name flash-worker",
                "docker run -d --restart unless-stopped --stop-timeout 55 --name flash-worker",
            )
            item["content"] = base64.b64encode(patched.encode()).decode()
    return head + "\n" + json.dumps(payload)


def launch(args, state):
    gpu = SPOT_GPUS[args.gpu]
    platform = gpu.platform_in(args.region)
    price = live_price(args.region, platform)
    bid = min(
        CAP_USD,
        (price * Decimal("1.2") / Decimal("0.06")).to_integral_value(ROUND_CEILING)
        * Decimal("0.06"),
    )
    print(f"live {platform} {args.region}: ${price}/h, bid ${bid}")
    if price > CAP_USD:
        raise SystemExit("live price above the cap")
    tls = identity()
    policy = api.pricing_policy(
        args.gpu,
        args.project,
        region=args.region,
        deadline_at=time.time() + 120,
        profile=args.profile,
        max_price=bid,
    )
    name = f"flash-serving-test-{uuid.uuid4().hex[:12]}"
    config = type(
        "C", (), {"project_id": args.project, "subnet_id": args.subnet, "image_id": args.image}
    )
    body = api._instance_body(
        name=name,
        labels={"flash-owner": "flash-serving-test", "flash-environment": "dev"},
        config=config,
        platform=platform,
        preset=gpu.preset(1),
        disk_gb=279,
        policy_id=policy,
        user_data=nebius_user_data(args.revision, tls),
        public_ip=True,
    )
    started = time.time()
    # Record the identity first: if the create's response is lost, ``delete`` still finds the VM
    # by name (training's cleanup never matches the flash-serving-test label).
    state.update(
        instance_id=None,
        name=name,
        tls=tls,
        profile=args.profile,
        project=args.project,
        region=args.region,
        gpu=args.gpu,
        bid=str(bid),
        live=str(price),
        created=started,
    )
    save_state(args, state)
    instance_id = None
    try:
        result = call(
            "compute", "instance", "create", body=body, timeout_s=300, profile=args.profile
        )
        instance_id = result.get("resource_id") or result.get("metadata", {}).get("id")
    finally:
        instance_id = instance_id or find_by_name(state)
        state["instance_id"] = instance_id
        save_state(args, state)
    print(f"created {name} {instance_id} in {time.time() - started:.0f}s")


def instance(state):
    return call(
        "compute", "instance", "get", "--id", state["instance_id"], profile=state["profile"]
    )


def address(item):
    for nic in item.get("status", {}).get("network_interfaces", []):
        ip = (nic.get("public_ip_address") or {}).get("address", "")
        if ip:
            return ip.split("/")[0]
    return ""


async def wait(args, state):
    deadline = time.time() + args.timeout
    transport = None
    while time.time() < deadline:
        item = instance(state)
        vm_state = item.get("status", {}).get("state")
        ip = address(item)
        if ip and transport is None:
            state["ip"] = ip
            transport = WorkerTransport(ip, state["tls"])
            print(f"{time.time() - state['created']:.0f}s VM {vm_state} ip {ip}")
        if transport is not None:
            try:
                health = await transport.call("/health")
                print(f"{time.time() - state['created']:.0f}s health {json.dumps(health)[:300]}")
                if health.get("ok") or health.get("status") == "ok" or health.get("engine_alive"):
                    state["ready_s"] = time.time() - state["created"]
                    print(f"READY after {state['ready_s']:.0f}s")
                    return
            except Exception as exc:
                print(
                    f"{time.time() - state['created']:.0f}s {vm_state} health: {type(exc).__name__}: {str(exc)[:120]}"
                )
        else:
            print(f"{time.time() - state['created']:.0f}s VM {vm_state}")
        await asyncio.sleep(20)
    raise SystemExit("worker never became ready")


def request(prompt, max_tokens, *, stream=False):
    generation_id = f"nebius-live-{uuid.uuid4().hex}"
    return {
        "payload": {
            "model_id": MODEL,
            "generation_id": generation_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        },
        "record": {
            "model_id": MODEL,
            "repo_id": MODEL,
            "base_model": MODEL,
            "serve_base_model": True,
            "thinking": False,
            "status": "ready",
        },
        "expected_checkpoint": None,
        "generation_id": generation_id,
    }


async def probe(args, state):
    transport = WorkerTransport(state["ip"], state["tls"])
    health = await transport.call("/health")
    print("health", json.dumps(health)[:400])
    started = time.perf_counter()
    result = await transport.call("/generate", request("The capital of France is", 32))
    print(
        f"generate {time.perf_counter() - started:.2f}s: {result.get('text')!r} "
        f"tokens={result.get('completion_tokens')}"
    )
    started, first, count, text = time.perf_counter(), None, 0, ""
    async for event in transport.stream(
        request("Write a short story about a lighthouse keeper.", 256)
    ):
        if event.get("type") == "delta":
            first = first or time.perf_counter() - started
            count += len(event.get("token_ids", []))
            text += event.get("text", "")
    total = time.perf_counter() - started
    print(
        f"stream ttft {first:.3f}s, {count} tokens in {total:.2f}s ({count / (total - first):.0f} tok/s)"
    )
    print(f"text: {text[:200]!r}")
    await transport.aclose()


async def preempt(args, state):
    transport = WorkerTransport(state["ip"], state["tls"])
    events, started, stop_at = [], time.perf_counter(), None
    outcome = "completed"

    async def stop_vm():
        nonlocal stop_at
        await asyncio.sleep(args.after)
        stop_at = time.perf_counter() - started
        print(f"{stop_at:.1f}s: stopping VM (preemption path: ACPI shutdown)")
        await asyncio.to_thread(
            call,
            "compute",
            "instance",
            "stop",
            "--id",
            state["instance_id"],
            timeout_s=300,
            profile=state["profile"],
        )
        print(f"{time.perf_counter() - started:.1f}s: stop returned")

    stopper = asyncio.create_task(stop_vm())
    tokens = 0
    try:
        async for event in transport.stream(
            request("Write a very long, detailed history of the Roman Empire.", 4000)
        ):
            if event.get("type") == "delta":
                tokens += len(event.get("token_ids", []))
            events.append((round(time.perf_counter() - started, 2), event.get("type")))
    except Exception as exc:
        outcome = f"{type(exc).__name__}: {exc} (retryable={getattr(exc, 'retryable', None)}, status={getattr(exc, 'status_code', None)})"
    ended = time.perf_counter() - started
    print(f"stream ended at {ended:.1f}s after {tokens} tokens; last events {events[-3:]}")
    print(f"client outcome: {outcome}")
    if stop_at is not None:
        print(f"stream lasted {ended - stop_at:.1f}s after the stop request")
    await stopper
    await transport.aclose()


async def resume(args, states):
    """Stream through the real router (VmEnginePool) over two live workers; preempt the first."""
    import logging
    from types import SimpleNamespace

    from flash.serving.vm import host as host_module
    from flash.serving.vm.lambda_pool import Replica

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    first, second = states
    pool = host_module.VmEnginePool(
        environment="dev",
        revision="0" * 40,
        credentials={},
        database_path=f"/tmp/nst/router-{uuid.uuid4().hex[:6]}.db",
        lambda_control=False,
        deepseek_scaler=False,
        modal_engine=lambda model: (_ for _ in ()).throw(RuntimeError("no Modal in this test")),
        deepinfer=SimpleNamespace(aclose=lambda: None),
    )

    async def choose(model):
        return "lambda"

    pool.selection.choose = choose
    lambda_pool = pool.pools[MODEL]
    replicas = {}
    for name, state in (("A", first), ("B", second)):
        replica = Replica(name, MODEL, "0" * 40, state["tls"])
        replica.ready = replica.launched = True
        replica.transport = WorkerTransport(state["ip"], state["tls"])
        lambda_pool.replicas[name] = replicas[name] = replica
    replicas["B"].in_flight = 1  # the stream starts on A
    # A base model keeps counting until max_tokens, so the stream outlives the drain grace.
    body = request("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,", args.max_tokens)
    pool._body = lambda payload, record, checkpoint: body

    started = time.perf_counter()
    stamp = lambda: round(time.perf_counter() - started, 1)  # noqa: E731
    stop_at, health_log = None, []

    async def preempt_first():
        nonlocal stop_at
        await asyncio.sleep(args.after)
        replicas["B"].in_flight = 0
        stop_at = stamp()
        print(f"{stop_at}s: stopping A (Nebius stop = ACPI shutdown, the preemption path)")
        await asyncio.to_thread(
            call,
            "compute",
            "instance",
            "delete" if args.kill else "stop",
            "--id",
            first["instance_id"],
            timeout_s=300,
            profile=first["profile"],
        )
        print(f"{stamp()}s: A stop returned")

    async def watch_first():
        probe = WorkerTransport(first["ip"], first["tls"])
        while True:
            try:
                async with asyncio.timeout(3):
                    health = await probe.call("/health")
                health_log.append((stamp(), "draining" if health.get("draining") else "serving"))
            except Exception as exc:
                health_log.append((stamp(), type(exc).__name__))
            await asyncio.sleep(1)

    preempt, watch = asyncio.create_task(preempt_first()), asyncio.create_task(watch_first())
    events, outcome, owners_text = [], "completed", {"before": "", "after": ""}
    try:
        async for event in pool.stream_generate(
            MODEL, SimpleNamespace(generation_id=body["generation_id"]), None
        ):
            events.append((stamp(), event))
            if event.get("type") == "delta":
                owners_text["before" if stop_at is None else "after"] += event.get("text", "")
    except Exception as exc:
        outcome = f"CLIENT ERROR {type(exc).__name__}: {exc}"
    watch.cancel()
    await preempt
    kinds = [e.get("type") for _, e in events]
    deltas = [(t, e) for t, e in events if e.get("type") == "delta"]
    gaps = [round(b[0] - a[0], 1) for a, b in itertools.pairwise(deltas)]
    final = events[-1][1] if events else {}
    text = "".join(e.get("text", "") for _, e in deltas)
    transitions = [h for i, h in enumerate(health_log) if i == 0 or h[1] != health_log[i - 1][1]]
    print(f"client outcome: {outcome}")
    print(
        f"events: {len(events)} ({kinds.count('ready')} ready, {kinds.count('delta')} delta, "
        f"final={kinds[-1:] == ['final']})"
    )
    print(f"A /health transitions: {transitions}")
    print(
        f"largest pause between deltas: {max(gaps) if gaps else None}s at "
        f"{deltas[gaps.index(max(gaps)) + 1][0] if gaps else None}s"
    )
    print(
        f"final: finish={final.get('choices', [{}])[0].get('finish_reason')} prompt_tokens="
        f"{final.get('prompt_tokens')} completion_tokens={final.get('completion_tokens')} "
        f"delta tokens={sum(len(e.get('token_ids') or []) for _, e in deltas)}"
    )
    print(f"final text == streamed text: {final.get('choices', [{}])[0].get('text') == text}")
    numbers = [int(n) for n in re.findall(r"\d+", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12," + text)]
    breaks = [(a, b) for a, b in itertools.pairwise(numbers) if b != a + 1]
    print(
        f"counted 1..{numbers[-1] if numbers else None}: {len(numbers)} numbers, breaks in the sequence: {breaks[:5]}"
    )
    seam = len(owners_text["before"])
    print(
        f"text around the stop request: ...{text[max(0, seam - 150) : seam]!r} || {text[seam : seam + 150]!r}..."
    )
    for replica in replicas.values():
        await replica.transport.aclose()


async def fleet(args, state):
    """The real NebiusFleet: place, launch, inspect, serve, preempt (stop), inspect, reap."""
    import os

    from flash.serving.nebius_cloud import config as spot_config
    from flash.serving.nebius_cloud.bootstrap import worker_user_data
    from flash.serving.nebius_cloud.fleet import NebiusFleet
    from flash.serving.vm.ledger import SqliteLedger, open_database

    accounts = json.loads(os.environ["FLASH_NEBIUS_ACCOUNTS"])
    sites = {}
    for account in ("second", "third"):
        entry = accounts[account]
        regions = {}
        for region in ("us-central1", "eu-north1", "eu-west1"):
            config = entry["regions"].get(region)
            if config:
                regions[region] = {
                    key: config[key] for key in ("project_id", "subnet_id", "image_id")
                } | {"preemptible_vm_limit": config["preemptible_vm_limit"], "public_ip_limit": 10}
        sites[account] = {
            "profile": entry["profile"],
            "tenant_id": entry["tenant_id"],
            "regions": regions,
        }
    settings = spot_config.Settings(mode="serve", sites=spot_config.parse_sites(json.dumps(sites)))
    print("site order:", [site.key for site in settings.sites])
    ledger = SqliteLedger(
        open_database(f"/tmp/nst/fleet-{uuid.uuid4().hex[:6]}.db"), "nebius_leases"
    )
    # Its own owner label: the test's reap sees only its VM, and deployed hosts never see it.
    spot = NebiusFleet(settings, ledger, "dev", owner_label="flash-serving-test")
    candidates = await spot._candidates(MODEL)
    print(
        "candidates:",
        [
            (c[0].key if hasattr(c[0], "key") else c[0], *c[1:]) if isinstance(c, tuple) else c
            for c in candidates
        ][:6],
    )
    owner, tls = uuid.uuid4().hex, identity()
    state.update(owner=owner, tls=tls)
    started = time.time()
    result = await spot.launch(
        owner,
        MODEL,
        lambda site: worker_user_data(MODEL, args.revision, {}, tls, site),
        args.revision,
    )
    record = await ledger.get(owner)
    print(
        f"launch -> {result} in {time.time() - started:.0f}s; record site={record.get('site')} gpu={record.get('gpu')} bid={record.get('bid_usd')} id={record.get('instance_id')}"
    )
    state.update(
        instance_id=record.get("instance_id"),
        profile=next(s.profile for s in settings.sites if s.key == record.get("site")),
    )
    transport = None
    while time.time() - started < args.timeout:
        info = await spot.inspect(owner)
        if info.get("ip") and transport is None:
            transport = WorkerTransport(info["ip"], tls)
            state["ip"] = info["ip"]
        if transport is not None:
            try:
                health = await transport.call("/health")
                if health.get("ok"):
                    print(
                        f"{time.time() - started:.0f}s worker ready ({info['status']}, {info['ip']})"
                    )
                    break
            except Exception:
                pass
        await asyncio.sleep(20)
    else:
        raise SystemExit("fleet worker never became ready")
    await spot.heartbeat(owner, health)
    print("allocated", await spot.allocated_count(MODEL), "ready", await spot.ready_count(MODEL))
    count = 0
    async for event in transport.stream(request("The three primary colors are", 48)):
        count += len(event.get("token_ids") or [])
    print(f"served a stream of {count} tokens through the fleet's worker")
    print("simulating preemption: stop")
    await asyncio.to_thread(
        call,
        "compute",
        "instance",
        "stop",
        "--id",
        state["instance_id"],
        timeout_s=300,
        profile=state["profile"],
    )
    print("inspect after stop ->", (await spot.inspect(owner)).get("status"))
    await spot.reap()
    gone = time.time() + 300
    while time.time() < gone:
        try:
            item = await asyncio.to_thread(
                call,
                "compute",
                "instance",
                "get",
                "--id",
                state["instance_id"],
                profile=state["profile"],
            )
            print("after reap:", item.get("status", {}).get("state"))
        except Exception as exc:
            print("after reap: VM gone", type(exc).__name__)
            break
        await asyncio.sleep(15)
        await spot.reap()
    await transport.aclose()


def find_by_name(state):
    """The VM's id by its recorded name, or None if Nebius never created it."""
    try:
        item = call(
            "compute",
            "instance",
            "get-by-name",
            "--parent-id",
            state["project"],
            "--name",
            state["name"],
            profile=state["profile"],
        )
    except Exception:
        return None
    return item.get("metadata", {}).get("id")


def save_state(args, state):
    path = Path(args.state)
    path.write_text(json.dumps(state))
    path.chmod(0o600)


def delete(args, state):
    instance_id = state.get("instance_id") or find_by_name(state)
    if not instance_id:
        print("no VM named", state.get("name"))
        return
    call(
        "compute",
        "instance",
        "delete",
        "--id",
        instance_id,
        timeout_s=300,
        profile=state["profile"],
    )
    print("deleted", instance_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["launch", "wait", "probe", "preempt", "resume", "fleet", "delete", "show"]
    )
    parser.add_argument("--second", default="")
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--kill", action="store_true", help="delete instead of stop: no drain")
    parser.add_argument("--state", required=True)
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--profile", default="flash-2")
    parser.add_argument("--project", default="")
    parser.add_argument("--subnet", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--timeout", type=float, default=2400)
    parser.add_argument("--after", type=float, default=15)
    args = parser.parse_args()
    path = Path(args.state)
    state = json.loads(path.read_text()) if path.exists() else {}
    try:
        if args.step == "launch":
            launch(args, state)
        elif args.step == "wait":
            asyncio.run(wait(args, state))
        elif args.step == "probe":
            asyncio.run(probe(args, state))
        elif args.step == "preempt":
            asyncio.run(preempt(args, state))
        elif args.step == "fleet":
            asyncio.run(fleet(args, state))
        elif args.step == "resume":
            asyncio.run(resume(args, (state, json.loads(Path(args.second).read_text()))))
        elif args.step == "delete":
            delete(args, state)
        else:
            item = instance(state)
            print(json.dumps({"state": item.get("status", {}).get("state"), "ip": address(item)}))
    finally:
        save_state(args, state)


if __name__ == "__main__":
    main()
