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
import json
import re
import time
import uuid
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import httpx

from flash.providers.nebius import api
from flash.providers.nebius.client import call
from flash.providers.nebius.pricing import SPOT_GPUS
from flash.providers.nebius.prices import URL as PRICES_URL
from flash.serving.lambda_cloud.bootstrap import identity, user_data
from flash.serving.lambda_cloud.transport import WorkerTransport

MODEL = "Qwen/Qwen3.5-9B-Base"
CAP_USD = Decimal("2.00")
MOUNT_WAIT = re.compile(r"for attempt in \$\(seq 1 60\); do\n    mountpoint.*?\nmountpoint -q /data/hosting-cache\n", re.S)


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
    bid = min(CAP_USD, (price * Decimal("1.2") / Decimal("0.06")).to_integral_value(ROUND_CEILING) * Decimal("0.06"))
    print(f"live {platform} {args.region}: ${price}/h, bid ${bid}")
    if price > CAP_USD:
        raise SystemExit("live price above the cap")
    tls = identity()
    policy = api.pricing_policy(
        args.gpu, args.project, region=args.region, deadline_at=time.time() + 120,
        profile=args.profile, max_price=bid,
    )
    name = f"flash-serving-test-{uuid.uuid4().hex[:12]}"
    config = type("C", (), {"project_id": args.project, "subnet_id": args.subnet, "image_id": args.image})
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
    result = call("compute", "instance", "create", body=body, timeout_s=300, profile=args.profile)
    instance_id = result.get("resource_id") or result.get("metadata", {}).get("id")
    if not instance_id:
        # the CLI returns the operation; find the VM by name
        rows = call("compute", "instance", "get-by-name", "--parent-id", args.project, "--name", name, profile=args.profile)
        instance_id = rows["metadata"]["id"]
    state.update(
        instance_id=instance_id, name=name, tls=tls, profile=args.profile, project=args.project,
        region=args.region, gpu=args.gpu, bid=str(bid), live=str(price), created=started,
    )
    print(f"created {name} {instance_id} in {time.time() - started:.0f}s")


def instance(state):
    return call("compute", "instance", "get", "--id", state["instance_id"], profile=state["profile"])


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
                print(f"{time.time() - state['created']:.0f}s {vm_state} health: {type(exc).__name__}: {str(exc)[:120]}")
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
            "model_id": MODEL, "repo_id": MODEL, "base_model": MODEL,
            "serve_base_model": True, "thinking": False, "status": "ready",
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
    print(f"generate {time.perf_counter() - started:.2f}s: {result.get('text')!r} "
          f"tokens={result.get('completion_tokens')}")
    started, first, count, text = time.perf_counter(), None, 0, ""
    async for event in transport.stream(request("Write a short story about a lighthouse keeper.", 256)):
        if event.get("type") == "delta":
            first = first or time.perf_counter() - started
            count += len(event.get("token_ids", []))
            text += event.get("text", "")
    total = time.perf_counter() - started
    print(f"stream ttft {first:.3f}s, {count} tokens in {total:.2f}s ({count / (total - first):.0f} tok/s)")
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
        await asyncio.to_thread(call, "compute", "instance", "stop", "--id", state["instance_id"],
                                timeout_s=300, profile=state["profile"])
        print(f"{time.perf_counter() - started:.1f}s: stop returned")

    stopper = asyncio.create_task(stop_vm())
    tokens = 0
    try:
        async for event in transport.stream(request("Write a very long, detailed history of the Roman Empire.", 4000)):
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


def delete(args, state):
    call("compute", "instance", "delete", "--id", state["instance_id"], timeout_s=300, profile=state["profile"])
    print("deleted", state["instance_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["launch", "wait", "probe", "preempt", "delete", "show"])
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
        elif args.step == "delete":
            delete(args, state)
        else:
            item = instance(state)
            print(json.dumps({"state": item.get("status", {}).get("state"), "ip": address(item)}))
    finally:
        path.write_text(json.dumps(state))
        path.chmod(0o600)


if __name__ == "__main__":
    main()
