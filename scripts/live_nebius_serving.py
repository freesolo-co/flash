"""Live check of Nebius Spot serving, end to end, on real VMs (docs/nebius-spot-serving.md).

Run in the Flash control-plane container (it has the ``nebius`` CLI profiles and
``FLASH_NEBIUS_ACCOUNTS``) from a source checkout at a pushed commit::

    python scripts/live_nebius_serving.py --revision <40-hex pushed sha>

1. ``NebiusFleet`` places and launches two 9B Base workers (label ``flash-serving-test``, so
   deployed hosts never touch them) and waits until both serve.
2. One worker answers a buffered and a streamed request (timings).
3. A long stream through the real router (``VmEnginePool``) runs on worker A; A is stopped
   mid-stream (the preemption path). The stream must continue on B with no client error and no gap.
4. The fleet must see A as preempted and ``reap`` must delete it.

Every VM it created is deleted at the end, whatever happened.
"""

import argparse
import asyncio
import itertools
import json
import os
import re
import time
import uuid
from types import SimpleNamespace

from flash.providers.nebius.client import call
from flash.serving.lambda_cloud.bootstrap import identity, user_data
from flash.serving.lambda_cloud.transport import WorkerTransport
from flash.serving.nebius_cloud import config as spot_config
from flash.serving.nebius_cloud.fleet import NebiusFleet
from flash.serving.vm import host as host_module
from flash.serving.vm.lambda_pool import Replica
from flash.serving.vm.ledger import SqliteLedger, open_database

MODEL = "Qwen/Qwen3.5-9B-Base"
COUNTING = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,"  # a base model keeps counting


def sites_from_training(accounts, wanted):
    """Serving sites built from training's ``FLASH_NEBIUS_ACCOUNTS`` for ``account/region`` keys."""
    sites = {}
    for key in wanted:
        account, region = key.split("/")
        entry, config = accounts[account], accounts[account]["regions"][region]
        site = sites.setdefault(
            account, {"profile": entry["profile"], "tenant_id": entry["tenant_id"], "regions": {}}
        )
        site["regions"][region] = {
            **{k: config[k] for k in ("project_id", "subnet_id", "image_id")},
            "preemptible_vm_limit": config["preemptible_vm_limit"],
            "public_ip_limit": 10,
        }
    return spot_config.parse_sites(json.dumps(sites))


def request(prompt, max_tokens):
    generation_id = f"nebius-live-{uuid.uuid4().hex}"
    record = {"model_id": MODEL, "repo_id": MODEL, "base_model": MODEL, "serve_base_model": True}
    return {
        "payload": {
            "model_id": MODEL,
            "generation_id": generation_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        },
        "record": {**record, "thinking": False, "status": "ready"},
        "expected_checkpoint": None,
        "generation_id": generation_id,
    }


async def launch_ready(spot, revision, boot_seconds):
    owner, tls, started = uuid.uuid4().hex, identity(), time.time()
    result = await spot.launch(
        owner,
        MODEL,
        lambda site: user_data(MODEL, revision, {}, tls, cache_mount="local"),
        revision,
    )
    print(f"{owner[:8]}: created on {result['site']} in {time.time() - started:.0f}s")
    transport = None
    while time.time() - started < boot_seconds:
        info = await spot.inspect(owner)
        if info.get("ip") and transport is None:
            transport = WorkerTransport(info["ip"], tls)
        if transport is not None:
            try:
                health = await transport.call("/health")
            except Exception:
                health = {}
            if health.get("ok"):
                await spot.heartbeat(owner, health)
                print(f"{owner[:8]}: serving at {info['ip']} after {time.time() - started:.0f}s")
                return owner, tls, transport
        await asyncio.sleep(20)
    raise RuntimeError(f"{owner[:8]} never became ready")


async def probe(transport):
    started = time.perf_counter()
    result = await transport.call("/generate", request("The capital of France is", 32))
    print(f"generate {time.perf_counter() - started:.2f}s: {result.get('text')!r}")
    started, first, count = time.perf_counter(), None, 0
    async for event in transport.stream(request("Write a story about a lighthouse.", 256)):
        if event.get("type") == "delta":
            first = first or time.perf_counter() - started
            count += len(event.get("token_ids") or [])
    total = time.perf_counter() - started
    print(f"stream: first token {first:.2f}s, {count / (total - first):.0f} tok/s")


def _router(workers, workdir):
    """The real router with workers A and B as its only (Lambda-path) replicas."""
    router = host_module.VmEnginePool(
        environment="dev",
        revision="0" * 40,
        credentials={},
        database_path=f"{workdir}/router-{uuid.uuid4().hex[:6]}.db",
        lambda_control=False,
        deepseek_scaler=False,
        modal_engine=lambda model: (_ for _ in ()).throw(RuntimeError("no Modal here")),
        deepinfer=SimpleNamespace(aclose=lambda: None),
    )

    async def lambda_only(model):
        return "lambda"

    router.selection.choose = lambda_only
    for name, (_, tls, transport) in zip("AB", workers, strict=True):
        replica = Replica(name, MODEL, "0" * 40, tls)
        replica.ready = replica.launched = True
        replica.transport = transport
        router.pools[MODEL].replicas[name] = replica
    return router


async def preempt_mid_stream(spot, workers, args):
    """Stream through the router on A, stop A mid-stream; True if the client saw one clean reply."""
    router = _router(workers, args.workdir)
    replicas = router.pools[MODEL].replicas
    replicas["B"].in_flight = 1  # the stream starts on A
    body = request(COUNTING, args.max_tokens)
    router._body = lambda payload, record, checkpoint: body
    record = await spot.ledger.get(workers[0][0])
    profile = spot.sites[record["site"]].profile

    async def stop_a():
        await asyncio.sleep(args.after)
        replicas["B"].in_flight = 0
        print(f"{time.perf_counter() - started:.1f}s: stopping A (the preemption path)")
        stop = ("compute", "instance", "stop", "--id", record["instance_id"])
        await asyncio.to_thread(call, *stop, timeout_s=300, profile=profile)

    started, deltas, outcome, final = time.perf_counter(), [], "completed", {}
    stopper = asyncio.create_task(stop_a())
    try:
        async for event in router.stream_generate(
            MODEL, SimpleNamespace(generation_id=body["generation_id"]), None
        ):
            if event.get("type") == "delta":
                deltas.append((time.perf_counter() - started, event))
            final = event
    except Exception as exc:
        outcome = f"CLIENT ERROR {type(exc).__name__}: {exc}"
    await stopper
    text = "".join(event.get("text", "") for _, event in deltas)
    gaps = [later[0] - earlier[0] for earlier, later in itertools.pairwise(deltas)]
    numbers = [int(n) for n in re.findall(r"\d+", COUNTING + text)]
    breaks = [(x, y) for x, y in itertools.pairwise(numbers) if y != x + 1]
    choice = (final.get("choices") or [{}])[0]
    print(f"client: {outcome}; largest pause {max(gaps, default=0):.1f}s")
    print(
        f"final: completion_tokens={final.get('completion_tokens')} of {args.max_tokens}, "
        f"text matches stream: {choice.get('text') == text}, counted to {numbers[-1]}, "
        f"breaks: {breaks[:3]}"
    )
    return outcome == "completed" and not breaks and choice.get("text") == text


async def main_async(args):
    accounts = json.loads(os.environ["FLASH_NEBIUS_ACCOUNTS"])
    sites = sites_from_training(accounts, args.sites.split(","))
    ledger = SqliteLedger(open_database(f"{args.workdir}/fleet.db"), "nebius_leases")
    spot = NebiusFleet(
        spot_config.Settings(mode="serve", sites=sites),
        ledger,
        "dev",
        owner_label="flash-serving-test",
    )
    workers = []
    try:
        # Settle both launches before anything else: cleanup must see every VM that was created.
        launched = await asyncio.gather(
            *(launch_ready(spot, args.revision, args.timeout) for _ in range(2)),
            return_exceptions=True,
        )
        workers = [w for w in launched if not isinstance(w, BaseException)]
        for failure in launched:
            if isinstance(failure, BaseException):
                raise failure
        await probe(workers[0][2])
        resumed = await preempt_mid_stream(spot, workers, args)
        preempted = workers[0][0]
        for _ in range(20):
            if (await spot.inspect(preempted))["status"] == "terminated":
                break
            await asyncio.sleep(15)
        await spot.reap()
        record = await spot.ledger.get(preempted)
        print(f"A: preempted={bool(record.get('preempted'))}, released={record['released']}")
        passed = resumed and bool(record.get("preempted")) and record["released"]
        print("LIVE CHECK", "PASSED" if passed else "FAILED")
        return 0 if passed else 1
    finally:
        for _, _, transport in workers:
            await transport.aclose()
        async for owner, _ in ledger.items():  # noqa: PERF102 - async ledger
            try:
                await spot.release(owner)  # deletes the VM by ownership
                print(f"{owner[:8]}: deleted")
            except Exception as exc:  # keep deleting the others; reap or an operator finishes it
                print(f"{owner[:8]}: DELETE FAILED, check Nebius: {exc!r}")


def main():
    parser = argparse.ArgumentParser(description="Live check of Nebius Spot serving.")
    parser.add_argument("--revision", required=True, help="pushed 40-hex commit the workers boot")
    parser.add_argument(
        "--sites",
        default="second/us-central1,third/us-central1,second/eu-north1,third/eu-north1",
        help="account/region keys from FLASH_NEBIUS_ACCOUNTS",
    )
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--after", type=float, default=5, help="seconds before stopping A")
    parser.add_argument("--timeout", type=float, default=2400, help="seconds to boot a worker")
    parser.add_argument("--workdir", default="/tmp")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
