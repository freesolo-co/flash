"""Compare Flash single-turn reward HTTP latency on loopback, without a model or GPU."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

from flash.engine.worker.train.rl.child.multiturn import post_json
from flash.engine.worker.train.rl.rollout import multi_turn

BASE = "95bef3599135303e08993befd0623bfd7dd784ec"


def _reference(path, expected):
    blob = subprocess.check_output(["git", "show", f"{BASE}:flash/engine/worker/train/{path}"])
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"unexpected {path} reference")
    module = ModuleType("reference")
    exec(compile(blob, path, "exec"), module.__dict__)
    return module


def reference_bridge():
    bridge = _reference(
        "rl/rollout/multi_turn.py",
        "6e3cac9935216541fefd629998eebf2ac0ee9c4252c4dcf84785bd1a1dc08f5f",
    )
    bridge.ScoreBatcher = _reference(
        "entry/score_batcher.py", "c57a762b74d85d40aad47722f6f8d757bd9fe9d13a5af8506f33dbac8689e3e9"
    ).ScoreBatcher
    return bridge


def measure(url, pool, count, gap_ms):
    def submit(i):
        payload = {"index": i, "solution_str": str(i * 3 + 1)}
        return post_json(url, "/score", payload, error_style="reward")["score"]

    start = time.perf_counter()
    futures = []
    for i in range(count):
        delay = start + i * gap_ms / 1000 - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        futures.append(pool.submit(submit, i))
    submitted = time.perf_counter()
    scores = [future.result(timeout=15) for future in futures]
    end = time.perf_counter()
    if scores != [4 * i + 1 for i in range(count)]:
        raise ValueError("wrong score or request mapping")
    return {"elapsed_ms": 1000 * (end - start), "tail_ms": 1000 * (end - submitted)}


def run_case(reference, count, gap_ms, sync, repeats, scorer_ms):
    bridges = {}
    calls = {"baseline": [], "candidate": []}
    samples = []

    def scorer(arm):
        def score(rows):
            calls[arm].append(len(rows))
            if scorer_ms:
                time.sleep(scorer_ms / 1000)
            return [idx + int(text) for idx, text in rows]

        return score

    try:
        for arm, bridge in (("baseline", reference), ("candidate", multi_turn)):
            options = {"generation_size": count} if sync and arm == "candidate" else {}
            bridges[arm] = bridge.start_reward_server(
                None, example_count=count, rollout_batch=count, score_batch=scorer(arm), **options
            )
        with ThreadPoolExecutor(max_workers=min(count, 64)) as pool:
            for trial in range(repeats + 1):
                for arm in reversed(bridges) if trial % 2 else bridges:
                    calls[arm].clear()
                    stats = measure(bridges[arm][1], pool, count, gap_ms)
                    if sum(calls[arm]) != count:
                        raise ValueError("lost or duplicated score")
                    if trial:
                        samples.append(
                            dict(arm=arm, trial=trial, batches=calls[arm].copy(), **stats)
                        )
    finally:
        for server, _ in bridges.values():
            server.shutdown()
    return {
        "requests": count,
        "gap_ms": gap_ms,
        "sync_generation": sync,
        "scorer_ms": scorer_ms,
        "samples": samples,
        "medians": {
            arm: {
                k: statistics.median(s[k] for s in samples if s["arm"] == arm)
                for k in ("elapsed_ms", "tail_ms")
            }
            for arm in bridges
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("choose an even number of alternating measured pairs >= 2")
    os.environ["no_proxy"] = "127.0.0.1"
    ref = reference_bridge()
    cases = [
        (8, 0, False, 0),  # asynchronous partial batch: negative control
        (8, 0, True, 0),
        (8, 25, True, 0),  # staggered completions, partial flush before the tail
        (16, 0, False, 0),
        (32, 0, True, 0),
        (128, 0, True, 0),
        (128, 0, True, 25),
        # A large generation need not saturate the pool: ~10 requests per grace period.
        (128, 10, False, 0),
        (128, 10, True, 0),
    ]
    results = [run_case(ref, n, gap, sync, args.repeats, cost) for n, gap, sync, cost in cases]
    print(json.dumps({"reference": BASE, "cases": results}, allow_nan=False))


if __name__ == "__main__":
    main()
