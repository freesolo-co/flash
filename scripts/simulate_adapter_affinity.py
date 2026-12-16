"""Simulate adapter cache hits for the on-demand pool: least-loaded vs adapter affinity.

No GPUs, no network. Requests for ``--adapters`` checkpoints arrive as a Poisson stream with a
Zipf(``--zipf``) popularity mix (plus a ``--base-share`` of base-model requests, which carry no
adapter), run for an exponential time, and are placed on ``--workers`` workers by
``flash.serving.vm.affinity.Router`` either with no key (today's least-in-flight pool routing) or
with the checkpoint key (rendezvous + bounded load). Each worker models vLLM's two LoRA tiers as
LRUs: ``--gpu-loras`` GPU slots (``max_loras``) and ``--cpu-loras`` host-RAM entries
(``max_cpu_loras``), 16 / 64 on 9B Base. A dispatch is a GPU hit, a CPU hit (copy to GPU), or a
miss (load from disk).

Run: uv run python scripts/simulate_adapter_affinity.py [--workers 2,4,8] [--utilization 0.5]
"""

import argparse
import heapq
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

from flash.serving.vm.affinity import Router


@dataclass
class Worker:
    owner: str
    gpu_loras: int
    cpu_loras: int
    in_flight: int = 0
    peak: int = 0
    gpu: OrderedDict = field(default_factory=OrderedDict)
    cpu: OrderedDict = field(default_factory=OrderedDict)

    def touch(self, key):
        """Serve ``key``: return 'gpu', 'cpu' or 'miss' and update both LRUs."""
        tier = "gpu" if key in self.gpu else "cpu" if key in self.cpu else "miss"
        for cache, size in ((self.gpu, self.gpu_loras), (self.cpu, self.cpu_loras)):
            cache[key] = None
            cache.move_to_end(key)
            while len(cache) > size:
                cache.popitem(last=False)
        return tier


def zipf_weights(n, s):
    weights = [1 / (rank**s) for rank in range(1, n + 1)]
    total = sum(weights)
    return [w / total for w in weights]


def simulate(
    *,
    affinity,
    workers=4,
    adapters=200,
    zipf=1.1,
    requests=100_000,
    utilization=0.5,
    capacity=64,
    mean_seconds=5.0,
    base_share=0.1,
    gpu_loras=16,
    cpu_loras=64,
    seed=0,
):
    """Tier counts, rejections (no worker had room) and peak in-flight per worker."""
    rng = random.Random(seed)
    pool = [Worker(f"w{i:02d}", gpu_loras, cpu_loras) for i in range(workers)]
    router = Router()
    keys = [f"org/ckpt-{i}" for i in range(adapters)]
    weights = zipf_weights(adapters, zipf)
    rate = utilization * capacity * workers / mean_seconds  # Little's law
    now, done, tiers, rejected = 0.0, [], Counter(), 0
    for _ in range(requests):
        now += rng.expovariate(rate)
        while done and done[0][0] <= now:
            heapq.heappop(done)[2].in_flight -= 1
        key = None if rng.random() < base_share else rng.choices(keys, weights)[0]
        worker = router.choose(pool, capacity, key if affinity else None)
        if worker is None:
            rejected += 1
            continue
        if key is not None:
            tiers[worker.touch(key)] += 1
        worker.in_flight += 1
        worker.peak = max(worker.peak, worker.in_flight)
        heapq.heappush(done, (now + rng.expovariate(1 / mean_seconds), id(worker), worker))
    adapter_requests = sum(tiers.values())
    return {
        "gpu_hit": tiers["gpu"] / adapter_requests,
        "cpu_hit": tiers["cpu"] / adapter_requests,
        "miss": tiers["miss"] / adapter_requests,
        "rejected": rejected,
        "peak_in_flight": max(w.peak for w in pool),
        "spills": sum(router.spills.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", default="2,4,8")
    parser.add_argument("--adapters", type=int, default=200)
    parser.add_argument("--zipf", type=float, default=1.1)
    parser.add_argument("--requests", type=int, default=100_000)
    parser.add_argument("--utilization", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(
        f"{args.adapters} adapters, Zipf s={args.zipf}, {args.requests} requests, "
        f"utilization {args.utilization:.0%}, 16 GPU / 64 CPU LoRA slots, capacity 64"
    )
    header = "workers  policy         GPU hit  CPU hit  disk miss  peak in-flight  rejected"
    print(header)
    for n in (int(w) for w in args.workers.split(",")):
        for name, affinity in (("least-loaded", False), ("affinity", True)):
            r = simulate(
                affinity=affinity,
                workers=n,
                adapters=args.adapters,
                zipf=args.zipf,
                requests=args.requests,
                utilization=args.utilization,
                seed=args.seed,
            )
            print(
                f"{n:>7}  {name:<13} {r['gpu_hit']:>8.1%} {r['cpu_hit']:>8.1%} "
                f"{r['miss']:>10.1%} {r['peak_in_flight']:>15} {r['rejected']:>9}"
            )


if __name__ == "__main__":
    main()
