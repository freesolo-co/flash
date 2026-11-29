"""Offline replay of reserved 9B Base traffic against N simulated H100 slots.

Compares the load-unaware round-robin baseline (the router before load-aware routing replaced it:
checkpoint per-key round-robin over 3 rendezvous homes, base model round-robin) with load-aware
policies: consistent hashing with bounded loads over the
rendezvous order (``reserved_routing.bounded_slot``), power-of-two-choices among a key's top-k
homes, and least-loaded / power-of-two-choices for base-model requests. The router side uses
the production functions, with one router-local in-flight counter per simulated router.

Engine model (one vLLM engine per slot, Qwen3.5-9B-Base settings from model_config.py):
- at most ``max_num_seqs - 1`` running sequences (the worker holds one back for its canary);
- at most ``max_loras`` distinct adapters among running sequences; a waiting request whose
  adapter does not fit is skipped, as vLLM's scheduler does;
- an LRU of ``max_cpu_loras`` loaded adapters; a miss is a disk load that stalls the whole
  engine step for ``cold_load`` seconds (counted as a swap);
- a step costs ``step_base + step_per_seq * batch + step_per_lora * distinct adapters`` plus
  chunked prefill (``chunk`` prompt tokens per step at ``prefill_tps``); a sequence gains one
  token per step after its prefill.

Utilization is the fraction of the replay window a slot spends stepping (what nvidia-smi's
busy% approximates). Queueing is arrival to admission into the running batch, including cold
load stalls.

Run: python scripts/simulate_reserved_routing.py [--trace traffic.json] [--routers 3]
The trace is a JSON list of usage rows (captured_at, public_model_id, base_model, org_id,
prompt_tokens, completion_tokens, generation_duration_seconds); without one a Zipf-skewed
synthetic trace is used.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
import statistics
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime

from flash.serving.lambda_cloud.reserved_routing import bounded_slot, least_loaded
from flash.serving.lambda_cloud.reserved_watchdog import affinity_order, home_slots

BASE = "Qwen/Qwen3.5-9B-Base"


@dataclass(frozen=True)
class Request:
    arrival: float
    key: str | None  # None: base model, no adapter
    prompt: int
    completion: int


@dataclass(frozen=True)
class EngineModel:
    max_num_seqs: int = 64
    max_loras: int = 16
    max_cpu_loras: int = 16
    step_base: float = 0.012
    step_per_seq: float = 0.0002
    step_per_lora: float = 0.0004
    prefill_tps: float = 12000.0
    chunk: int = 8192
    cold_load: float = 0.3


def load_trace(path, base_model=BASE):
    """Requests from usage rows: arrival = capture time - generation duration."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for row in rows:
        if row.get("base_model") != base_model:
            continue
        done = datetime.fromisoformat(row["captured_at"]).timestamp()
        model = row.get("public_model_id")
        key = None if model in (None, base_model) else f"{row.get('org_id')}/{model}"
        out.append(
            Request(
                done - float(row.get("generation_duration_seconds") or 0.0),
                key,
                int(row.get("prompt_tokens") or 1),
                max(1, int(row.get("completion_tokens") or 1)),
            )
        )
    out.sort(key=lambda r: r.arrival)
    t0 = out[0].arrival if out else 0.0
    return [Request(r.arrival - t0, r.key, r.prompt, r.completion) for r in out]


def synthetic_trace(seed=0, *, keys=72, seconds=180.0, jobs_per_s=0.6, base_share=0.3):
    """Zipf-skewed bursts: each job is one checkpoint (or the base model) firing a burst."""
    rng = random.Random(seed)
    weights = [1 / (i + 1) ** 1.1 for i in range(keys)]
    out, t = [], 0.0
    while t < seconds:
        t += rng.expovariate(jobs_per_s)
        key = (
            None
            if rng.random() < base_share
            else f"org/ckpt-{rng.choices(range(keys), weights)[0]}"
        )
        burst, rate = rng.choice((1, 8, 32, 64, 128)), rng.uniform(5, 60)
        start = t
        for _ in range(burst):
            start += rng.expovariate(rate)
            short = rng.random() < 0.6  # scoring requests: one token
            out.append(
                Request(
                    start,
                    key,
                    int(rng.lognormvariate(6.5, 0.7)),
                    1 if short else int(rng.lognormvariate(4.5, 1.0)) + 1,
                )
            )
    return sorted(out, key=lambda r: r.arrival)


def scale(trace, factor):
    """``factor`` x the request rate: the same requests, arrivals compressed in time."""
    return [Request(r.arrival / factor, r.key, r.prompt, r.completion) for r in trace]


# --- routing policies: pick(router_state, request, slots, load) -> slot --------------------


class RoundRobin:
    """Baseline (removed from the router): per-key round-robin over 3 homes, base round-robin."""

    name = "round-robin baseline (homes RR / base RR)"

    def __init__(self, homes=3):
        self.homes = homes

    def state(self, slots):
        return {"rotation": Counter(), "cycle": itertools.cycle(slots)}

    def pick(self, st, req, slots, load):
        if req.key is None:
            return next(st["cycle"])
        home = home_slots(req.key, slots, slots, self.homes)
        position = st["rotation"][req.key]
        st["rotation"][req.key] += 1
        return home[position % len(home)]


class Balanced:
    """Bounded-load rendezvous for checkpoints; least-loaded (or other) for the base model."""

    def __init__(self, epsilon, floor, base="least", horizon=None):
        self.epsilon, self.floor, self.base, self.horizon = epsilon, floor, base, horizon
        self.name = f"bounded eps={epsilon} floor={floor}" + (
            f" horizon={horizon}" if horizon else ""
        )
        if base != "least":
            self.name += f" / base {base}"

    def state(self, slots):
        return {"turn": itertools.count(), "cycle": itertools.cycle(slots), "rng": random.Random(1)}

    def pick(self, st, req, slots, load):
        if req.key is None:
            return base_pick(self.base, st, slots, load)
        order = affinity_order(req.key, slots)
        if self.horizon:
            order = order[: self.horizon]
        return bounded_slot(order, order, load, epsilon=self.epsilon, floor=self.floor)


class TwoChoices:
    """Power of two choices among the key's top-k rendezvous homes; base model likewise."""

    def __init__(self, k):
        self.k = k
        self.name = f"p2c top-{k} / base p2c"

    def state(self, slots):
        return {"rng": random.Random(1)}

    def pick(self, st, req, slots, load):
        rng = st["rng"]
        pool = list(slots) if req.key is None else affinity_order(req.key, slots)[: self.k]
        a, b = rng.sample(pool, 2) if len(pool) > 1 else (pool[0], pool[0])
        return a if load[a] <= load[b] else b


def base_pick(kind, st, slots, load):
    if kind == "least":
        return least_loaded(slots, load, next(st["turn"]))
    if kind == "rr":
        return next(st["cycle"])
    a, b = st["rng"].sample(list(slots), 2) if len(slots) > 1 else (slots[0], slots[0])
    return a if load[a] <= load[b] else b


# --- engine simulation ---------------------------------------------------------------------


@dataclass
class Slot:
    model: EngineModel
    waiting: deque = field(default_factory=deque)
    prefill: list = field(default_factory=list)  # [request id, remaining prompt tokens]
    decode: list = field(default_factory=list)  # heap of (finish step, request id)
    adapters: Counter = field(default_factory=Counter)  # running requests per adapter
    cache: OrderedDict = field(default_factory=OrderedDict)
    seen: set = field(default_factory=set)
    steps: int = 0
    busy: float = 0.0
    horizon: float = math.inf  # busy time counts only up to the last arrival
    swaps: int = 0
    stepping: bool = False
    pending: list = field(default_factory=list)

    def running(self):
        return len(self.prefill) + len(self.decode)

    def admit(self, now, reqs, admitted_at):
        """Admit what fits; return the step's cold-load stall."""
        m, stall, kept = self.model, 0.0, deque()
        while self.waiting:
            rid = self.waiting.popleft()
            key = reqs[rid].key
            fits = self.running() < m.max_num_seqs - 1 and (
                key is None or key in self.adapters or len(self.adapters) < m.max_loras
            )
            if not fits:
                kept.append(rid)
                continue
            if key is not None:
                self.seen.add(key)
                if key in self.cache:
                    self.cache.move_to_end(key)
                else:
                    self.swaps += 1
                    stall += m.cold_load
                    self.cache[key] = True
                    for old in list(self.cache):
                        if len(self.cache) <= m.max_cpu_loras:
                            break
                        if old not in self.adapters and old != key:
                            del self.cache[old]
                self.adapters[key] += 1
            self.prefill.append([rid, reqs[rid].prompt])
            admitted_at[rid] = now + stall
        self.waiting = kept
        return stall

    def start_step(self, now, reqs, admitted_at):
        m = self.model
        stall = self.admit(now, reqs, admitted_at)
        if not self.running():
            self.stepping = False
            return None
        budget, self.pending = m.chunk, []
        for entry in self.prefill:
            if budget <= 0:
                break
            take = min(budget, entry[1])
            budget -= take
            self.pending.append((entry, take))
        prefilled = m.chunk - budget
        batch = len(self.decode) + len(self.pending)
        duration = (
            stall
            + m.step_base
            + m.step_per_seq * batch
            + m.step_per_lora * len(self.adapters)
            + prefilled / m.prefill_tps
        )
        self.busy += max(0.0, min(now + duration, self.horizon) - min(now, self.horizon))
        self.stepping = True
        return now + duration

    def end_step(self, reqs):
        """Advance one step; return the finished request ids."""
        self.steps += 1
        done = []
        for entry, take in self.pending:
            entry[1] -= take
        still = []
        for rid, left in self.prefill:
            if left > 0:
                still.append([rid, left])
            elif reqs[rid].completion <= 1:
                done.append(rid)
            else:
                heapq.heappush(self.decode, (self.steps + reqs[rid].completion - 1, rid))
        self.prefill = still
        while self.decode and self.decode[0][0] <= self.steps:
            done.append(heapq.heappop(self.decode)[1])
        for rid in done:
            key = reqs[rid].key
            if key is not None:
                self.adapters[key] -= 1
                if not self.adapters[key]:
                    del self.adapters[key]
        return done


def simulate(trace, policy, n_slots, *, routers=3, model=None, seed=0):
    if not trace:
        raise ValueError("simulate needs a non-empty trace")
    model = model or EngineModel()
    slots = tuple(range(1, n_slots + 1))
    # Utilization is over the arrival span; a trace with one arrival time uses the makespan.
    span = trace[-1].arrival - trace[0].arrival
    horizon = trace[-1].arrival if span > 0 else math.inf
    sims = {s: Slot(model, horizon=horizon) for s in slots}
    rng = random.Random(seed)
    router_of = [rng.randrange(routers) for _ in trace]
    loads = [Counter() for _ in range(routers)]
    states = [policy.state(slots) for _ in range(routers)]
    placed, admitted_at, finished = {}, {}, {}
    events = [(r.arrival, 0, i, None) for i, r in enumerate(trace)]
    heapq.heapify(events)
    tie = itertools.count(1)
    while events:
        now, _, rid, slot = heapq.heappop(events)
        if slot is None:  # arrival
            router = router_of[rid]
            slot = policy.pick(states[router], trace[rid], slots, loads[router])
            loads[router][slot] += 1
            placed[rid] = slot
            sim = sims[slot]
            sim.waiting.append(rid)
            if not sim.stepping:
                end = sim.start_step(now, trace, admitted_at)
                heapq.heappush(events, (end, next(tie), -1, slot))
            continue
        sim = sims[slot]
        for done in sim.end_step(trace):
            loads[router_of[done]][slot] -= 1
            finished[done] = now
        end = sim.start_step(now, trace, admitted_at)
        if end is not None:
            heapq.heappush(events, (end, next(tie), -1, slot))
    return summarize(trace, sims, placed, admitted_at, finished)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, math.ceil(q * len(values)) - 1)]


def summarize(trace, sims, placed, admitted_at, finished):
    window = trace[-1].arrival - trace[0].arrival
    if window <= 0:
        window = max(max(finished.values()) - trace[0].arrival, 1e-9)
    util = [s.busy / window for s in sims.values()]
    waits = [admitted_at[i] - r.arrival for i, r in enumerate(trace)]
    return {
        "util": util,
        "util_mean": statistics.fmean(util),
        "util_max_min": max(util) / max(min(util), 1e-9),
        "util_std": statistics.pstdev(util),
        "wait_p50": percentile(waits, 0.50),
        "wait_p95": percentile(waits, 0.95),
        "adapters": [len(s.seen) for s in sims.values()],
        "swaps": sum(s.swaps for s in sims.values()),
        "requests": Counter(placed.values()),
    }


def min_slots(trace, make_policy, *, bound, routers, max_slots=10):
    """Fewest slots whose p95 queueing stays at or under ``bound`` seconds (None if none)."""
    best = None
    for n in range(max_slots, 0, -1):
        if simulate(trace, make_policy(), n, routers=routers)["wait_p95"] > bound:
            break
        best = n
    return best


def policies():
    return [
        RoundRobin,
        *(
            lambda e=e, f=f: Balanced(e, f)
            for e in (0.1, 0.25, 0.5, 1.0)
            for f in (1, 4, 5, 6, 8, 16)
        ),
        lambda: Balanced(0.1, 4, horizon=3),
        lambda: Balanced(0.1, 4, base="rr"),
        lambda: Balanced(0.1, 4, base="p2c"),
        lambda: TwoChoices(2),
        lambda: TwoChoices(3),
    ]


def report(trace, *, slots, routers, bound, factors):
    header = (
        f"{'policy':<34} {'x':>3} {'util':>5} {'max/min':>8} {'std':>5} {'p50 s':>6} "
        f"{'p95 s':>6} {'ad/slot max':>11} {'swaps':>6} {'min N':>5}"
    )
    print(header)
    for factor in factors:
        scaled = scale(trace, factor)
        for make in policies():
            r = simulate(scaled, make(), slots, routers=routers)
            n = min_slots(scaled, make, bound=bound, routers=routers, max_slots=slots)
            print(
                f"{make().name:<34} {factor:>3} {r['util_mean']:>5.2f} {r['util_max_min']:>8.2f} "
                f"{r['util_std']:>5.2f} {r['wait_p50']:>6.3f} {r['wait_p95']:>6.3f} "
                f"{max(r['adapters']):>11} {r['swaps']:>6} {n if n else '-':>5}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace")
    parser.add_argument("--slots", type=int, default=10)
    parser.add_argument("--routers", type=int, default=3)
    parser.add_argument("--bound", type=float, default=1.0, help="p95 queueing bound, s")
    parser.add_argument("--factors", default="1,2,4", help="request-rate multipliers")
    args = parser.parse_args()
    if args.trace:
        trace = load_trace(args.trace)
        if not trace:
            parser.error(f"{args.trace} has no {BASE} rows")
        print(f"trace: {args.trace} ({len(trace)} requests)")
    else:
        trace = synthetic_trace()
        print("trace: synthetic Zipf bursts (no trace given)")
    factors = [float(x) if "." in x else int(x) for x in args.factors.split(",")]
    report(trace, slots=args.slots, routers=args.routers, bound=args.bound, factors=factors)


if __name__ == "__main__":
    main()
