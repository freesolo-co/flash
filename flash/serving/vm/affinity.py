"""Adapter-affinity routing shared by the reserved H100 slots and the on-demand Lambda pool.

Every 9B engine keeps ``max_loras`` adapters GPU-resident and ``max_cpu_loras`` in a host-RAM
LRU (vLLM). A request for an adapter that is in neither is loaded from disk before it runs, and
one that is only in RAM is copied to the GPU and may evict another adapter. Spreading one
checkpoint's requests over every worker (least in-flight) makes every worker cycle through every
adapter; sending a checkpoint to the same worker keeps each worker's working set small.

A checkpoint (``affinity_key``) goes to the first worker of its rendezvous-hash order whose
in-flight count is under ``max(LOAD_FLOOR, ceil((1 + LOAD_EPSILON) * (in_flight + 1) / workers))``
(consistent hashing with bounded loads): a hot adapter spills to its second worker, then its third,
rather than overloading one engine, and the spill order is itself stable, so the spill target is
warm too. Rendezvous hashing keeps movement minimal: a joining worker takes only the keys that now
rank it first (about 1/N), and a leaving worker moves only the keys that ranked it first.
Base-model requests (no key) go to the least-loaded worker, rotating ties.

This is the Gateway API Inference Extension's LoRA-affinity idea without reading vLLM's
``vllm:lora_requests_info`` metric: the serving host is one process that sees every dispatch, so
the hash order predicts residency without polling, and the engines need no new endpoint.
"""

import hashlib
import itertools
import math
from collections import Counter

LOAD_EPSILON = 0.1
LOAD_FLOOR = 4


def affinity_key(record):
    """A checkpoint adapter's key; None for base-model serving (no adapter)."""
    if record is None or getattr(record, "serve_base_model", False):
        return None
    org_id, model_id = getattr(record, "org_id", None), getattr(record, "model_id", None)
    return f"{org_id}/{model_id}" if org_id and model_id else None


def affinity_order(key, nodes):
    """``nodes`` in rendezvous-hash order for ``key``: stable, and removing a node only moves
    the keys that ranked it first."""
    return sorted(
        nodes, key=lambda node: hashlib.sha256(f"{key}\0{node}".encode()).digest(), reverse=True
    )


def load_bound(load, usable, *, epsilon=LOAD_EPSILON, floor=LOAD_FLOOR):
    total = sum(load[s] for s in usable) + 1  # counting the request being placed
    return max(floor, math.ceil((1 + epsilon) * total / len(usable)), 1)


def bounded_slot(order, load):
    """The first node of ``order`` under the load bound (one always is)."""
    if not order:
        raise ValueError("bounded_slot needs at least one slot")
    bound = load_bound(load, order)
    return next((s for s in order if load[s] < bound), order[0])


def least_loaded(nodes, load, turn=0):
    nodes = list(nodes)
    offset = turn % len(nodes)
    return min(nodes[offset:] + nodes[:offset], key=lambda s: load[s])


class Router:
    """Picks one replica among candidates the caller already filtered (health, release, avoid).

    ``node`` names a replica stably (a reserved slot number, an on-demand worker's owner id);
    load is in-flight, global here because the serving host is a single process.
    """

    def __init__(self, node=lambda replica: replica.owner):
        self.node = node
        self._turn = itertools.count()
        self.picks, self.spills = Counter(), Counter()

    def choose(self, candidates, capacity, key=None):
        """The replica for one request, or None when every candidate is full (wait)."""
        load = Counter({self.node(r): r.in_flight for r in candidates})
        open_nodes = {self.node(r): r for r in candidates if r.in_flight < capacity}
        if not open_nodes:
            return None
        if key is None:
            node, spilled = least_loaded(sorted(open_nodes), load, next(self._turn)), False
        else:
            full_order = affinity_order(key, sorted(load))
            node = bounded_slot([n for n in full_order if n in open_nodes], load)
            spilled = node != full_order[0]
        self.picks[node] += 1
        self.spills[node] += spilled
        return open_nodes[node]

    def forget(self, node):
        """Drop a departed node's counters (on-demand owner ids are never reused)."""
        self.picks.pop(node, None)
        self.spills.pop(node, None)
