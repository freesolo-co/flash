"""Prefix-affinity routing for reserved 9B Base requests without an adapter."""

from collections import Counter
from types import SimpleNamespace

from flash.serving.vm import reserved
from tests.serving.test_vm_reserved import FakeTransport, make_host, records, run

SYSTEM = "You are a careful assistant. " * 200  # longer than PREFIX_KEY_CHARS


def payload(user, system=SYSTEM, namespace="a" * 64, model="Qwen/Qwen3.5-9B-Base"):
    return {
        "model_id": model,
        "_cache_namespace": namespace,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }


def test_prefix_key_follows_the_prompt_start_and_namespace():
    same = reserved.prefix_key(payload("question one"))
    assert same == reserved.prefix_key(payload("a different question"))  # beyond the key window
    assert same.startswith("prefix:")
    assert same != reserved.prefix_key(payload("question one", system="Other system prompt."))
    assert same != reserved.prefix_key(payload("question one", namespace="b" * 64))
    assert same != reserved.prefix_key(payload("question one", model="other"))
    raw = {"model_id": "m", "prompt": "x" * 5000}
    assert reserved.prefix_key(raw) == reserved.prefix_key({**raw, "prompt": "x" * 6000})
    assert reserved.prefix_key({"model_id": "m"}) is None
    assert reserved.prefix_key(None) is None


def test_prefix_routing_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(reserved.PREFIX_ROUTING_ENV, "0")
    assert reserved.prefix_key(payload("q")) is None


def test_host_sends_a_shared_prefix_to_one_slot_and_adapters_keep_their_own_key(tmp_path):
    async def go():
        host = make_host(tmp_path)
        lp = host.pools[reserved.MODEL]
        await lp.sync_reserved(records(*reserved.SLOTS), FakeTransport)
        base = SimpleNamespace(serve_base_model=True)
        bodies = iter([])

        def body(p, rec, checkpoint):
            return {"payload": next(bodies), "generation_id": "g"}

        host._body = body
        gen = SimpleNamespace(generation_id="g")
        bodies = iter([payload(f"q{i}") for i in range(5)])
        via = Counter()
        for _ in range(5):
            via[(await host.generate(reserved.MODEL, gen, base))["via"]] += 1
        assert len(via) == 1  # idle fleet: one prefix, one slot
        order = reserved.affinity_order(reserved.prefix_key(payload("q")), reserved.SLOTS)
        assert via == {f"10.0.0.{order[0]}": 5}
        # an adapter request keeps its checkpoint key, whatever its prompt
        adapter = SimpleNamespace(org_id="org", model_id="ckpt", serve_base_model=False)
        bodies = iter([payload("q")])
        result = await host.generate(reserved.MODEL, gen, adapter)
        first = reserved.affinity_order("org/ckpt", reserved.SLOTS)[0]
        assert result == {"via": f"10.0.0.{first}"}

    run(go())


def test_a_hot_prefix_still_respects_the_load_bound():
    router = reserved.Router()
    replicas = [
        SimpleNamespace(reserved_slot=s, in_flight=0, quarantined=False, owner=f"o{s}")
        for s in reserved.SLOTS
    ]
    key = reserved.prefix_key(payload("q"))
    for _ in range(60):
        chosen = router.pick(replicas, 64, key=key)
        chosen.in_flight += 1
    loads = [r.in_flight for r in replicas]
    # bounded loads: no slot above ceil(1.1 x mean); a hot prefix overflows along its own order
    assert max(loads) <= 11
    assert all(loads)
