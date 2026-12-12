"""Flash Pool worker: multi-tenant isolation, paging, ordering, failures, usage and auth.

Everything runs a real worker over HTTP on CPU with a tiny random Qwen3 model.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

from flash.client.http import ApiClient, ApiError
from flash.custom.types import Datum
from flash.pool import auth
from flash.pool.client import PoolRequestError
from flash.pool.scheduler import request_id_for
from tests.pool_harness import KEY, VOCAB, WORKER, Served, build_scheduler, sft_batch, snapshot


@pytest.fixture
def served(tmp_path):
    server = Served(build_scheduler(tmp_path))
    yield server
    server.stop()


def probe():
    return [Datum(list(range(5, 25)), weights=[0.0] * 19)]


def logprobs(client):
    return client.forward(probe())["outputs"][0]["logprobs"]


def tenant(served, session_id):
    return served.scheduler.sessions[session_id].tenant


def train(client, steps, seed, lr=1e-2):
    for step in range(steps):
        client.forward_backward(sft_batch(seed + step))
        client.optim_step(learning_rate=lr)


def test_training_one_session_never_changes_another(served):
    served.create("a", seed=7)
    served.create("b", seed=7)
    a, b = served.client("a"), served.client("b")
    before_b = logprobs(b)
    assert logprobs(a) == before_b  # same seed, same init
    params_b = snapshot(tenant(served, "b")).params
    train(a, 3, seed=1)
    assert logprobs(a) != before_b
    assert logprobs(b) == before_b
    for old, new in zip(params_b, tenant(served, "b").parameters(), strict=True):
        assert torch.equal(old, new.detach())
    assert tenant(served, "b").optimizer.state_dict()["state"] == {}
    assert tenant(served, "b").step == 0
    assert tenant(served, "a").step == 3


def test_packed_multi_lora_pass_matches_solo_training(served):
    """Two sessions' forward_backward share one pass; each gets exactly its solo gradients."""
    for name in ("solo", "packed", "other"):
        served.create(name, seed=3)
    solo, packed, other = (served.client(n) for n in ("solo", "packed", "other"))
    solo.forward_backward(sft_batch(10, length=9))
    mixed = served.scheduler.engine.multi_tenant_passes
    with served.hold():
        first = packed.forward_backward_async(sft_batch(10, length=9))
        second = other.forward_backward_async(sft_batch(99, rows=3, length=14))
    first.result(), second.result()
    assert served.scheduler.engine.multi_tenant_passes == mixed + 1  # one shared pass
    grads = {
        n: [p.grad.clone() for p in tenant(served, n).parameters()] for n in ("solo", "packed")
    }
    for g_solo, g_packed in zip(grads["solo"], grads["packed"], strict=True):
        torch.testing.assert_close(g_packed, g_solo, rtol=1e-5, atol=1e-6)
    solo.optim_step(learning_rate=1e-2)
    packed.optim_step(learning_rate=1e-2)
    torch.testing.assert_close(
        torch.tensor(logprobs(packed)), torch.tensor(logprobs(solo)), rtol=1e-5, atol=1e-6
    )


def test_hybrid_gdn_model_packs_tenants_exactly(tmp_path):
    """Qwen3.5's Gated DeltaNet layers: right padding and shared passes stay exact."""
    pytest.importorskip("transformers.models.qwen3_5")
    from tests.pool_harness import tiny_hybrid_model

    served = Served(build_scheduler(tmp_path, model=tiny_hybrid_model()))
    try:
        for name in ("solo", "packed", "other"):
            served.create(name, seed=3)
        solo, packed, other = (served.client(n) for n in ("solo", "packed", "other"))
        solo.forward_backward(sft_batch(10, length=9))
        with served.hold():
            first = packed.forward_backward_async(sft_batch(10, length=9))
            second = other.forward_backward_async(sft_batch(99, rows=3, length=14))
        first.result(), second.result()
        assert served.scheduler.engine.multi_tenant_passes >= 1
        for a, b in zip(
            tenant(served, "solo").parameters(), tenant(served, "packed").parameters(), strict=True
        ):
            torch.testing.assert_close(b.grad, a.grad, rtol=1e-5, atol=1e-6)
        before = logprobs(other)
        solo.optim_step(learning_rate=1e-2)
        assert logprobs(other) == before
    finally:
        served.stop()


def test_paging_round_trip_is_exact(served):
    served.create("p", seed=5)
    served.create("twin", seed=5)
    p, twin = served.client("p"), served.client("twin")
    train(p, 2, seed=20)
    train(twin, 2, seed=20)
    p.forward_backward(sft_batch(40))  # pending gradients must page too
    twin.forward_backward(sft_batch(40))
    reference = logprobs(p)
    tenant_p = tenant(served, "p")
    before = snapshot(tenant_p)
    grads = [g.grad.clone() for g in tenant_p.parameters()]
    pager = served.scheduler.pager
    others = served.scheduler.all_tenants()
    served.compute(pager.page_out, tenant_p, others)
    assert tenant_p.location == "cpu"
    from flash.pool.tenant import page_to_disk

    served.compute(page_to_disk, tenant_p, pager.directory)
    assert tenant_p.location == "disk"
    assert tenant_p.parameters()[0].numel() == 0
    served.compute(pager.page_in, tenant_p)
    assert tenant_p.location == "gpu"
    after = snapshot(tenant_p)
    for x, y in zip(before.params, after.params, strict=True):
        assert torch.equal(x, y)
    for x, y in zip(grads, [q.grad for q in tenant_p.parameters()], strict=True):
        assert torch.equal(x, y)
    for key, state in before.optimizer["state"].items():
        for name, value in state.items():
            assert torch.equal(value, after.optimizer["state"][key][name])
    assert logprobs(p) == reference
    p.optim_step(learning_rate=1e-2)
    twin.optim_step(learning_rate=1e-2)
    assert logprobs(p) == logprobs(twin)


def test_admission_pages_least_recent_sessions_under_a_small_budget(tmp_path):
    scheduler = build_scheduler(tmp_path)
    served = Served(scheduler)
    try:
        served.create("x", seed=1)
        size = tenant(served, "x").nbytes()
        scheduler.pager.gpu_bytes = int(size * 1.5)  # room for exactly one session
        served.create("y", seed=1)
        assert tenant(served, "x").location == "cpu"
        x, y = served.client("x"), served.client("y")
        train(x, 1, seed=3)
        assert tenant(served, "x").location == "gpu"
        assert tenant(served, "y").location == "cpu"
        scheduler.pager.cpu_bytes = 0  # force the next page-out to disk
        train(y, 1, seed=3)
        assert tenant(served, "x").location == "disk"
        assert logprobs(x) == logprobs(y)  # same seed, same data: paging changed nothing
        health = served.admin()._request("GET", "/v1/pool/health")
        assert health["sessions_active"] == 1
        assert health["sessions_paged"] == 1
    finally:
        served.stop()


def test_requests_run_in_seq_order_and_resubmission_is_idempotent(served):
    served.create("s")
    token = auth.session_token("s", "org-1", key=KEY)
    http = ApiClient(served.url, token, timeout=30)

    def post(seq, operation, arguments):
        body = {"session_id": "s", "seq_id": seq, "operation": operation, "arguments": arguments}
        return http._request("POST", "/v1/pool/ops", body)["request_id"]

    fb = {"data": [row.to_dict() for row in sft_batch(1)], "metrics": {}}
    second = post(2, "optim_step", {"learning_rate": 0.01, "max_grad_norm": 1.0})
    assert second == request_id_for("s", 2)
    early = http._request("GET", f"/v1/pool/futures/{second}?timeout=0.3")
    assert early["status"] == "pending"  # seq 1 has not arrived, so seq 2 waits
    first = post(1, "forward_backward", fb)
    assert post(1, "forward_backward", fb) == first  # same payload: same request
    with pytest.raises(ApiError) as conflict:
        post(1, "forward_backward", {**fb, "metrics": {"x": 1.0}})
    assert conflict.value.status == 409
    done = http._request("GET", f"/v1/pool/futures/{second}?timeout=30")
    assert done["status"] == "done"
    assert done["result"]["step"] == 1
    assert done["result"]["metrics"]["accumulated_backward_calls"] == 1


def test_a_failing_request_fails_alone(served, monkeypatch):
    served.create("bad", seed=2)
    served.create("good", seed=2)
    bad, good = served.client("bad"), served.client("good")
    bad.forward_backward(sft_batch(5))
    grads = [p.grad.clone() for p in tenant(served, "bad").parameters()]
    with served.hold():
        invalid = bad.forward_backward_async([Datum([1, VOCAB + 5], weights=[1.0])])
        fine = good.forward_backward_async(sft_batch(6))
    with pytest.raises(PoolRequestError, match="token"):
        invalid.result()
    assert fine.result()["pending_backward"] == 1
    # an out-of-memory pass: the shared pass fails, the retry isolates the culprit.
    engine = served.scheduler.engine
    original = engine.forward_backward
    culprit = tenant(served, "bad")

    def flaky(works):
        if any(work.tenant is culprit for work in works):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return original(works)

    monkeypatch.setattr(engine, "forward_backward", flaky)
    with served.hold():
        oom = bad.forward_backward_async(sft_batch(7))
        ok = good.forward_backward_async(sft_batch(8))
    with pytest.raises(PoolRequestError, match="out of memory"):
        oom.result()
    assert ok.result()["pending_backward"] == 2
    for saved, parameter in zip(grads, culprit.parameters(), strict=True):
        assert torch.equal(saved, parameter.grad)  # the failed pass left no partial gradient
    monkeypatch.setattr(engine, "forward_backward", original)
    assert bad.optim_step(learning_rate=1e-2)["metrics"]["accumulated_backward_calls"] == 1
    assert good.optim_step(learning_rate=1e-2)["step"] == 1


def test_usage_events_are_durable_and_idempotent(served):
    served.create("u", org_id="org-u")
    u = served.client("u", org_id="org-u")
    batch = sft_batch(1, rows=2, length=10)
    u.forward_backward(batch)
    u.forward(probe())
    sampled = u.sample([5, 6, 7], max_tokens=4, temperature=1.0, num_samples=2)
    admin = served.admin()
    page = admin._request("GET", "/v1/pool/usage?after=0")
    kinds = {}
    for event in page["events"]:
        assert event["session_id"] == "u"
        assert event["org_id"] == "org-u"
        kinds[event["kind"]] = kinds.get(event["kind"], 0) + event["tokens"]
    generated = sum(len(seq["tokens"]) for seq in sampled["sequences"])
    assert kinds == {"train": 20, "prefill": 20 + 3, "sample": generated}
    assert len({e["event_id"] for e in page["events"]}) == len(page["events"])
    again = admin._request("GET", f"/v1/pool/usage?after={page['next_cursor']}")
    assert again["events"] == []
    assert again["next_cursor"] == page["next_cursor"]
    # re-recording a request's usage (a retried completion) adds nothing.
    served.scheduler.ledger.record(request_id_for("u", 1), "u", "org-u", {"train_tokens": 20})
    assert admin._request("GET", f"/v1/pool/usage?after={page['next_cursor']}")["events"] == []


def test_sample_returns_the_custom_shape_with_trainer_logprobs(served):
    served.create("r", seed=11)
    r = served.client("r")
    result = r.sample([3, 4, 5, 6], max_tokens=5, temperature=0.0, num_samples=2)
    assert len(result["sequences"]) == 2
    for seq in result["sequences"]:
        assert set(seq) == {"tokens", "text", "logprobs", "sampling_logprobs", "finish_reason"}
        assert len(seq["logprobs"]) == len(seq["tokens"]) == len(seq["sampling_logprobs"])
        assert seq["finish_reason"] in {"stop", "length"}
        scored = r.forward([Datum([3, 4, 5, 6, *seq["tokens"]], weights=None)])
        expected = scored["outputs"][0]["logprobs"][3:]
        torch.testing.assert_close(torch.tensor(seq["logprobs"]), torch.tensor(expected))
    # an RL-style loop: sample, weight by a reward, step.
    seq = result["sequences"][0]
    tokens = [3, 4, 5, 6, *seq["tokens"]]
    weights = [0.0] * 3 + [1.0] * len(seq["tokens"])
    r.forward_backward([Datum(tokens, weights=weights)])
    assert r.optim_step(learning_rate=1e-2)["model_version"] == 1


def test_checkpoint_save_restore_and_peft_compatibility(served, tmp_path):
    served.create("c", seed=4)
    c = served.client("c")
    train(c, 2, seed=8)
    saved = c.save_checkpoint("mid")["checkpoint"]
    assert saved["uri"].startswith("file://")
    assert saved["step"] == 2
    expected = logprobs(c)
    served.create("c2", seed=99, init_from=saved["uri"])
    c2 = served.client("c2")
    assert logprobs(c2) == expected
    assert tenant(served, "c2").step == 2
    for x, y in zip(
        tenant(served, "c").parameters(), tenant(served, "c2").parameters(), strict=True
    ):
        assert torch.equal(x.detach(), y.detach())
    # the adapter directory is a plain PEFT adapter of the same model.
    peft = pytest.importorskip("peft")
    from tests.pool_harness import tiny_model

    directory = saved["uri"][len("file://") :]
    model = peft.PeftModel.from_pretrained(tiny_model(), f"{directory}/adapter")
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([list(range(5, 24))])).logits[0].float()
    reference = torch.log_softmax(logits, -1).gather(-1, torch.tensor(list(range(6, 25)))[:, None])
    torch.testing.assert_close(reference.squeeze(-1), torch.tensor(expected), rtol=1e-4, atol=1e-5)
    # another organization cannot start from this checkpoint.
    with pytest.raises(ApiError) as denied:
        served.create("c3", org_id="org-2", init_from=saved["uri"])
    assert denied.value.status == 400
    closed = served.admin()._request("DELETE", "/v1/pool/sessions/c?save=true")
    assert closed["state"] == "deleted"
    assert closed["checkpoint"]["step"] == 2


def test_auth_rejects_wrong_tokens(served):
    served.create("a1", org_id="org-a")
    served.create("b1", org_id="org-b")
    a = served.client("a1", org_id="org-a")
    future = a.forward_async(probe())
    future.result()
    wrong_org = ApiClient(served.url, auth.session_token("a1", "org-b", key=KEY), timeout=10)
    other = ApiClient(served.url, auth.session_token("b1", "org-b", key=KEY), timeout=10)
    body = {"session_id": "a1", "seq_id": 2, "operation": "zero_grad", "arguments": {}}
    for client, method, path, payload in (
        (wrong_org, "POST", "/v1/pool/ops", body),
        (other, "POST", "/v1/pool/ops", body),
        (other, "GET", f"/v1/pool/futures/{future.request_id}?timeout=0", None),
        (other, "GET", "/v1/pool/health", None),
        (other, "GET", "/v1/pool/usage", None),
        (other, "DELETE", "/v1/pool/sessions/a1", None),
        (
            ApiClient(served.url, "x" * 64, timeout=10),
            "POST",
            "/v1/pool/sessions",
            {"session_id": "z"},
        ),
        (
            ApiClient(served.url, auth.admin_token("other-worker", key=KEY), timeout=10),
            "GET",
            "/v1/pool/health",
            None,
        ),
    ):
        with pytest.raises(ApiError) as denied:
            client._request(method, path, payload)
        assert denied.value.status == 401, (method, path)
    assert auth.admin_token(WORKER, key=KEY) != auth.session_token(WORKER, "", key=KEY)
    # the exact token construction the control plane mirrors.
    import hashlib
    import hmac

    message = json.dumps(["flash-pool-session-v1", "a1", "org-a"]).encode()
    assert (
        auth.session_token("a1", "org-a", key=KEY)
        == hmac.new(KEY.encode(), message, hashlib.sha256).hexdigest()
    )


def test_session_creation_is_idempotent_and_validated(served):
    first = served.create("i", seed=1)
    assert first["state"] == "active"
    assert first["next_seq_id"] == 1
    assert served.create("i", seed=1)["session_id"] == "i"
    for spec, status in (
        ({"seed": 2}, 409),
        ({"session_id": "j", "base_model": "other/model"}, 400),
        ({"session_id": "j", "lora_rank": 999}, 400),
        ({"session_id": "j", "optimizer": "sgd-nope"}, 400),
    ):
        with pytest.raises(ApiError) as rejected:
            served.create(spec.pop("session_id", "i"), **spec)
        assert rejected.value.status == status
    served.admin()._request("DELETE", "/v1/pool/sessions/i")
    with pytest.raises(ApiError) as gone:
        served.create("i", seed=1)
    assert gone.value.status == 409


def test_disk_paged_session_keeps_its_admission_size(served):
    served.create("d", seed=1)
    tenant_d = tenant(served, "d")
    size = tenant_d.nbytes()
    from flash.pool.tenant import page_to_disk

    served.compute(page_to_disk, tenant_d, served.scheduler.pager.directory)
    assert tenant_d.parameters()[0].numel() == 0
    assert tenant_d.nbytes() == size


def test_checkpoint_with_other_lora_scaling_is_refused(served):
    served.create("k", seed=1)
    saved = served.client("k").save_checkpoint("ck")["checkpoint"]
    from pathlib import Path

    config = Path(saved["uri"][len("file://") :]) / "adapter" / "adapter_config.json"
    data = json.loads(config.read_text())
    config.write_text(json.dumps({**data, "lora_alpha": 3 * data["r"]}))
    with pytest.raises(ApiError) as rejected:
        served.create("k2", seed=1, init_from=saved["uri"])
    assert rejected.value.status == 400
    assert "alpha" in str(rejected.value)


def test_concurrent_creations_respect_session_capacity(served):
    import threading

    served.scheduler.max_sessions = 1
    statuses = []

    def create(name):
        try:
            served.create(name)
            statuses.append(200)
        except ApiError as error:
            statuses.append(error.status)

    threads = [threading.Thread(target=create, args=(f"cap{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [200, 429, 429]
    assert len(served.scheduler.sessions) == 1


def test_delete_while_sampling_resolves_every_future(served):
    served.create("ds", seed=1)
    client = served.client("ds")
    futures = [client.sample_async([3, 4, 5], max_tokens=8, num_samples=2) for _ in range(3)]
    queued = client.forward_async(probe())
    served.admin()._request("DELETE", "/v1/pool/sessions/ds")
    for future in [*futures, queued]:
        record = future.poll(10)
        assert record["status"] in {"done", "error"}
    assert "ds" not in served.scheduler.sessions
