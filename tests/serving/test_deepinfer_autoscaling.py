"""Pool thresholds, telemetry failures, and complete streaming request lifetimes."""

import asyncio
from types import SimpleNamespace

import pytest

from flash.serving.deepinfer.app.autoscaling import (
    pool_load,
    required_containers,
    update_pool_capacity,
)
from flash.serving.deepinfer.app.http import _GenerationCount


class Store(dict):
    def put(self, key, value):
        self[key] = value


class Server:
    def __init__(self, floor=1, containers=("a",)):
        self.settings = SimpleNamespace(min_containers=floor, max_containers=4)
        self.containers = containers
        self.updates = []
        self.autoscaler = SimpleNamespace(settings=lambda: self.settings, update=self.update)

    def update(self, **kwargs):
        assert set(kwargs) <= {"min_containers", "max_containers"}
        if "min_containers" in kwargs:
            self.updates.append(kwargs["min_containers"])
        for key, value in kwargs.items():
            setattr(self.settings, key, value)

    def _experimental_list_containers(self):
        return [SimpleNamespace(container_id=key) for key in self.containers]


@pytest.mark.parametrize(
    ("active", "expected"),
    [
        (0, 0),
        (1, 1),
        (35, 1),
        (36, 2),
        (72, 2),
        (100, 2),
        (135, 2),
        (136, 3),
        (235, 3),
        (236, 4),
        (335, 4),
        (336, 4),
        (10000, 4),
    ],
)
def test_pool_reserve_boundaries(active, expected):
    assert required_containers(active) == expected


def test_pool_counts_both_replicas_not_each_threshold_separately():
    server = Server(floor=2, containers=("a", "b"))
    store = Store(a={"at": 1000, "active": 68}, b={"at": 1000, "active": 68})
    assert update_pool_capacity(server, store, now=1000) == {
        "active": 136,
        "complete": True,
        "floor": 3,
    }
    assert server.updates == [3]


def test_no_oscillation_after_third_container_starts_and_delayed_scale_down():
    server = Server()
    store = Store(a={"at": 1000, "active": 136})
    update_pool_capacity(server, store, now=1000)
    server.containers = ("a", "b")
    for now in range(1005, 1705, 5):
        store.update(a={"at": now, "active": 68}, b={"at": now, "active": 68})
        update_pool_capacity(server, store, now=now)
    assert server.updates == [3]
    for now in range(1705, 2305, 5):
        store.update(a={"at": now, "active": 0}, b={"at": now, "active": 0})
        update_pool_capacity(server, store, now=now)
    assert server.updates == [3]
    store.update(a={"at": 2305, "active": 0}, b={"at": 2305, "active": 0})
    update_pool_capacity(server, store, now=2305)
    assert server.updates == [3, 0]


@pytest.mark.parametrize("floor", [0, None])
def test_empty_idle_pool_stays_at_zero_until_native_request_startup(floor):
    server = Server(floor=floor, containers=())
    store = Store(dead={"at": 900, "active": 1000})
    for now in range(1000, 1705, 5):
        assert update_pool_capacity(server, store, now=now)["floor"] == 0
    assert not server.updates
    assert "dead" not in store
    server.containers = ("a",)
    store["a"] = {"at": 1705, "active": 1}
    assert update_pool_capacity(server, store, now=1705)["floor"] == 1
    assert server.updates == [1]


@pytest.mark.parametrize(
    "sample",
    [
        None,
        {"at": 979, "active": 0},
        {"at": 1001, "active": 0},
        {"at": float("nan"), "active": 0},
        {"at": 1000, "active": -1},
        {"at": 1000, "active": True},
    ],
)
def test_bad_telemetry_is_not_zero_load(sample):
    active, complete = pool_load({"a", "b"}, {"a": {"at": 1000, "active": 136}, "b": sample}, 1000)
    assert active == 136
    assert not complete


def test_missing_replica_blocks_scale_down_but_known_load_can_scale_up():
    server = Server(floor=2, containers=("a", "b"))
    store = Store(
        a={"at": 1000, "active": 0}, controller={"at": 995, "floor": 2, "below_since": 390}
    )
    update_pool_capacity(server, store, now=1000)
    assert server.updates == []
    assert store["controller"]["below_since"] is None
    store["a"] = {"at": 1005, "active": 136}
    update_pool_capacity(server, store, now=1005)
    assert server.updates == [3]


def test_controller_outage_resets_quiet_window_and_departed_samples_do_not_count():
    server = Server(floor=3)
    store = Store(
        a={"at": 1000, "active": 0},
        dead={"at": 900, "active": 1000},
        controller={"at": 900, "floor": 3, "below_since": 300},
    )
    update_pool_capacity(server, store, now=1000)
    assert server.updates == []
    assert "dead" not in store
    assert store["controller"]["below_since"] == 1000


def test_disabled_pool_is_not_relaunched():
    server = Server(floor=0)
    server.settings.max_containers = 0
    assert update_pool_capacity(server, Store(), now=1000) is None
    assert not server.updates


@pytest.mark.parametrize(
    ("deployment_id", "second", "expected_cap"),
    [
        ("new", {"at": 1000, "active": 0, "deployment_id": "old"}, 8),
        ("new", {"at": 979, "active": 0, "deployment_id": "new"}, 8),
        ("new", None, 8),
        ("new", {"at": 1000, "active": 0, "deployment_id": "new"}, 4),
        ("old", {"at": 1000, "active": 0, "deployment_id": "old"}, 8),
    ],
)
def test_rollout_slot_requires_fresh_replacements_and_the_current_controller(
    deployment_id, second, expected_cap
):
    server = Server(containers=("a", "b"))
    server.settings.max_containers = 8
    store = Store(
        a={"at": 1000, "active": 0, "deployment_id": deployment_id},
        rollout={"deployment_id": "new"},
    )
    if second is not None:
        store["b"] = second
    update_pool_capacity(server, store, now=1000, deployment_id=deployment_id)
    assert server.settings.max_containers == expected_cap
    assert store["rollout"] == {"deployment_id": "new"}


def test_rollout_slot_is_not_part_of_demand_capacity():
    server = Server()
    server.settings.max_containers = 8
    store = Store(a={"at": 1000, "active": 1000, "deployment_id": "old"})
    update_pool_capacity(server, store, now=1000, deployment_id="new")
    assert server.updates == [4]
    assert server.settings.max_containers == 8


def test_empty_pool_cannot_complete_a_rollout():
    from flash.serving.deepinfer.app.autoscaling import rollout_ready

    assert not rollout_ready(set(), {}, "new", 1000)
    assert rollout_ready(
        {"a"}, {"a": {"at": 1000, "active": 0, "deployment_id": "new"}}, "new", 1000
    )


def test_failed_update_does_not_record_success():
    server = Server()

    def fail(**kwargs):
        raise RuntimeError("control plane unavailable")

    server.autoscaler.update = fail
    store = Store(a={"at": 1000, "active": 136})
    with pytest.raises(RuntimeError):
        update_pool_capacity(server, store, now=1000)
    assert "controller" not in store


@pytest.mark.parametrize("path", ["/internal/generate", "/health"])
@pytest.mark.parametrize("finish", ["normal", "error", "cancel"])
def test_counter_covers_preparation_and_stream_lifetime(path, finish):
    async def run():
        counts = {"active": 0}
        started, release = asyncio.Event(), asyncio.Event()

        async def app(scope, receive, send):
            assert counts["active"] == (1 if path == "/internal/generate" else 0)
            started.set()
            await release.wait()
            if finish == "error":
                raise RuntimeError("stream failed")

        middleware = _GenerationCount(app, counts)
        task = asyncio.create_task(
            middleware({"type": "http", "method": "POST", "path": path}, None, None)
        )
        await started.wait()
        assert counts["active"] == (1 if path == "/internal/generate" else 0)
        if finish == "cancel":
            task.cancel()
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        assert counts["active"] == 0

    asyncio.run(run())


def test_a_fresh_warm_start_is_held_for_one_scaledown_window_then_released():
    """Regression: a replica that finished its ~20 minute cold start with no request in flight
    was drained 48 s after it became ready, so the retry that followed hit a cold pool again."""
    from flash.serving.deepinfer.contract.config import SCALEDOWN_SECONDS

    server = Server(floor=0, containers=("a",))
    store = Store(a={"at": 1000, "active": 0, "ready_at": 1000})
    assert update_pool_capacity(server, store, now=1000)["floor"] == 1
    for now in range(1005, 1000 + SCALEDOWN_SECONDS, 5):
        store["a"] = {"at": now, "active": 0, "ready_at": 1000}
        update_pool_capacity(server, store, now=now)
    assert server.updates == [1], "the warm replica must stay up for a retry to land"
    now = 1000 + SCALEDOWN_SECONDS
    store["a"] = {"at": now, "active": 0, "ready_at": 1000}
    update_pool_capacity(server, store, now=now)
    assert server.updates == [1, 0], "an unused warm start costs one window, not two"


def test_a_retry_landing_on_the_warm_replica_keeps_normal_demand_scaling():
    server = Server(floor=0, containers=("a",))
    store = Store(a={"at": 1000, "active": 0, "ready_at": 1000})
    update_pool_capacity(server, store, now=1000)
    store["a"] = {"at": 1100, "active": 1, "ready_at": 1000}
    assert update_pool_capacity(server, store, now=1100)["floor"] == 1
    assert server.updates == [1]


def test_load_reports_carry_when_the_replica_first_became_ready(monkeypatch):
    import io
    import json as json_module

    from flash.serving.deepinfer.app import autoscaling

    clock = iter([500.0, 505.0])
    monkeypatch.setattr(autoscaling.time, "time", lambda: next(clock))
    monkeypatch.setattr(autoscaling.time, "sleep", lambda _s: None)
    body = json_module.dumps({"status": "ok", "active_http_requests": 0}).encode()
    monkeypatch.setattr(autoscaling, "urlopen", lambda *a, **k: io.BytesIO(body))
    polls = iter([None, None, 0])
    process = SimpleNamespace(poll=lambda: next(polls))
    store = Store()
    seen = []
    store.put = lambda key, value: seen.append(value)
    autoscaling.report_load(process, store, "a")
    assert [row["ready_at"] for row in seen] == [500.0, 500.0]
    assert [row["at"] for row in seen] == [500.0, 505.0]
