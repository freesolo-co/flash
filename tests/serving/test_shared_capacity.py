"""Lambda takes over a shared pool only after its workers are ready."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from flash.serving.app.inference_provider import lambda_models, policy_for
from flash.serving.lambda_cloud.config import NoCapacityError
from flash.serving.lambda_cloud.pool_capacity import (
    DEMAND_WINDOW_SECONDS,
    SUSTAINED_DEMAND_SECONDS,
    BackgroundRefresh,
    SharedCapacity,
    sequence_capacity,
)

MODEL = "Qwen/Qwen3.5-9B-Base"
REVISION = "a" * 40


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def reserved_off(monkeypatch):
    """9B Base is a reserved model; these cover its on-demand pool, used while reserved is off."""
    monkeypatch.setenv("FLASH_RESERVED_H100_ACTIVE", "0")


@pytest.fixture(autouse=True)
def warm_floor(monkeypatch):
    """Every production model scales from 0; pin a floor of 2 so the handoff paths stay covered."""
    from flash.serving.app import inference_provider

    monkeypatch.setitem(
        inference_provider.MODEL_POLICIES,
        MODEL,
        inference_provider.ModelPolicy(min_capacity=2, max_capacity=4, lambda_gpus=["H100"]),
    )


def pool(runners=0, running=0, backlog=0):
    stats = SimpleNamespace(num_total_runners=runners, num_running_inputs=running, backlog=backlog)
    return SimpleNamespace(
        health=SimpleNamespace(
            get_current_stats=SimpleNamespace(aio=AsyncMock(return_value=stats))
        ),
        update_autoscaler=SimpleNamespace(aio=AsyncMock()),
    )


def controller(ready=0, modal_runners=0, running=0):
    primary, fallback = pool(), pool(modal_runners, running)
    fleet = SimpleNamespace(
        environment="main",
        ready_count=AsyncMock(return_value=ready),
        allocated_count=AsyncMock(return_value=ready),
    )
    fleet.allocated_count.side_effect = lambda model, exclude_revision=None: (
        0 if exclude_revision is not None else fleet.allocated_count.return_value
    )
    data = {
        "serving_release": {"revision": REVISION, "retired": []},
        MODEL: {"modal_slots": max(0, 4 - ready)},
    }
    state = SimpleNamespace(
        get=AsyncMock(side_effect=data.get),
        put=AsyncMock(side_effect=lambda key, value: data.__setitem__(key, value)),
    )
    control = SharedCapacity(fleet, lambda _: (primary, fallback), state, REVISION)
    return control, primary, fallback


@pytest.mark.anyio
async def test_no_lambda_capacity_leaves_all_four_slots_for_modal():
    control, primary, fallback = controller()
    await control.reconcile_model(MODEL)
    assert await control.choose(MODEL) == "modal"
    primary.update_autoscaler.aio.assert_awaited_once_with(
        min_containers=2, max_containers=4, buffer_containers=0
    )
    fallback.update_autoscaler.aio.assert_awaited_once_with(
        min_containers=0, max_containers=4, buffer_containers=0, scaledown_window=60
    )


@pytest.mark.anyio
async def test_four_ready_lambda_workers_route_all_requests_and_drain_modal():
    control, _primary, fallback = controller(ready=4, modal_runners=1)
    await control.reconcile_model(MODEL)
    assert await control.choose(MODEL) == "lambda"
    options = fallback.update_autoscaler.aio.await_args.kwargs
    assert options["min_containers"] == options["buffer_containers"] == 0
    assert options["scaledown_window"] == 2


@pytest.mark.anyio
async def test_modal_demand_keeps_requesting_lambda_scaleup():
    control, primary, _ = controller(running=4 * sequence_capacity(MODEL))
    await control.reconcile_model(MODEL)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 4
    # Minute reconciliation retries the desired floor even if no worker started.
    await control.reconcile_model(MODEL)
    assert primary.update_autoscaler.aio.await_count == 2


@pytest.mark.anyio
async def test_handoff_boots_one_then_waits_for_old_modal_gpu_to_drain():
    control, _, fallback = controller(ready=0, modal_runners=4)
    await control.before_launch(MODEL, REVISION, allocated=0)
    with pytest.raises(NoCapacityError):
        await control.before_launch(MODEL, REVISION, allocated=1)
    control.fleet.ready_count.return_value = 1
    with pytest.raises(NoCapacityError):
        await control.before_launch(MODEL, REVISION, allocated=1)
    fallback.health.get_current_stats.aio.return_value.num_total_runners = 3
    await control.before_launch(MODEL, REVISION, allocated=1)
    assert fallback.update_autoscaler.aio.await_args.kwargs["max_containers"] == 3


@pytest.mark.anyio
async def test_busy_partial_lambda_pool_uses_modal_but_full_pool_does_not_overflow():
    control, primary, _ = controller(ready=2)
    primary.health.get_current_stats.aio.return_value.num_running_inputs = 2 * sequence_capacity(
        MODEL
    )
    assert await control.choose(MODEL) == "modal"
    control.fleet.ready_count.return_value = 4
    assert await control.choose(MODEL) == "lambda"


@pytest.mark.anyio
async def test_old_controller_cannot_reconfigure_new_deployment():
    control, primary, fallback = controller()
    control.state.get.side_effect = lambda key: (
        {"revision": "b" * 40, "retired": [REVISION]} if key == "serving_release" else None
    )
    await control.reconcile()
    primary.update_autoscaler.aio.assert_not_awaited()
    fallback.update_autoscaler.aio.assert_not_awaited()
    with pytest.raises(NoCapacityError):
        await control.before_launch(MODEL, REVISION, 0)
    with pytest.raises(RuntimeError):
        await control.activate(REVISION)


@pytest.mark.anyio
async def test_each_handoff_preserves_four_slots_and_at_most_one_booting_gpu():
    for ready in range(4):
        control, _, fallback = controller(ready=ready, modal_runners=4 - ready)
        await control.before_launch(MODEL, REVISION, allocated=ready)
        assert fallback.update_autoscaler.aio.await_args.kwargs["max_containers"] == 4 - ready
        # The replacement has started, but cannot take traffic before readiness.
        control.fleet.allocated_count.return_value = ready + 1
        with pytest.raises(NoCapacityError):
            await control.before_launch(MODEL, REVISION, allocated=ready + 1)
        assert (await control.reconcile_model(MODEL))[0] == ready
        assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


@pytest.mark.anyio
async def test_unconfirmed_lambda_allocations_reserve_budget_until_cleanup():
    control, _, fallback = controller()
    control.fleet.allocated_count.return_value = 4
    await control.reconcile_model(MODEL)
    assert fallback.update_autoscaler.aio.await_args.kwargs["max_containers"] == 1
    with pytest.raises(NoCapacityError):
        await control.before_launch(MODEL, REVISION, allocated=4)


def zero_floor(model):
    control, primary, fallback = controller()
    now = [1000]
    state = {"serving_release": {"revision": REVISION, "retired": []}, model: {"modal_slots": 2}}

    async def get(key):
        return state.get(key)

    async def put(key, value):
        state[key] = value

    control.state = SimpleNamespace(get=get, put=put)
    control.clock = lambda: now[0]
    return control, primary, fallback, now


@pytest.mark.anyio
async def test_one_off_requests_stay_on_modal_and_never_launch_lambda():
    model = "Qwen/Qwen3.5-4B"
    control, primary, _, now = zero_floor(model)
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    assert await control.choose(model) == "modal"
    # The request finished before the minute sample: still remembered as recent demand, but a
    # single request is served by the Modal fallback instead of buying an hour-billed Lambda VM.
    now[0] += 60
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    with pytest.raises(NoCapacityError, match="idle"):
        await control.before_launch(model, REVISION, allocated=0)


@pytest.mark.anyio
async def test_sustained_short_requests_boot_lambda_then_return_to_zero():
    model = "Qwen/Qwen3.5-4B"
    control, primary, fallback, now = zero_floor(model)
    assert await control.choose(model) == "modal"
    # Requests keep arriving inside the demand window until the streak is sustained.
    for _ in range(SUSTAINED_DEMAND_SECONDS // 60):
        now[0] += 60
        assert await control.choose(model) == "modal"
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 1
    control.fleet.ready_count.return_value = 1
    control.fleet.allocated_count.return_value = 1
    assert await control.choose(model) == "lambda"
    now[0] += DEMAND_WINDOW_SECONDS + 1
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0

    with pytest.raises(NoCapacityError, match="idle"):
        await control.before_launch(model, REVISION, allocated=1)


@pytest.mark.anyio
async def test_a_gap_in_demand_restarts_the_streak():
    model = "Qwen/Qwen3.5-4B"
    control, primary, _, now = zero_floor(model)
    await control.choose(model)
    now[0] += DEMAND_WINDOW_SECONDS  # The streak lapses before demand returns.
    restarted = now[0]
    await control.choose(model)
    while now[0] + 60 < restarted + SUSTAINED_DEMAND_SECONDS:
        now[0] += 60
        await control.choose(model)
    now[0] = restarted + SUSTAINED_DEMAND_SECONDS - 1
    await control.choose(model)
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    now[0] += 1
    await control.choose(model)
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 1


@pytest.mark.anyio
@pytest.mark.parametrize(("allocated", "expected"), [(4, "modal"), (5, "lambda")])
async def test_health_loss_refreshes_zero_slots_without_exceeding_handoff_budget(
    allocated, expected
):
    control, _, fallback = controller()
    control.fleet.allocated_count.return_value = allocated
    state = {MODEL: {"modal_slots": 0}}

    async def get(key):
        return state.get(key)

    async def put(key, value):
        state[key] = value

    control.state = SimpleNamespace(get=get, put=put)
    # Mimic the independent routing function asking the serialized controller
    # to refresh, without accessing provider credentials on the request path.
    control.refresh = AsyncMock(side_effect=control.reconcile_model)
    assert await control.choose(MODEL) == expected
    control.refresh.assert_awaited_once_with(MODEL)
    assert state[MODEL]["modal_slots"] == 5 - allocated
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


def health_loss(allocated):
    control, _, _ = controller()
    control.fleet.allocated_count.return_value = allocated
    state = {MODEL: {"modal_slots": 0}}

    async def get(key):
        return state.get(key)

    async def put(key, value):
        state[key] = value

    control.state = SimpleNamespace(get=get, put=put)
    return control, state


@pytest.mark.anyio
@pytest.mark.parametrize(("allocated", "expected"), [(4, "modal"), (5, "lambda")])
async def test_prompt_background_recheck_keeps_health_loss_routing(allocated, expected):
    control, state = health_loss(allocated)
    control.refresh = BackgroundRefresh(control.reconcile_model, wait=1)
    assert await control.choose(MODEL) == expected
    assert state[MODEL]["modal_slots"] == 5 - allocated
    assert not control.refresh.tasks


@pytest.mark.anyio
async def test_slow_controller_recheck_does_not_block_routing(caplog):
    control, state = health_loss(4)
    release = asyncio.Event()
    calls = []

    async def busy_controller(model):
        calls.append(model)
        await release.wait()  # Serialized behind a slow Lambda VM launch.
        await control.reconcile_model(model)

    control.refresh = BackgroundRefresh(busy_controller, wait=0.05)
    loop = asyncio.get_running_loop()
    started = loop.time()
    # Route on the last published allocation: never blindly start a fallback GPU.
    assert await asyncio.gather(*(control.choose(MODEL) for _ in range(20))) == ["lambda"] * 20
    assert loop.time() - started < 0.5
    assert calls == [MODEL]  # One in-flight recheck shared by every request.
    release.set()
    await asyncio.sleep(0.01)
    assert state[MODEL]["modal_slots"] == 1  # The recheck still lands for later requests.
    assert await control.choose(MODEL) == "modal"
    assert calls == [MODEL]  # Slots are open again: no further recheck.
    assert "took" in caplog.text


@pytest.mark.anyio
async def test_failed_controller_recheck_routes_on_last_allocation(caplog):
    control, state = health_loss(4)
    control.refresh = BackgroundRefresh(AsyncMock(side_effect=RuntimeError("superseded")))
    assert await control.choose(MODEL) == "lambda"
    assert state[MODEL] == {"modal_slots": 0}
    assert "Capacity recheck failed" in caplog.text


class ReleaseState:
    def __init__(self, revision):
        self.data = {"serving_release": {"revision": revision, "retired": []}}

    async def get(self, key):
        return self.data.get(key)

    async def put(self, key, value):
        self.data[key] = value


@pytest.mark.anyio
async def test_controller_upgrade_preserves_serving_until_replacement_activation():
    control, primary, _ = controller()
    state = ReleaseState(REVISION)
    control.state = state
    control.revision = "b" * 40  # New controller is deployed before serving.
    await control.activate(REVISION)  # Existing serving router cold start.
    await control.before_launch(MODEL, REVISION, allocated=0)  # Existing pool replenishment.
    assert (await control.serving_release())["revision"] == REVISION
    assert await control.active()
    primary.update_autoscaler.aio.reset_mock()
    await control.reconcile()  # Minute autoscaling still works after a failed serving deploy.
    assert primary.update_autoscaler.aio.await_count > 0

    await control.activate(control.revision)
    assert (await control.serving_release())["revision"] == control.revision
    with pytest.raises(RuntimeError):
        await control.activate(REVISION)
    with pytest.raises(NoCapacityError):
        await control.before_launch(MODEL, REVISION, allocated=0)
    await control.before_launch(MODEL, control.revision, allocated=0)
    old = SharedCapacity(control.fleet, control.pools, state, REVISION)
    assert not await old.active()
    with pytest.raises(RuntimeError):
        await old.activate(REVISION)


@pytest.mark.anyio
async def test_failed_activation_keeps_old_serving_revision_usable():
    control, primary, _ = controller()
    control.state = ReleaseState(REVISION)
    control.revision = "b" * 40
    primary.update_autoscaler.aio.side_effect = RuntimeError("pool update failed")
    with pytest.raises(ExceptionGroup):
        await control.activate(control.revision)
    assert (await control.serving_release()) == {"revision": REVISION, "retired": []}
    await control.activate(REVISION)  # Admission does not depend on retrying the failed update.
    primary.update_autoscaler.aio.side_effect = None
    await control.before_launch(MODEL, REVISION, allocated=0)


@pytest.mark.anyio
async def test_rolling_activation_routes_by_new_revision_but_budgets_all_workers():
    from flash.serving.lambda_cloud.fleet import Fleet
    from tests.serving.test_lambda_fleet import Ledger

    old, new = REVISION, "b" * 40
    ledger = Ledger()
    for i in range(4):
        await ledger.put(str(i), {"model": MODEL, "revision": old, "ready_at": 100, "gpu": "H100"})
    api = SimpleNamespace(call=AsyncMock(return_value=[]))
    fleet = Fleet(api, ledger, "dev", clock=lambda: 100)
    primary, fallback = pool(), pool()
    state = ReleaseState(old)
    control = SharedCapacity(fleet, lambda _: (primary, fallback), state, new)
    assert await fleet.ready_count(MODEL) == 4
    assert await fleet.ready_count(MODEL, revision=new) == 0

    await control.activate(new)
    # Candidate reconciliation happens before the release switch, so it must
    # explicitly use the candidate SHA instead of the previous active SHA.
    assert state.data[MODEL]["modal_slots"] == 1
    await control.reconcile_model(MODEL)
    assert await fleet.allocated_count(MODEL) == 4
    assert await control.choose(MODEL) == "modal"
    assert fallback.update_autoscaler.aio.await_args.kwargs["max_containers"] == 1
    state.data["demand_since:" + MODEL] -= SUSTAINED_DEMAND_SECONDS  # Demand has lasted.
    # Do not allocate a sixth GPU while four old GPUs and a fallback slot exist.
    with pytest.raises(NoCapacityError, match="handoff"):
        await control.before_launch(MODEL, new, allocated=4)

    # As old workers drain, the budget returns; they never became routing-ready
    # just because a still newer controller was deployed.
    ledger.data["0"]["released"] = True
    ledger.data["1"]["released"] = True
    await control.before_launch(MODEL, new, allocated=2)
    await ledger.put("new", {"model": MODEL, "revision": new, "ready_at": 100, "gpu": "H100"})
    control.revision = "c" * 40
    await control.reconcile_model(MODEL)
    assert await control.choose(MODEL) == "lambda"
    assert await fleet.allocated_count(MODEL) == 3
    assert await fleet.ready_count(MODEL, revision=new) == 1
    assert state.data[MODEL]["modal_slots"] == 1

    ledger.data["2"]["ready_at"] = 0  # An unhealthy old worker still consumes budget.
    await control.before_launch(MODEL, new, allocated=3)
    assert await fleet.allocated_count(MODEL) == 3


@pytest.mark.anyio
@pytest.mark.parametrize("model", lambda_models())
async def test_dev_cold_start_demand_and_return_to_zero(model):
    control, primary, fallback = controller()
    control.fleet.environment = "dev"
    control.clock = lambda: 1000
    await control.activate(REVISION)
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    with pytest.raises(NoCapacityError, match="idle"):
        await control.before_launch(model, REVISION, allocated=0)

    assert await control.choose(model) == "modal"
    # A first request alone stays on the fallback; demand that lasts starts Lambda.
    with pytest.raises(NoCapacityError, match="idle"):
        await control.before_launch(model, REVISION, allocated=0)
    for elapsed in range(60, SUSTAINED_DEMAND_SECONDS + 1, 60):
        control.clock = lambda elapsed=elapsed: 1000 + elapsed
        assert await control.choose(model) == "modal"
    await control.before_launch(model, REVISION, allocated=0)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 1
    maximum = policy_for(model).max_capacity
    fallback.health.get_current_stats.aio.return_value.backlog = maximum * sequence_capacity(model)
    control.clock = lambda: 1000 + SUSTAINED_DEMAND_SECONDS + DEMAND_WINDOW_SECONDS + 1
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == maximum
    # Capacity retries continue while demand exists, even after the recent-request window.
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == maximum
    fallback.health.get_current_stats.aio.return_value.backlog = 0
    await control.reconcile_model(model)
    assert primary.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


def _policy(monkeypatch, **knobs):
    from flash.serving.app import inference_provider

    monkeypatch.setitem(
        inference_provider.MODEL_POLICIES,
        MODEL,
        inference_provider.ModelPolicy(max_capacity=4, lambda_gpus=["H100"], **knobs),
    )


@pytest.mark.anyio
async def test_modal_idle_window_and_warm_floor_knobs_reach_the_fallback(monkeypatch):
    _policy(monkeypatch, modal_idle_seconds=300, modal_warm_floor=1)
    control, _primary, fallback = controller()
    await control.reconcile_model(MODEL)
    fallback.update_autoscaler.aio.assert_awaited_once_with(
        min_containers=1, max_containers=4, buffer_containers=0, scaledown_window=300
    )


@pytest.mark.anyio
async def test_ready_lambda_workers_drain_modal_despite_its_warm_floor(monkeypatch):
    _policy(monkeypatch, modal_idle_seconds=300, modal_warm_floor=2)
    control, _primary, fallback = controller(ready=1)
    control.state.put.side_effect(f"demand:{MODEL}", 0)  # an idle model wants no extra worker
    await control.reconcile_model(MODEL)
    options = fallback.update_autoscaler.aio.await_args.kwargs
    assert (options["min_containers"], options["scaledown_window"]) == (0, 2)


@pytest.mark.anyio
async def test_warm_floor_never_exceeds_the_fallback_ceiling(monkeypatch):
    _policy(monkeypatch, modal_warm_floor=4)
    control, _primary, fallback = controller(ready=3)
    control.fleet.ready_count.return_value = 3
    await control.reconcile_model(MODEL)
    options = fallback.update_autoscaler.aio.await_args.kwargs
    assert options["min_containers"] <= options["max_containers"]


@pytest.mark.anyio
async def test_deploy_holds_one_modal_engine_warm_for_its_window(monkeypatch):
    _policy(monkeypatch, deploy_warm_seconds=600)
    now = [1_000.0]
    control, _primary, fallback = controller()
    control.clock = lambda: now[0]
    assert await control.note_deploy(MODEL) is True
    await control.reconcile_model(MODEL)
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 1
    assert fallback.update_autoscaler.aio.await_args.kwargs["scaledown_window"] == 60
    now[0] += 600
    await control.reconcile_model(MODEL)
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


@pytest.mark.anyio
async def test_deploy_window_is_off_by_default():
    control, _primary, fallback = controller()
    assert await control.note_deploy(MODEL) is False
    await control.reconcile_model(MODEL)
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


@pytest.mark.anyio
async def test_dev_never_holds_a_modal_floor(monkeypatch):
    _policy(monkeypatch, modal_warm_floor=1, deploy_warm_seconds=600)
    control, _primary, fallback = controller()
    control.fleet.environment = "dev"
    await control.note_deploy(MODEL)
    await control.reconcile_model(MODEL)
    assert fallback.update_autoscaler.aio.await_args.kwargs["min_containers"] == 0


@pytest.mark.anyio
async def test_warm_floor_never_boots_a_gpu_when_lambda_holds_every_slot(monkeypatch):
    _policy(monkeypatch, modal_warm_floor=1, deploy_warm_seconds=600)
    control, _primary, fallback = controller()
    await control.note_deploy(MODEL)
    control.fleet.allocated_count.return_value = 5  # four draining workers + one booting
    await control.reconcile_model(MODEL)
    options = fallback.update_autoscaler.aio.await_args.kwargs
    assert (options["min_containers"], options["max_containers"]) == (0, 1)
