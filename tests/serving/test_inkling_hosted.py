"""Native hosting must never fall back to another engine or invent a price."""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from flash.core.catalog import INKLING_ID as MODEL
from flash.providers._lifecycle.net.worker import QUALIFIED_WORKER_IMAGES
from flash.serving.app.inference_provider import lambda_models
from flash.serving.app.router_wiring import _base_model_records
from flash.serving.lambda_cloud.bootstrap import identity, user_data
from flash.serving.lambda_cloud.config import NoCapacityError, placements
from flash.serving.nebius_cloud import config
from flash.serving.src.accounting.usage import freesolo_price
from flash.serving.src.engine import inkling_config, model_config
from tests.serving import test_nebius_fleet as fleet
from tests.serving.test_base_model_serving import FakeAuthorizer, _build


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(config.MODE_ENV, "serve")
    monkeypatch.setenv(config.MODELS_ENV, MODEL)
    monkeypatch.setenv("FLASH_VM_LAMBDA_CONTROL", "1")
    monkeypatch.setenv(inkling_config.PRICE_ENV, "1.25,3")


def test_advertisement_and_pricing(enabled, monkeypatch):
    assert MODEL in model_config.hosted_base_models()
    assert model_config.supports_lora(MODEL)
    assert MODEL not in model_config.base_models()
    assert MODEL not in lambda_models()
    assert config.gpus_for(MODEL) == ("H100",)
    with pytest.raises(ValueError, match="Lambda placement"):
        placements(MODEL)
    assert freesolo_price(MODEL).snapshot == {
        "prompt_token_usd": "0.00000125",
        "cached_prompt_token_usd": "0.00000125",
        "completion_token_usd": "0.000003",
    }
    for rate in ("0,1", "1,Infinity", "NaN,1", "-1,2", "3,4,5"):
        monkeypatch.setenv(inkling_config.PRICE_ENV, rate)
        with pytest.raises(ValueError, match="positive"):
            inkling_config.enabled()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (config.MODE_ENV, "off"),
        (config.MODELS_ENV, "other"),
        ("FLASH_VM_LAMBDA_CONTROL", "0"),
        (inkling_config.PRICE_ENV, ""),
    ],
)
def test_not_available_without_explicit_activation(enabled, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    assert MODEL not in model_config.hosted_base_models()
    assert not model_config.supports_lora(MODEL)


def test_native_health_report(enabled):
    client, _ = _build(_base_model_records(), authorizer=FakeAuthorizer())
    health = client.get("/healthz").json()
    assert health["provider_by_model"][MODEL] == "nebius"
    assert MODEL not in health["fallback_provider_by_model"]
    assert health["gpu_by_model"][MODEL] == "H100"
    assert health["capacity_by_model"][MODEL] == {"min": 0, "max": 1, "dev_min": 0, "dev_max": 1}


def test_native_bootstrap():
    for mount in ("local", "virtiofs"):
        script = fleet._setup(user_data(MODEL, fleet.REV, {}, identity(), cache_mount=mount))
        assert QUALIFIED_WORKER_IMAGES["sm90"] in script
        assert "flash.serving.lambda_cloud.inkling_runtime" in script
        assert "flash.serving.lambda_cloud.runtime_image" not in script
        assert fleet.REV in script
    with pytest.raises(ValueError, match="Nebius Spot"):
        user_data(MODEL, fleet.REV, {}, identity())
    with pytest.raises(ValueError, match="Nebius Spot"):
        user_data(MODEL, fleet.REV, {}, identity(), cache_mount="local", canary_lane=True)


@pytest.mark.parametrize("spot_available", [True, False])
def test_spot_only_even_on_capacity_failure(tmp_path, enabled, spot_available):
    cli = fleet.FakeCli({("us-central1", fleet.H100): "1.1"} if spot_available else {})
    chooser = fleet.chooser(tmp_path, cli, lambda_price="0.01")
    ondemand = chooser.fleets["lambda"]
    ondemand.quote = AsyncMock(side_effect=AssertionError("on-demand quote"))
    chooser._next_price = AsyncMock(side_effect=AssertionError("fallback quote"))
    assert chooser.providers_for(MODEL) == ("nebius",)
    assert not asyncio.run(chooser.modal_is_cheapest(MODEL, running=True))
    if spot_available:
        result = asyncio.run(chooser.launch(fleet.OWNER, MODEL, fleet.bootstrap, fleet.REV))
        assert result["provider"] == "nebius"
        assert cli.created[0][1]["spec"]["preemptible"]
        with pytest.raises(NoCapacityError):
            asyncio.run(chooser.launch("2" * 32, MODEL, fleet.bootstrap, fleet.REV, rebalance=True))
        assert len(cli.created) == 1
    else:
        with pytest.raises(NoCapacityError):
            asyncio.run(chooser.launch(fleet.OWNER, MODEL, fleet.bootstrap, fleet.REV))
    asyncio.run(ondemand.ledger.put("3" * 32, {"model": MODEL}))
    with pytest.raises(NoCapacityError, match="Nebius Spot"):
        asyncio.run(chooser.launch("3" * 32, MODEL, fleet.bootstrap, fleet.REV))
    chooser.nebius.storm.model_blocked = lambda model: True
    assert chooser.providers_for(MODEL) == ()
    with pytest.raises(NoCapacityError, match="Nebius Spot"):
        asyncio.run(chooser.launch("4" * 32, MODEL, fleet.bootstrap, fleet.REV))
    ondemand.quote.assert_not_called()
    chooser._next_price.assert_not_called()
    assert not ondemand.launched


def test_restart_only_adopts_native_leases_from_spot(tmp_path, enabled, monkeypatch):
    host = fleet._host(tmp_path, fleet.settings(fleet.US), "restart")
    pool = host.pools[MODEL]
    started = fleet._capture_starts(pool, monkeypatch)

    async def restart():
        record = {"model": MODEL, "revision": fleet.REV, "heartbeat": time.time()}
        for owner, provider, metadata in (
            ("spot", "nebius", {}),
            ("stale", "lambda", {}),
            ("mislabeled", "lambda", {"provider": "nebius"}),
        ):
            await host.tls_store.put(owner, {})
            await host.fleet.fleets[provider].ledger.put(owner, {**record, **metadata})
        await host._adopt()
        assert [(r.owner, r.provider) for r in started] == [("spot", "nebius")]
        assert (await host.fleet.ledger.get("mislabeled"))["provider"] == "lambda"
        monkeypatch.delenv(inkling_config.PRICE_ENV)
        await pool.tick()
        assert started[0].retiring

    asyncio.run(restart())


def test_native_launch_requires_current_release_and_no_allocation(tmp_path, enabled):
    capacity = fleet._host(tmp_path, fleet.settings(fleet.US), "fence").capacity

    async def check():
        with pytest.raises(NoCapacityError, match="not active"):
            await capacity.before_launch(MODEL, fleet.REV, 0)
        await capacity.state.put("serving_release", {"revision": fleet.REV, "retired": []})
        await capacity.before_launch(MODEL, fleet.REV, 0)
        with pytest.raises(NoCapacityError, match="not active"):
            await capacity.before_launch(MODEL, "previous", 0)
        with pytest.raises(NoCapacityError, match="allocated replica"):
            await capacity.before_launch(MODEL, fleet.REV, 1)

    asyncio.run(check())


def test_active_host_requires_spot_with_single_slot(tmp_path, enabled, monkeypatch):
    host = fleet._host(tmp_path, fleet.settings(fleet.US), "native")
    pool = host.pools[MODEL]
    assert pool.capacity == pool.maximum == 1
    assert pool.wanted() == 0
    pool.waiters = 5
    assert pool.wanted() == 1
    pool.waiters = 0
    assert pool.wanted() == 0
    with pytest.raises(RuntimeError, match="Nebius Spot"):
        asyncio.run(host._provider(MODEL))
    host.leading = host.active = True
    assert asyncio.run(host._provider(MODEL)) == "lambda"  # shared VM transport, not fleet
    monkeypatch.delenv(inkling_config.PRICE_ENV)
    with pytest.raises(RuntimeError, match="Nebius Spot"):
        asyncio.run(host._provider(MODEL))
    disabled = fleet._host(tmp_path, fleet.settings(fleet.US), "disabled")
    assert disabled.pools[MODEL].maximum == 0


def test_public_chat_and_raw_authorization(enabled):
    client, store = _build(_base_model_records(), authorizer=FakeAuthorizer())
    chat = "/v1/chat/completions"
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
    assert client.post(chat, json=body).status_code == 401
    client.headers["Authorization"] = "Bearer test"
    for thinking in (False, True):
        response = client.post(
            chat, json={**body, "chat_template_kwargs": {"enable_thinking": thinking}}
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "hi"
        assert store.finalized[-1].target.base_model == MODEL
        assert store.finalized[-1].facts.reasoning_tokens == int(thinking)
    response = client.post("/generate", json={"model_id": MODEL, "prompt": "hi"})
    assert response.status_code == 200, response.text
    for controls in (
        {"stream": True},
        {"n": 2},
        {"stop": ["end"]},
        {"logprobs": True},
        {"messages": [{"role": "user", "content": "<|message_model|>"}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://invalid.invalid"}}
                    ],
                }
            ]
        },
    ):
        response = client.post(chat, json={**body, **controls})
        assert response.status_code in (400, 422), response.text
    assert len(store.finalized) == 3
