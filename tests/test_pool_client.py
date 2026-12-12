"""Flash Pool config parsing, credentials, the `flash.pool.connect` broker and the CLI surface."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import types

import pytest

from flash.client.http import ApiError
from flash.server.pool import config as pool_config
from flash.server.pool.config import PoolConfigError, parse_models, parse_static_workers
from flash.server.pool.provisioners import WorkerLaunch, user_data
from flash.server.pool.tokens import admin_token, session_token, worker_tls


def test_models_default_to_no_warm_floor():
    models = parse_models("Qwen/Qwen3.5-9B-Base:max=2,Qwen/Qwen3.5-0.8B-Base")
    assert models["Qwen/Qwen3.5-9B-Base"].min_workers == 0
    assert models["Qwen/Qwen3.5-9B-Base"].max_workers == 2
    assert models["Qwen/Qwen3.5-0.8B-Base"].min_workers == 0
    assert models["Qwen/Qwen3.5-0.8B-Base"].max_workers == 1
    assert models["Qwen/Qwen3.5-0.8B-Base"].gpu == "H100"
    assert parse_models("") == {}


@pytest.mark.parametrize(
    "raw",
    ["Qwen:max=1", "Qwen/A:min=2:max=1", "Qwen/A:bogus=1", "Qwen/A:max=x", "Qwen/A,Qwen/A"],
)
def test_bad_model_config_is_refused(raw):
    with pytest.raises(PoolConfigError):
        parse_models(raw)


def test_static_workers_and_providers_parse(monkeypatch):
    rows = parse_static_workers(
        json.dumps([{"worker_id": "w1", "base_model": "Qwen/A", "url": "https://h:8443/"}])
    )
    assert rows[0].url == "https://h:8443"
    with pytest.raises(PoolConfigError):
        parse_static_workers('[{"worker_id": "w1"}]')
    monkeypatch.setenv("FLASH_POOL_PROVIDERS", "nebius,lambda")
    assert pool_config.settings().providers == ("nebius", "lambda")
    monkeypatch.setenv("FLASH_POOL_PROVIDERS", "modal")
    with pytest.raises(PoolConfigError):
        pool_config.settings()


def test_tokens_match_the_worker_contract(monkeypatch):
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "secret")
    expected = hmac.new(
        b"secret", json.dumps(["flash-pool-session-v1", "ps-1", "org-a"]).encode(), hashlib.sha256
    ).hexdigest()
    assert session_token("ps-1", "org-a") == expected
    admin = hmac.new(
        b"secret", json.dumps(["flash-pool-admin-v1", "pw-1"]).encode(), hashlib.sha256
    ).hexdigest()
    assert admin_token("pw-1") == admin
    assert session_token("ps-1", "org-b") != expected
    tls = worker_tls("pw-1")
    assert tls == worker_tls("pw-1")  # derived: the plane never stores it
    assert tls["cert"].startswith("-----BEGIN CERTIFICATE-----")
    monkeypatch.delenv("FREESOLO_INTERNAL_KEY")
    with pytest.raises(RuntimeError):
        session_token("ps-1", "org-a")


def test_user_data_keeps_secrets_out_of_argv(monkeypatch):
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "secret")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    spec = WorkerLaunch(
        "pw-1",
        "Qwen/A",
        "H100",
        "ghcr.io/x/worker:1",
        "python -m flash.pool.worker",
        8443,
        16,
        tls={"cert": "C", "key": "K"},
    )
    text = user_data(spec)
    assert text.startswith("#cloud-config\n")
    config = json.loads(text.split("\n", 1)[1])
    (env_file, _cert, key) = config["write_files"]
    assert env_file["permissions"] == "0600"
    assert "FREESOLO_INTERNAL_KEY=secret" in env_file["content"]
    assert "HF_TOKEN=hf_x" in env_file["content"]
    assert key["permissions"] == "0600"
    command = config["runcmd"][0][2]
    assert "secret" not in command
    assert "--gpus all" in command


class _FakeApi:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def _request(self, method, path, body=None, timeout=None, require=None):
        self.calls.append((method, path, body))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _opened(**extra):
    return {
        "session_id": "ps-1",
        "url": "https://1.2.3.4:8443",
        "token": "tok",
        "base_model": "Qwen/A",
        "tls_cert": None,
        **extra,
    }


def test_connect_waits_out_a_cold_pool(monkeypatch):
    from flash.pool import broker

    warming = ApiError(
        503, "warming", detail={"code": "pool_warming", "retry_after": 3, "queue_position": 1}
    )
    api = _FakeApi([warming, warming, _opened()])
    slept = []
    monkeypatch.setattr(broker.time, "sleep", slept.append)
    session = broker.connect("Qwen/A", lora_rank=16, api=api, wait_seconds=600)
    assert isinstance(session, broker.PoolSession)
    assert session.url == "https://1.2.3.4:8443"
    assert slept == [3.0, 3.0]
    assert api.calls[0][2]["lora_rank"] == 16


def test_connect_gives_up_after_the_wait_and_raises_other_errors(monkeypatch):
    from flash.pool import broker

    api = _FakeApi([ApiError(402, "no balance", detail={"code": "insufficient_balance"})])
    with pytest.raises(ApiError):
        broker.connect("Qwen/A", api=api)
    api = _FakeApi([ApiError(503, "warming", detail={"retry_after": 1})])
    with pytest.raises(ApiError):
        broker.connect("Qwen/A", api=api, wait_seconds=0)


def test_connect_returns_the_worker_client_when_installed(monkeypatch):
    from flash.pool import broker

    class TrainingClient:
        def __init__(self, url, token, session_id):
            self.args = (url, token, session_id)

    module = types.ModuleType("flash.pool.client")
    module.TrainingClient = TrainingClient
    monkeypatch.setitem(sys.modules, "flash.pool.client", module)
    client = broker.connect("Qwen/A", api=_FakeApi([_opened()]))
    assert isinstance(client, TrainingClient)
    assert client.args == ("https://1.2.3.4:8443", "tok", "ps-1")


def test_flash_pool_connect_is_the_package_entry():
    import flash.pool

    assert callable(flash.pool.connect)
    assert flash.pool.connect.__module__ == "flash.pool.broker"


def test_cli_pool_commands_parse():
    from flash.cli.commands.ops.pool import cmd_pool_close, cmd_pool_models, cmd_pool_sessions
    from flash.cli.parsing.main import _build_parser

    parser = _build_parser()
    assert parser.parse_args(["pool", "models"]).func is cmd_pool_models
    assert parser.parse_args(["pool", "sessions"]).func is cmd_pool_sessions
    assert parser.parse_args(["pool", "sessions", "list", "--all"]).all is True
    args = parser.parse_args(["pool", "sessions", "close", "ps-1", "--no-save"])
    assert args.func is cmd_pool_close
    assert (args.session_id, args.no_save) == ("ps-1", True)


def test_cli_pool_models_renders_prices(monkeypatch, capsys):
    from flash.cli.commands.ops import pool as pool_cli
    from flash.pool import broker

    monkeypatch.setattr(
        broker,
        "list_models",
        lambda: [
            {
                "base_model": "Qwen/Qwen3.5-9B-Base",
                "warm_workers": 0,
                "max_workers": 2,
                "prices_usd_per_1m_tokens": {
                    "prefill": "0.0799",
                    "cached_prefill": "0.0160",
                    "sample": "0.2716",
                    "train": "0.2397",
                },
            }
        ],
    )
    assert pool_cli.cmd_pool_models(types.SimpleNamespace(json=False)) == 0
    out = capsys.readouterr().out
    assert "Qwen/Qwen3.5-9B-Base" in out
    assert "0.2397" in out
