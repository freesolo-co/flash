"""Custom training on Nebius Spot: direct pinned-TLS sessions, automatic saves, preemption recovery."""

import itertools
import json
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.client.http import ClientError
from flash.schema import ConfigError, spec_from_dict


@pytest.fixture(autouse=True)
def internal_key(monkeypatch):
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "test-internal-key")


def custom_raw(**gpu):
    return {
        "model": "Qwen/Qwen3.5-9B",
        "algorithm": "custom",
        "environment": {"id": "acme/support/answers"},
        "project": "11111111-1111-4111-8111-111111111111",
        "custom": {"file": "algorithm.py"},
        "train": {"max_steps": 6},
        "gpu": gpu,
    }


# --- placement and schema -------------------------------------------------------------------


def test_custom_spot_spec_parses_with_automatic_saves_on_one_gpu():
    spec = spec_from_dict(custom_raw(spot=True))
    assert spec.gpu.provider == "spot"
    assert spec.train.save_every is None  # Spot recovery saves are automatic and time-based


def test_custom_spot_rejects_manual_interval_and_two_gpus():
    raw = custom_raw(spot=True)
    raw["train"]["save_every"] = 3
    with pytest.raises((ConfigError, ValueError), match="time-based and automatic"):
        spec_from_dict(raw)
    with pytest.raises(ConfigError, match="count is no longer supported"):
        spec_from_dict(custom_raw(spot=True, count=2))


def test_custom_gpu_shape_keeps_modal_default_and_allows_one_spot_gpu():
    from flash.providers.core.base import custom_gpu_shape

    assert custom_gpu_shape("Qwen/Qwen3.5-9B", "", ("H100",), None)[0] == "modal"
    assert custom_gpu_shape("Qwen/Qwen3.5-9B", "modal", ("H100",), 2)[3] == 2
    assert custom_gpu_shape("Qwen/Qwen3.5-9B", "spot", ("H100",), None) == ("spot", "H100", (), 1)
    with pytest.raises(ValueError, match="exactly one GPU"):
        custom_gpu_shape("Qwen/Qwen3.5-9B", "spot", ("H100",), 2)
    with pytest.raises(ValueError, match="managed Modal GPUs or one Spot GPU"):
        custom_gpu_shape("Qwen/Qwen3.5-9B", "lambda", ("H100",), 1)


# --- per-attempt TLS identity ---------------------------------------------------------------


def test_session_tls_is_deterministic_per_attempt():
    from flash.custom.managed import session_tls

    first = session_tls("run-a", 0)
    assert first == session_tls("run-a", 0)  # reconciled relaunches serve the same identity
    assert first["cert"] != session_tls("run-a", 1)["cert"]
    assert first["cert"] != session_tls("run-b", 0)["cert"]
    assert "PRIVATE KEY" in first["key"]
    assert "CERTIFICATE" in first["cert"]


class _Status(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"session_id": "s1", "step": 4, "sequence": 9, "model_version": 2})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def tls_status_server(tmp_path):
    from flash.custom.managed import session_tls

    identity = session_tls("run-a", 3)
    (tmp_path / "cert.pem").write_text(identity["cert"])
    (tmp_path / "key.pem").write_text(identity["key"])
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    server = HTTPServer(("127.0.0.1", 0), _Status)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"https://127.0.0.1:{server.server_address[1]}", identity
    server.shutdown()


def test_training_client_pins_the_attempt_certificate(tls_status_server):
    from flash.custom.client import TrainingClient
    from flash.custom.managed import session_tls

    url, identity = tls_status_server
    client = TrainingClient(url, api_key="token", timeout=10, tls_cert=identity["cert"])
    assert (client.session_id, client.step) == ("s1", 4)
    # another attempt's (or anyone else's) certificate is not trusted.
    with pytest.raises(ClientError):
        TrainingClient(url, api_key="token", timeout=10, tls_cert=session_tls("run-a", 4)["cert"])
    # and no public-CA fallback without a pin.
    with pytest.raises(ClientError):
        TrainingClient(url, api_key="token", timeout=10)


# --- Nebius launch and connection ------------------------------------------------------------


def _payload(algorithm):
    return {"job_spec_json": json.dumps({"algorithm": algorithm}), "run_id": "r", "attempt": 0}


def _spot_remote(run_id="spot-run", attempt=2):
    return {
        "provider": "spot",
        "instance_id": "computeinstance-test",
        "name": "flash-spot-run-2",
        "run_id": run_id,
        "hf_repo": "owner/repo",
        "phase": "custom",
        "gpu_count": 1,
        "scope": "scope",
        "gpu": "H100",
        "hourly_usd": 1.0,
        "attempt": attempt,
        "started_ts": 1.0,
    }


def _route_client(monkeypatch, remote, *, address="8.8.4.4"):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from flash.providers.nebius import api, handles
    from flash.server.platform.deps import require_key
    from flash.server.routes import custom

    app = FastAPI()
    app.include_router(custom.router)
    app.dependency_overrides[require_key] = lambda: {"id": 1}
    status = SimpleNamespace(
        spec={"algorithm": "custom", "environment": {"id": "acme/support/answers"}},
        state="running",
        remote=remote,
    )
    monkeypatch.setattr(custom, "require_owned_run", lambda run_id, key: status)
    monkeypatch.setattr(handles, "require_scope", lambda handle: None)
    monkeypatch.setattr(api, "public_ip", lambda instance_id: address)
    return TestClient(app)


def test_spot_connection_returns_direct_url_token_and_pinned_certificate(monkeypatch):
    from flash.custom.managed import session_tls, session_token

    response = _route_client(monkeypatch, _spot_remote()).get("/v1/runs/spot-run/custom")
    assert response.status_code == 200
    body = response.json()
    assert body["url"] == "https://8.8.4.4:8000"
    assert body["api_key"] == session_token("spot-run", 2)
    assert body["tls_cert"] == session_tls("spot-run", 2)["cert"]
    assert "key" not in body
    assert "PRIVATE" not in json.dumps(body)


def test_spot_connection_waits_for_an_address_and_rejects_foreign_attempts(monkeypatch):
    client = _route_client(monkeypatch, _spot_remote(), address=None)
    assert client.get("/v1/runs/spot-run/custom").status_code == 425
    foreign = _route_client(monkeypatch, _spot_remote(run_id="other-run"))
    assert foreign.get("/v1/runs/spot-run/custom").status_code == 409


def test_spot_connection_rejects_a_retired_provider_handle_without_a_500(monkeypatch):
    # a run still carrying a Mithril-era handle (bid_... id) after the Nebius switch
    legacy = {**_spot_remote(), "instance_id": "bid_abc123"}
    response = _route_client(monkeypatch, legacy).get("/v1/runs/spot-run/custom")
    assert response.status_code == 409
    assert "retired provider" in response.json()["detail"]


def test_spot_connection_is_retryable_when_ownership_cannot_be_checked(monkeypatch):
    from flash.providers.nebius import handles
    from flash.providers.nebius.client import NebiusApiError

    client = _route_client(monkeypatch, _spot_remote())

    def unreachable(handle):
        raise NebiusApiError

    monkeypatch.setattr(handles, "require_scope", unreachable)
    assert client.get("/v1/runs/spot-run/custom").status_code == 503


# --- worker saves ---------------------------------------------------------------------------


def test_spot_worker_saves_on_the_recovery_clock_and_modal_on_its_interval():
    from flash.core.spec import TrainSpec
    from flash.custom.worker import checkpoint_due
    from flash.engine.worker.train.core.child.checkpoint_schedule import CheckpointClock

    now = [0.0]
    clock = CheckpointClock(clock=lambda: now[0], target_seconds=600)
    train = TrainSpec(save_every=None, save_at_steps=[7], max_steps=10)
    saves = []
    for step in range(1, 11):
        now[0] += 250  # 250 s per step: save before a third step would exceed 600 s
        if checkpoint_due(train, clock, step, 10):
            saves.append(step)
            clock.saved()
    assert saves[0] == 1
    assert 7 in saves
    assert saves[-1] == 10
    assert all(b - a <= 2 for a, b in itertools.pairwise(saves))
    modal = TrainSpec(save_every=4, save_at_steps=[3], max_steps=10)
    assert [s for s in range(1, 11) if checkpoint_due(modal, None, s, 10)] == [3, 4, 8, 10]


# --- controller recovery --------------------------------------------------------------------


def test_replacement_session_only_reconnects_to_a_new_attempt():
    from flash.custom.controller import replacement_session

    previous = SimpleNamespace(session_id="old")
    same = SimpleNamespace(session_id="old")
    new = SimpleNamespace(session_id="new")
    assert replacement_session(None, "r", previous, timeout=1, connect=lambda *a, **k: same) is None
    assert replacement_session(None, "r", previous, timeout=1, connect=lambda *a, **k: new) is new
    ended = Mock(side_effect=ClientError("custom run ended"))
    assert replacement_session(None, "r", previous, timeout=1, connect=ended) is None


# --- billing across attempts ----------------------------------------------------------------


def test_checkpoint_heartbeat_keeps_the_attempts_session_time(monkeypatch, tmp_path):
    import flash.runner.lifecycle.state as runner_state
    import flash.runner.lifecycle.status as runner_status

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = spec_from_dict(custom_raw(spot=True))
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id, state="running", spec=spec.to_dict(), created_at=time.time()
        )
    )
    beat = runner_status.record_heartbeat
    beat(spec.run_id, {"stage": "custom_step", "attempt": 0, "session_seconds": 900.0})
    beat(spec.run_id, {"stage": "checkpoint_deployable", "attempt": 0})  # no session_seconds
    beat(spec.run_id, {"stage": "custom_model_load", "attempt": 1})
    status = runner_status.get_status(spec.run_id)
    assert status.last_heartbeat["session_seconds_prior"] == pytest.approx(900.0)


def test_transient_checkpoint_discovery_failure_retries_the_attempt():
    from flash.custom.worker import _latest_checkpoint_or_retry
    from flash.engine.worker.perf.lifecycle import RetriableInfraError

    def timeout(spec):
        raise TimeoutError("storage timed out")

    def broken(spec):
        raise ValueError("not a storage error")

    with pytest.raises(RetriableInfraError, match="transiently"):
        _latest_checkpoint_or_retry(timeout, None)
    with pytest.raises(ValueError, match="not a storage error"):
        _latest_checkpoint_or_retry(broken, None)
    assert _latest_checkpoint_or_retry(lambda spec: None, None) is None


def test_custom_session_time_accumulates_across_spot_attempts(monkeypatch, tmp_path):
    import flash.runner.lifecycle.state as runner_state
    import flash.runner.lifecycle.status as runner_status
    from flash.custom.billing import session_charge

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = spec_from_dict(custom_raw(spot=True))
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id, state="running", spec=spec.to_dict(), created_at=time.time()
        )
    )
    beat = runner_status.record_heartbeat
    beat(spec.run_id, {"stage": "custom_step", "attempt": 0, "session_seconds": 900.0})
    beat(spec.run_id, {"stage": "custom_waiting", "attempt": 1, "session_seconds": 0})
    beat(spec.run_id, {"stage": "custom_step", "attempt": 1, "session_seconds": 300.0})
    beat(spec.run_id, {"stage": "custom_waiting", "attempt": 2, "session_seconds": 0})
    status = runner_status.get_status(spec.run_id)
    assert status.last_heartbeat["session_seconds_prior"] == pytest.approx(1200.0)

    monkeypatch.setattr(runner_state, "artifacts_dir", lambda _: str(tmp_path))
    (tmp_path / "metrics.json").write_text(json.dumps({"session_seconds": 600.0}))
    status.estimated_cost_usd = 36.0
    wall = spec.custom["max_wall_seconds"]
    assert session_charge(status, spec) == pytest.approx(36.0 * min(1.0, 1800.0 / wall))


def test_spot_first_connection_waits_for_the_run_deadline_not_twenty_minutes():
    from flash.custom.controller import first_connect_timeout

    custom = {"file": "a.py", "max_wall_seconds": 7200}
    modal = spec_from_dict({**custom_raw(), "custom": custom})
    spot = spec_from_dict({**custom_raw(spot=True), "custom": custom})
    assert first_connect_timeout(modal) == 1200
    # queue time is unlimited: a Spot controller waits for the run's backstop deadline
    assert first_connect_timeout(spot) == 7 * 24 * 3600


def test_custom_session_cap_is_not_consumed_by_queue_time():
    from flash.schema.custom import CUSTOM_RUN_BACKSTOP_SECONDS

    spec = spec_from_dict(
        {**custom_raw(spot=True), "custom": {"file": "a.py", "max_wall_seconds": 1800}}
    )
    assert spec.custom["max_wall_seconds"] == 1800
    assert spec.gpu.max_wall_seconds == CUSTOM_RUN_BACKSTOP_SECONDS
    assert spec.gpu.max_retries == 0


def test_replacement_attempt_cap_subtracts_earlier_session_time(monkeypatch):
    from flash.custom.billing import PRIOR_SESSION_SECONDS_ENV, prior_session_seconds
    from flash.custom.worker import session_cap_seconds

    spec = spec_from_dict(
        {**custom_raw(spot=True), "custom": {"file": "a.py", "max_wall_seconds": 3600}}
    )
    context = SimpleNamespace(remaining_wall_seconds=lambda: 50_000.0)
    assert session_cap_seconds(spec, context) == 3600
    status = SimpleNamespace(
        last_heartbeat={"session_seconds_prior": 600.0, "session_seconds": 900.0}
    )
    monkeypatch.setenv(PRIOR_SESSION_SECONDS_ENV, str(prior_session_seconds(status)))
    assert session_cap_seconds(spec, context) == 2100
    # the run deadline (queue plus session) is still the hard ceiling
    assert session_cap_seconds(spec, SimpleNamespace(remaining_wall_seconds=lambda: 60.0)) == 60
    monkeypatch.setenv(PRIOR_SESSION_SECONDS_ENV, "nan")
    assert session_cap_seconds(spec, context) == 3600


def test_unattached_attempt_bills_only_earlier_attempts(monkeypatch, tmp_path):
    import flash.runner.lifecycle.state as runner_state
    from flash.custom.billing import session_charge

    monkeypatch.setattr(runner_state, "artifacts_dir", lambda _: str(tmp_path))
    spec = spec_from_dict(custom_raw(spot=True))
    wall = spec.custom["max_wall_seconds"]
    status = SimpleNamespace(
        last_heartbeat={
            "stage": "custom_waiting",
            "session_seconds": 0,
            "controller_attached": False,
        },
        estimated_cost_usd=10.0,
        updated_at=time.time(),
        finished_at=time.time(),
        rate_factor=1.0,
    )
    monkeypatch.setattr("flash.runner.accounting.spot_usage.rate_factor", lambda status: 1.0)
    assert session_charge(status, spec) == 0
    status.last_heartbeat["session_seconds_prior"] = wall / 2
    assert session_charge(status, spec) == pytest.approx(5.0)


# --- a script error fails the run; it is not a lost session or a cancel -----------------------


def _run_failing_script(tmp_path, monkeypatch, body, *, abort=True):
    """Run `flash train` on a Spot custom config whose main(client) raises; return the mocks."""
    from flash.cli.commands.ops.train import cmd_train
    from flash.custom import controller

    (tmp_path / "algorithm.py").write_text(f"def main(client):\n    {body}\n")
    config = tmp_path / "run.toml"
    config.write_text(
        'project = "11111111-1111-4111-8111-111111111111"\n'
        'model = "Qwen/Qwen3.5-9B"\nalgorithm = "custom"\n'
        '[environment]\nid = "acme/support/answers"\n[custom]\nfile = "algorithm.py"\n'
        "[gpu]\nspot = true\n"
    )
    api = Mock(timeout=60)
    api.create_run.return_value = {"run_id": "custom-run"}
    api.health.return_value = {"capabilities": ["custom_training_v1"]}
    client = Mock(session_id="s1")
    client.abort.return_value = abort
    connects = []
    monkeypatch.setattr(controller, "client_from_config", lambda: api)
    monkeypatch.setattr(controller, "connect", lambda *a, **k: connects.append(1) or client)
    args = SimpleNamespace(
        config=str(config),
        cost=False,
        dry_run=False,
        background=False,
        overrides=[],
        extra_configs=[],
    )
    return cmd_train, args, api, client, connects


def test_a_script_error_fails_the_run_instead_of_waiting_or_cancelling(
    tmp_path, monkeypatch, capsys
):
    """Regression: a KeyError in main(client) printed "custom session lost ...; waiting for a
    replacement Spot attempt", then cancelled the run ("cancelled by user request", billed)."""
    cmd_train, args, api, client, connects = _run_failing_script(
        tmp_path, monkeypatch, "raise KeyError('reward')"
    )
    with pytest.raises(KeyError):
        cmd_train(args)

    err = capsys.readouterr().err
    assert "waiting for a replacement" not in err
    assert "session lost" not in err
    assert connects == [1], "a script error must not wait for a replacement attempt"
    client.abort.assert_called_once()
    assert "KeyError" in client.abort.call_args.args[0]
    api.cancel_run.assert_not_called()
    assert "ends as failed" in err


def test_a_worker_that_cannot_take_the_abort_still_gets_cancelled(tmp_path, monkeypatch):
    cmd_train, args, api, _, _ = _run_failing_script(
        tmp_path, monkeypatch, "raise ValueError('bad batch')", abort=False
    )
    with pytest.raises(ValueError, match="bad batch"):
        cmd_train(args)
    api.cancel_run.assert_called_once_with("custom-run")


def test_ctrl_c_still_cancels_the_run(tmp_path, monkeypatch):
    cmd_train, args, api, client, _ = _run_failing_script(
        tmp_path, monkeypatch, "raise KeyboardInterrupt"
    )
    with pytest.raises(KeyboardInterrupt):
        cmd_train(args)
    client.abort.assert_not_called()
    api.cancel_run.assert_called_once_with("custom-run")


def test_only_a_failed_session_call_can_be_a_lost_spot_session():
    from flash.client.http import ApiError
    from flash.custom.controller import _may_be_session_loss

    assert _may_be_session_loss(ClientError("connection reset"))
    assert _may_be_session_loss(ApiError(502, "bad gateway"))
    rejected = ApiError(400, "bad", detail={"code": "custom_rejected", "message": "bad"})
    assert not _may_be_session_loss(rejected)
    assert not _may_be_session_loss(KeyError("reward"))
    assert not _may_be_session_loss(RuntimeError("my bug"))


def test_an_aborted_session_fails_the_run_with_the_script_error(tmp_path):
    """The worker ends an aborted session as a plain (non-retried) failure carrying the error."""
    from flash.custom.session import SessionConflict, TrainingSession
    from flash.custom.worker import save_unfinished_session, unfinished_session_error
    from flash.engine.worker.perf.lifecycle import RetriableInfraError

    class Backend:
        def info(self):
            return {}

        def validate(self, operation, arguments):
            if operation != "optim_step":
                raise ValueError("unknown custom training operation")
            return arguments

        def execute(self, operation, arguments):
            return {"metrics": {}}

    session = TrainingSession(Backend())
    session.attach()

    def envelope(operation, arguments, **changes):
        return {
            "session_id": session.id,
            "sequence": session.sequence + 1,
            "model_version": session.version,
            "operation": operation,
            "arguments": arguments,
            **changes,
        }

    session.execute(envelope("optim_step", {}))
    # the abort gets through even when the controller's view of the weights is stale
    session.execute(envelope("abort", {"error": "KeyError: 'reward'"}, model_version=0))
    assert session.aborted == "KeyError: 'reward'"
    assert session.expired()
    with pytest.raises(SessionConflict):
        session.execute(envelope("optim_step", {}))
    fresh = TrainingSession(Backend())
    with pytest.raises(ValueError, match="string error"):
        fresh.execute(
            {
                "session_id": fresh.id,
                "sequence": 1,
                "model_version": 0,
                "operation": "abort",
                "arguments": {"error": 1},
            }
        )
    assert fresh.aborted is None

    saved = save_unfinished_session(session, lambda: "run/step-1")
    error = unfinished_session_error(session, "ended", saved)
    assert not isinstance(error, RetriableInfraError)
    assert str(error) == "custom algorithm raised: KeyError: 'reward'; saved checkpoint run/step-1"


def test_training_client_abort_reports_whether_the_worker_took_it():
    from flash.client.http import ApiError
    from flash.custom.client import TrainingClient

    class Http:
        def __init__(self, state, fail=None):
            self.state, self.fail, self.sent = state, fail, []

        def _request(self, method, path, body=None, **kwargs):
            if method == "GET":
                return self.state
            if self.fail:
                raise self.fail
            self.sent.append(body)
            return self.state

    def client(http):
        made = TrainingClient.__new__(TrainingClient)
        made._http, made._lock, made._pending = http, threading.RLock(), {"stale": 1}
        made.session_id, made._state = "s1", dict(http.state)
        return made

    live = {"session_id": "s1", "sequence": 4, "model_version": 2, "failed": False}
    http = Http(live)
    assert client(http).abort("KeyError: 'reward'") is True
    assert http.sent == [
        {
            "session_id": "s1",
            "sequence": 5,
            "model_version": 2,
            "operation": "abort",
            "arguments": {"error": "KeyError: 'reward'"},
        }
    ]
    # the worker already failed the session itself: nothing to send, and nothing to cancel
    assert client(Http({**live, "failed": True})).abort("x") is True
    # an older worker rejects the operation: the caller falls back to cancelling
    old = ApiError(400, "unknown", detail={"code": "custom_rejected", "message": "unknown"})
    assert client(Http(live, fail=old)).abort("x") is False
    assert client(Http({**live, "session_id": "s2"})).abort("x") is False
