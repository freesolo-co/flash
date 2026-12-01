"""Cross-component integration: the *real* Flash ``ApiClient`` driving the
*real* control-plane FastAPI app in-process.

The freesolo SDK / training worker talks to the managed Flash service through
``flash.client.http.ApiClient`` (stdlib ``urllib``). Its unit tests
(``test_client.py``) assert request shaping against a hand-rolled fake server,
and ``test_server_api.py`` drives the app with a ``TestClient`` and raw JSON --
but nothing exercises the *pair* together, so the client's spec serialisation
and the server's ``spec_from_dict`` validation can drift apart silently.

Here the real ``ApiClient`` runs against the real ``create_app()`` ASGI app: the
client's ``urllib`` transport is shimmed onto a Starlette ``TestClient`` so no
socket is opened, but the client's request building, JSON (de)serialisation and
``ApiError``/``ClientError`` mapping are all the production code paths. A drift
on either side -- a renamed RunStatus field, a tightened spec validator, a
changed status code -- fails here.

Runs offline (``uv run pytest``); ``_run_job`` is stubbed so
``create_run`` never provisions a GPU.
"""

from __future__ import annotations

import importlib
import io
import itertools
import os
import urllib.error
import urllib.parse
import urllib.request

import pytest

import flash.providers._lifecycle.net.worker as provider_worker
import flash.runner.lifecycle.state as runner_state
import flash.runner.supervise.lifecycle as runner_lifecycle
import flash.serve.deployment.deploy as serving_deploy

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from flash.client.http import ApiClient, ApiError
from tests._helpers import wait_until_leading
from tests._helpers.source_snapshot import valid_source_snapshot

# A representative managed-run spec -- the shape the freesolo bridge / SDK
# submits: catalog model, Freesolo environment id, and an HF repo for artifacts.
SPEC = {
    "model": "Qwen/Qwen3.5-9B",
    "project": "11111111-1111-4111-8111-111111111111",
    "algorithm": "grpo",
    "environment": {"id": "freesolo/example-project/gsm8k", "params": {"max_examples": 8}},
    "train": {"epochs": 1, "max_examples": 1},
    "gpu": {},
}

_USER_PREFIX = "fslo-user-"
_SOURCE_SNAPSHOT = valid_source_snapshot()
_counter = itertools.count()


def _token() -> str:
    """A fresh freesolo user token accepted by the fixture's stub verify."""
    return f"{_USER_PREFIX}{next(_counter)}"


def _identity_for_token(token: str) -> dict[str, str]:
    if not token.startswith(_USER_PREFIX):
        return {}
    suffix = token.removeprefix(_USER_PREFIX)
    return {
        "email": f"user-{suffix}@example.com",
        "key_prefix": "fslo_test",
        "org_id": f"org-{suffix}",
        "org_slug": f"org-{suffix}",
    }


class _FakeUrlResponse:
    """Mimics the ``urllib`` response object ``ApiClient._request`` consumes."""

    def __init__(self, body: bytes, status: int, headers=None) -> None:
        self._body = io.BytesIO(body)
        self.status = status
        self.code = status
        # `_request` reads Content-Type to say what answered when a 2xx body is not JSON.
        self.headers = headers if headers is not None else {}

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def __enter__(self) -> _FakeUrlResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    """Yields a factory building real ``ApiClient``s wired into one in-process
    control-plane app via a ``urllib`` -> ``TestClient`` shim."""
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "fslo-internal-test")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test")
    monkeypatch.setenv(
        "FLASH_ARTIFACT_BLOB_SAS_URL", "https://test.blob.core.windows.net/artifacts?sig=test"
    )
    monkeypatch.setenv("FLASH_DEPLOY_SYNC", "1")

    import flash.server.platform.auth as auth_mod
    import flash.server.platform.db as db_mod

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(provider_worker, "publish_source_snapshot", lambda _repo: _SOURCE_SNAPSHOT)
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(db_mod, "DB_PATH", str(tmp_path / "server.db"))
    # Keep ``create_run`` offline: the spec is really validated and a run row is
    # really recorded, but the GPU job body is a no-op (no provisioning thread
    # work). The client request/response contract is unaffected.
    monkeypatch.setattr(runner_lifecycle, "_run_job", lambda *a, **k: None)

    import flash.server.asgi.app as app_mod

    importlib.reload(app_mod)
    monkeypatch.setattr(
        serving_deploy,
        "chat",
        lambda **_k: {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}]},
    )
    # The Lambda key above (required by the startup preflight) also makes
    # configured_providers() treat it as live, so create_app()'s lifespan recover_runs() would
    # dispatch real sweep_orphans() list calls — and the urllib->TestClient shim below isn't installed
    # until AFTER create_app() runs. Stub the provider set to empty so startup stays hermetic.
    import flash.server.domain.registry.environment_registry as environment_registry
    import flash.server.domain.registry.projects as projects_mod
    import flash.server.domain.registry.runs as runs
    from flash.providers.core import registry as providers_mod

    monkeypatch.setattr(providers_mod, "configured_providers", list, raising=False)
    monkeypatch.setattr(environment_registry, "require_environment_project", lambda **_kwargs: None)
    monkeypatch.setattr(
        projects_mod,
        "require_project_access",
        lambda *, project_id, **_kwargs: project_id,
    )
    # And the same key makes each run-status update best-effort report via runs._post(); with
    # the urllib shim that POST would otherwise route into THIS app (no such route) and log a 404 warn
    # on every status change. Stub it (as the other server fixtures do) to keep output clean.
    monkeypatch.setattr(runs, "_post", lambda *a, **k: False, raising=False)
    # Submitting a billable run now precheck-POSTs the real billing backend, which the fixture's
    # own offline urlopen guard below refuses -- a transport failure the route correctly blocks on.
    # Stub the affordability answer (as the other server fixtures do) so these tests keep covering
    # the client/server contract rather than the billing precheck, which test_server_billing owns.
    import flash.server.billing.charges as billing_mod

    monkeypatch.setattr(billing_mod, "precheck_training_run", lambda **_kwargs: {"ok": True})
    auth_mod._verify_cache.clear()
    monkeypatch.setattr(auth_mod, "_freesolo_verify", _identity_for_token)
    with TestClient(app_mod.create_app()) as test_client:
        wait_until_leading(test_client)

        def fake_urlopen(req: urllib.request.Request, timeout: float | None = None):
            parsed = urllib.parse.urlsplit(req.full_url)
            # Only this fixture's control plane is in-process. The shim is installed on urllib
            # itself, so without a host check it also answers api.github.com -- the submit-time
            # environment-ref preflight would then read the plane's 404 for an unrouted path as
            # GitHub saying the environment does not exist, and refuse every run here.
            if parsed.hostname and parsed.hostname != "testserver":
                raise urllib.error.URLError(f"offline: refusing live request to {parsed.hostname}")
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            headers = dict(req.header_items())
            resp = test_client.request(req.get_method(), path, content=req.data, headers=headers)
            body = resp.content
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(
                    req.full_url,
                    resp.status_code,
                    resp.reason_phrase,
                    resp.headers,  # type: ignore[arg-type]
                    io.BytesIO(body),
                )
            return _FakeUrlResponse(body, resp.status_code, resp.headers)

        # Route the client's urllib through the ASGI app (no real socket).
        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        def factory(api_key: str | None = None, *, login: bool = True) -> ApiClient:
            if api_key is None and login:
                api_key = _token()
            return ApiClient(api_url="http://testserver", api_key=api_key)

        yield factory


def test_health_and_identity_roundtrip(make_client) -> None:
    client = make_client()

    health = client.health()
    assert "custom_training_v1" in health["capabilities"]
    assert health["ok"] is True
    assert health["service"] == "flash"

    me = client.me()
    # The server resolves the bearer to a per-key identity and the client parses
    # the JSON body back into a dict the CLI prints.
    assert me["key_prefix"]
    assert "email" in me
    assert "org_slug" in me


def test_create_status_list_cancel_lifecycle(make_client) -> None:
    client = make_client()

    created = client.create_run(SPEC)
    run_id = created["run_id"]
    assert run_id
    assert created["state"] == "queued"
    # The server echoes the normalised spec; the client must receive it intact.
    assert created["spec"]["model"] == SPEC["model"]
    assert created["spec"]["algorithm"] == "grpo"

    fetched = client.get_run(run_id)
    assert fetched["run_id"] == run_id

    listed = client.list_runs()
    assert run_id in [r["run_id"] for r in listed]

    cancelled = client.cancel_run(run_id)
    assert cancelled["run_id"] == run_id
    # Cancelling a non-terminal run flips it to "cancelled".
    assert cancelled["state"] == "cancelled"


def test_dry_run_create_previews_on_the_server(make_client) -> None:
    # `create_run(dry_run=True)` runs the real submit-time validation on the server (cost quote +
    # config preflights) but allocates no GPU and charges nothing. It returns a state=dry_run status
    # carrying the cost estimate, and the preview is persisted like any run (retrievable/listable).
    client = make_client()

    created = client.create_run(SPEC, dry_run=True)
    run_id = created["run_id"]
    assert run_id
    assert created["state"] == "dry_run"
    assert created["spec"]["model"] == SPEC["model"]
    # The cost quote now runs in dry-run too, so the preview carries an estimate.
    assert created.get("estimated_cost_usd") is not None
    # Persisted like any run — retrievable and listed — but no GPU was ever allocated.
    assert client.get_run(run_id)["state"] == "dry_run"
    assert run_id in [r["run_id"] for r in client.list_runs()]
    # the derived prompt budget travels with the preview and remains visible through runs status.
    budget = created["prompt_budget"]
    assert budget["context_source"] == "recipe_default"
    assert budget["prompt_budget"] == budget["engine_len"] - budget["max_completion"]
    assert client.get_run(run_id)["prompt_budget"] == budget


def test_logs_offset_paging_roundtrip(make_client) -> None:
    client = make_client()
    run_id = client.create_run(SPEC)["run_id"]

    log_path = os.path.join(runner_state.RUNS_DIR, f"{run_id}.log")
    with open(log_path, "w") as fh:
        fh.write("first line\n")

    page = client.get_logs(run_id)
    assert page["logs"] == "first line\n"
    assert page["state"] == "queued"

    with open(log_path, "a") as fh:
        fh.write("second line\n")
    page2 = client.get_logs(run_id, offset=page["offset"])
    assert page2["logs"] == "second line\n"


def test_unknown_run_maps_to_api_error_404(make_client) -> None:
    client = make_client()
    with pytest.raises(ApiError) as exc:
        client.get_run("run-does-not-exist")
    assert exc.value.status == 404


def test_bad_spec_maps_to_api_error_400(make_client) -> None:
    client = make_client()
    # A spec missing ``model`` must be rejected by the server's validator and the
    # client must surface the server's ``detail`` message, not a bare 500.
    with pytest.raises(ApiError) as exc:
        client.create_run(
            {
                "project": "11111111-1111-4111-8111-111111111111",
                "algorithm": "grpo",
            }
        )
    assert exc.value.status == 400
    assert "model" in str(exc.value).lower()


def test_local_env_path_rejected_through_client(make_client) -> None:
    client = make_client()
    bad = {**SPEC, "environment": {"id": "custom", "path": "/home/user/env.py"}}
    with pytest.raises(ApiError) as exc:
        client.create_run(bad)
    assert exc.value.status == 400


def test_tenant_isolation_across_clients(make_client) -> None:
    client_a = make_client()
    client_b = make_client()

    run_id = client_a.create_run(SPEC)["run_id"]

    # Owner sees it; the other tenant cannot read, list, or cancel it.
    assert client_a.get_run(run_id)["run_id"] == run_id
    assert run_id not in [r["run_id"] for r in client_b.list_runs()]
    with pytest.raises(ApiError) as read_exc:
        client_b.get_run(run_id)
    assert read_exc.value.status == 404
    # Cross-tenant cancel must also 404 (ownership check on the cancel path),
    # and the owner's run must be untouched afterwards.
    with pytest.raises(ApiError) as cancel_exc:
        client_b.cancel_run(run_id)
    assert cancel_exc.value.status == 404
    assert client_a.get_run(run_id)["state"] == "queued"


def test_missing_key_is_unauthorized(make_client) -> None:
    anon = make_client(api_key=None, login=False)
    with pytest.raises(ApiError) as exc:
        anon.me()
    assert exc.value.status == 401


def test_deploy_dry_run_and_deployments_roundtrip(make_client) -> None:
    client = make_client()
    run_id = client.create_run(SPEC)["run_id"]

    # A dry-run deploy validates the serving path without provisioning a GPU.
    deployment = client.deploy(f"{run_id}/final", dry_run=True)
    assert deployment["state"] == "dry_run"
    assert "mode" not in deployment

    # Dry-run deploys never count as active deployments.
    assert client.deployments() == []


def test_chat_without_deployment_maps_to_api_error(make_client) -> None:
    client = make_client()
    run_id = client.create_run(SPEC)["run_id"]

    # Chatting a run that was never deployed must be refused with a clear 409,
    # which the client surfaces as an ApiError (not a hang or opaque 500).
    with pytest.raises(ApiError) as exc:
        client.chat(f"{run_id}/final", messages=[{"role": "user", "content": "hi"}])
    assert exc.value.status == 409


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_custom_cli_uses_hosted_auth_project_quote_and_run_lifecycle(
    make_client,
    tmp_path,
    monkeypatch,
    asynchronous,
    fails,
):
    from types import SimpleNamespace

    from flash.cli.commands.ops.train import cmd_train
    from flash.custom import controller
    from flash.providers.core import registry
    from flash.runner.lifecycle import status

    api = make_client()
    monkeypatch.setattr(controller, "client_from_config", lambda: api)
    monkeypatch.setattr(registry, "available_providers", lambda: {"modal": object()})
    from flash.providers.core import allocator

    monkeypatch.setattr(allocator, "available_providers", lambda: ("modal",))
    keyword = "async " if asynchronous else ""
    awaited = "await " if asynchronous else ""
    code = f"{keyword}def main(client):\n    {awaited}client.optim_step(learning_rate=0.001)\n"
    if fails:
        code += '    raise ValueError("local algorithm failed")\n'
    (tmp_path / "algorithm.py").write_text(code)
    config = tmp_path / "run.toml"
    config.write_text(
        f'project = "{SPEC["project"]}"\nmodel = "{SPEC["model"]}"\n'
        'algorithm = "custom"\n[environment]\nid = "acme/support/answers"\n[custom]\nfile = "algorithm.py"\n[train]\nmax_steps = 2\n'
    )
    runs, updates = [], []

    class Remote:
        def optim_step(self, **kwargs):
            updates.append(kwargs)

        def close(self):
            status._update(runs[0], "done")

    def connect(client, run_id, **kwargs):
        record = client.get_run(run_id)
        assert record["spec"]["project"] == SPEC["project"]
        assert record["spec"]["algorithm"] == "custom"
        assert record["estimated_cost_usd"] > 0
        with pytest.raises(ApiError) as denied:
            make_client().get_run(run_id)
        assert denied.value.status == 404
        runs.append(run_id)
        return Remote()

    monkeypatch.setattr(controller, "connect", connect)
    args = SimpleNamespace(
        config=str(config),
        overrides=[],
        extra_configs=[],
        cost=False,
        dry_run=False,
        background=False,
    )
    if fails:
        with pytest.raises(ValueError, match="local algorithm failed"):
            cmd_train(args)
    else:
        assert cmd_train(args) == 0
    assert len(runs) == 1
    assert updates == [{"learning_rate": 0.001}]
    assert api.get_run(runs[0])["state"] == ("cancelled" if fails else "done")

    from flash.runner.results import checkpoints
    from flash.serve.deployment import export

    run_id = runs[0]
    effective = status.effective_spec_from_status(status.get_status(run_id))
    assert effective.gpu.disk_gb > 60
    assert effective.train.hf_repo
    assert effective.gpu.network_volume
    monkeypatch.setattr(checkpoints, "list_checkpoints", lambda spec, **_kwargs: [{"step": 1}])
    seen = {}
    monkeypatch.setattr(
        export,
        "export_adapter",
        lambda **kw: (seen.update(kw), "https://huggingface.co/me/custom")[1],
    )
    exported = api.export(f"{run_id}/step-1", repository="me/custom", hf_token="hf-user-test")
    assert exported["source"] == f"{run_id}/step-1"
    assert seen["source_subfolder"] == f"custom/{run_id}/checkpoints/step-1/adapter"
    assert seen["base_model_revision"] == effective.model_revision
    from flash.server.routes import adapter_download

    def build_archive(**kwargs):
        assert kwargs["source_subfolder"] == seen["source_subfolder"]
        path = kwargs["directory"] / "adapter.zip"
        path.write_bytes(b"adapter archive")
        return path, "test-digest"

    monkeypatch.setattr(adapter_download, "build_archive", build_archive)
    request = urllib.request.Request(
        f"{api.api_url}/v1/runs/{run_id}/adapter?checkpoint_id={run_id}/step-1",
        headers=api._auth_headers(),
    )
    with urllib.request.urlopen(request) as response:
        assert response.read() == b"adapter archive"
    with pytest.raises(ApiError) as denied:
        make_client().export(f"{run_id}/step-1", repository="me/custom", hf_token="hf-user-test")
    assert denied.value.status == 404


# --- custom runs: [environment] compatibility across client versions -------------------------

_CUSTOM_WITHOUT_ENVIRONMENT = {
    "model": "Qwen/Qwen3.5-9B",
    "project": "11111111-1111-4111-8111-111111111111",
    "algorithm": "custom",
    "custom": {"file": "algorithm.py", "controller_id": "a" * 32},
    "train": {"max_steps": 2},
}


@pytest.mark.parametrize("client_version", [None, "1.4.64", "0+unknown"])
def test_older_clients_custom_runs_without_environment_are_still_accepted(
    make_client, monkeypatch, client_version
):
    from flash.providers.core import allocator

    monkeypatch.setattr(allocator, "available_providers", lambda: ("modal",))
    api = make_client()
    # exactly what a pre-environment client sends: no [environment], and no client_version (or one
    # older than the release that requires it).
    body = {"spec": dict(_CUSTOM_WITHOUT_ENVIRONMENT), "dry_run": True}
    if client_version is not None:
        body["client_version"] = client_version
    response = api._request("POST", "/v1/runs", body=body)
    assert response["state"]
    assert any("deprecated" in warning for warning in response["warnings"])


def test_new_clients_custom_runs_without_environment_get_the_how_to(make_client, monkeypatch):
    import flash

    monkeypatch.setattr(flash, "__version__", "1.4.66")
    api = make_client()
    with pytest.raises(ApiError) as error:
        api.create_run(dict(_CUSTOM_WITHOUT_ENVIRONMENT), dry_run=True)
    assert error.value.status == 400
    assert '[environment]\nid = "your-org/your-project/your-env"' in str(error.value)
