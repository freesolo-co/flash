"""Control-plane API for downloading managed environment packages."""

from __future__ import annotations

import importlib

import pytest

import flash.runner.lifecycle.state as runner_state

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from tests._helpers import wait_until_leading

_USER_TOKEN = "fslo-user-env-download"


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _identity_for_token(token: str) -> dict[str, str]:
    if token != _USER_TOKEN:
        return {}
    return {
        "email": "env-download@example.com",
        "key_prefix": "fslo_test",
        "org_id": "org-env-download",
        "org_slug": "acme",
    }


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "fslo-internal-test")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test")
    monkeypatch.setenv(
        "FLASH_ARTIFACT_BLOB_SAS_URL", "https://test.blob.core.windows.net/artifacts?sig=test"
    )
    monkeypatch.setenv("FLASH_DEPLOY_SYNC", "1")

    import flash.server.platform.auth as auth_mod
    import flash.server.platform.db as db_mod

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(db_mod, "DB_PATH", str(tmp_path / "server.db"))

    import flash.server.asgi.app as app_mod
    import flash.server.domain.registry.runs as runs
    from flash.providers.core import registry as providers_mod

    importlib.reload(app_mod)
    monkeypatch.setattr(providers_mod, "configured_providers", list, raising=False)
    monkeypatch.setattr(runs, "_post", lambda *a, **k: False, raising=False)
    auth_mod._verify_cache.clear()
    monkeypatch.setattr(auth_mod, "_freesolo_verify", _identity_for_token)
    with TestClient(app_mod.create_app()) as client:
        wait_until_leading(client)
        yield client


def test_download_env_package_endpoint_returns_package(api, monkeypatch):
    import flash.server.domain.registry.envs as envs_mod

    seen: dict = {}

    def fake_download_package(*, slug, key, revision=""):
        seen.update(slug=slug, key=key, revision=revision)
        return b"package-bytes"

    monkeypatch.setattr(envs_mod, "download_package", fake_download_package)

    resp = api.get("/v1/envs/acme/checkout-bot/my-env/package", headers=_bearer(_USER_TOKEN))

    assert resp.status_code == 200, resp.text
    assert resp.content == b"package-bytes"
    assert resp.headers["content-type"] == "application/gzip"
    assert seen["slug"] == "acme/checkout-bot/my-env"
    assert seen["key"]["org_slug"] == "acme"
    assert seen["revision"] == ""

    # a custom run's client.environment() downloads exactly the revision the run pinned.
    pinned = "c" * 40
    resp = api.get(
        f"/v1/envs/acme/checkout-bot/my-env/package?revision={pinned}",
        headers=_bearer(_USER_TOKEN),
    )
    assert resp.status_code == 200, resp.text
    assert seen["revision"] == pinned

    assert api.get("/v1/envs/acme/checkout-bot/my-env/package").status_code in (401, 403)


def test_download_env_package_endpoint_rejects_non_canonical_id(api, monkeypatch):
    import flash.server.domain.registry.envs as envs_mod

    monkeypatch.setattr(
        envs_mod, "download_package", lambda **_k: pytest.fail("storage must not be touched")
    )

    resp = api.get("/v1/envs/Acme/Checkout-Bot/My-Env/package", headers=_bearer(_USER_TOKEN))

    assert resp.status_code == 400, resp.text
