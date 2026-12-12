"""Flash Pool public API: open, list, keep alive and close warm LoRA training sessions.

A user key acts for its own org. The internal key (the platform proxy) names the org in
``X-Freesolo-Org-Id``; a standalone plane is one tenant. Sessions are visible only to their org
(404, never 403, so existence never leaks across orgs).
"""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Response

from flash.server.platform import auth
from flash.server.platform.deps import require_key

router = APIRouter()

POLL_WHILE_HOLDING_S = 2.0


def _settings():
    from flash.server.pool.config import PoolConfigError, settings

    try:
        config = settings()
    except PoolConfigError as exc:
        raise HTTPException(503, f"Flash Pool is misconfigured: {exc}") from None
    if not config.enabled:
        raise HTTPException(404, "Flash Pool is not enabled on this plane")
    return config


def caller_org(key: dict, header_org: str | None) -> str:
    if auth.standalone():
        return auth.STANDALONE_SERVING_ORG_ID
    if key.get("auth_kind") == "internal":
        org = (header_org or "").strip()
        if not org:
            raise HTTPException(400, "the internal key must name the org in X-Freesolo-Org-Id")
        return org
    org = str(key.get("org_id") or "").strip()
    if not org:
        raise HTTPException(403, "this API key belongs to no organization")
    return org


def _precheck(org_id: str, floor_usd: float) -> None:
    """Refuse an org that cannot cover a small floor; billing outages fail open (charges retry)."""
    from flash.server.billing.charges import (
        PrecheckError,
        PrecheckRetryDisposition,
        precheck_training_run,
    )
    from flash.server.platform.internal_client import internal_key

    key = internal_key()
    if key is None or floor_usd <= 0:
        return
    try:
        precheck_training_run(internal_key=key, org_id=org_id, estimate_usd=floor_usd)
    except PrecheckError as exc:
        if exc.status_code == 402:
            raise HTTPException(
                402,
                {
                    "code": "insufficient_balance",
                    "message": exc.public_detail
                    or f"Flash Pool needs a balance of at least ${floor_usd:.2f}; top up in Billing",
                },
            ) from None
        if exc.retry is PrecheckRetryDisposition.FAIL_OPEN:
            return
        raise HTTPException(503, "billing precheck unavailable; retry shortly") from None


def _session_request(payload: dict):
    from flash.server.pool.sessions import SessionRequest

    def integer(name, default):
        value = payload.get(name, default)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise HTTPException(400, f"{name} must be an integer")
        return value

    model = payload.get("base_model")
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(400, "base_model is required")
    optimizer = payload.get("optimizer", "adamw")
    init_from = payload.get("init_from")
    if not isinstance(optimizer, str):
        raise HTTPException(400, "optimizer must be a string")
    if init_from is not None and (not isinstance(init_from, str) or not init_from.strip()):
        raise HTTPException(400, "init_from must be a non-empty string")
    return SessionRequest(
        base_model=model.strip(),
        lora_rank=integer("lora_rank", 32),
        optimizer=optimizer.strip().lower(),
        seed=integer("seed", None),
        init_from=init_from.strip() if init_from else None,
    )


@router.get("/v1/pool/models")
def pool_models(key: Annotated[dict, Depends(require_key)]):
    from flash.server.pool import store
    from flash.server.pool.pricing import PricingError, price_for, price_version

    config = _settings()
    out = []
    for pool in config.models.values():
        try:
            price = price_for(pool.base_model)
        except PricingError:
            continue
        workers = store.workers(base_model=pool.base_model)
        out.append(
            {
                "base_model": pool.base_model,
                "gpu": pool.gpu,
                "min_workers": pool.min_workers,
                "max_workers": pool.max_workers,
                "sessions_per_worker": pool.sessions_per_worker,
                "warm_workers": sum(1 for w in workers if w["state"] == "ready"),
                "starting_workers": sum(
                    1 for w in workers if w["state"] in ("launching", "booting")
                ),
                "prices_usd_per_1m_tokens": price.as_dict(),
                "price_source": price.source,
                "price_version": price_version(price),
            }
        )
    return {"models": out}


@router.post("/v1/pool/sessions")
def create_session(
    response: Response,
    key: Annotated[dict, Depends(require_key)],
    payload: Annotated[dict, Body()],
    x_freesolo_org_id: Annotated[str | None, Header()] = None,
):
    from flash.server.pool.manager import manager
    from flash.server.pool.sessions import PoolUnavailable, open_session

    config = _settings()
    if not isinstance(payload, dict):
        raise HTTPException(400, "body must be a JSON object")
    org = caller_org(key, x_freesolo_org_id)
    request = _session_request(payload)
    wait = payload.get("wait_seconds", 0)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0:
        raise HTTPException(400, "wait_seconds must be a non-negative number")
    _precheck(org, config.balance_floor_usd)
    deadline = time.monotonic() + min(float(wait), config.max_hold_s)
    response.headers["Cache-Control"] = "no-store"
    while True:
        try:
            return open_session(
                config,
                request,
                org_id=org,
                key_id=key.get("id"),
                client_factory=manager().client_factory,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except PoolUnavailable as exc:
            if time.monotonic() + POLL_WHILE_HOLDING_S > deadline:
                raise HTTPException(
                    503,
                    {
                        "code": exc.code,
                        "message": exc.message,
                        "queue_position": exc.position,
                        "retry_after": exc.retry_after,
                    },
                    headers={"Retry-After": str(exc.retry_after)},
                ) from None
        time.sleep(POLL_WHILE_HOLDING_S)


def _owned_session(session_id: str, org: str) -> dict:
    from flash.server.pool import store

    session = store.session(session_id)
    if session is None or session["org_id"] != org or session["state"] == "opening":
        raise HTTPException(404, f"unknown pool session: {session_id}")
    return session


@router.get("/v1/pool/sessions")
def list_sessions(
    key: Annotated[dict, Depends(require_key)],
    x_freesolo_org_id: Annotated[str | None, Header()] = None,
    all: bool = False,
):
    from flash.server.pool import store
    from flash.server.pool.sessions import connection_info

    config = _settings()
    org = caller_org(key, x_freesolo_org_id)
    rows = store.sessions_for_org(org, include_closed=all)
    return {"sessions": [connection_info(row, config) for row in rows]}


@router.get("/v1/pool/sessions/{session_id}")
def get_session(
    session_id: str,
    response: Response,
    key: Annotated[dict, Depends(require_key)],
    x_freesolo_org_id: Annotated[str | None, Header()] = None,
):
    """The session's current connection (a client re-reads this after a migration)."""
    from flash.server.pool.sessions import connection_info
    from flash.server.pool.tokens import session_token

    config = _settings()
    org = caller_org(key, x_freesolo_org_id)
    session = _owned_session(session_id, org)
    response.headers["Cache-Control"] = "no-store"
    info = connection_info(session, config)
    if session["state"] in ("active", "migrating"):
        info["token"] = session_token(session_id, org)
    return info


@router.post("/v1/pool/sessions/{session_id}/heartbeat")
def heartbeat(
    session_id: str,
    key: Annotated[dict, Depends(require_key)],
    x_freesolo_org_id: Annotated[str | None, Header()] = None,
):
    from flash.server.pool import store

    config = _settings()
    session = _owned_session(session_id, caller_org(key, x_freesolo_org_id))
    if session["state"] not in ("active", "migrating"):
        raise HTTPException(409, f"pool session {session_id} is {session['state']}")
    store.touch_session(session_id)
    return {
        "session_id": session_id,
        "state": session["state"],
        "expires_at": time.time() + config.session_idle_s,
    }


@router.delete("/v1/pool/sessions/{session_id}")
def delete_session(
    session_id: str,
    key: Annotated[dict, Depends(require_key)],
    x_freesolo_org_id: Annotated[str | None, Header()] = None,
    save: bool = True,
):
    from flash.server.pool.manager import manager
    from flash.server.pool.sessions import close_session, connection_info

    config = _settings()
    session = _owned_session(session_id, caller_org(key, x_freesolo_org_id))
    if session["state"] in ("closed", "failed"):
        return connection_info(session, config)
    closed = close_session(
        session, save=save, reason="closed by user", client_factory=manager().client_factory
    )
    return connection_info(closed, config)
