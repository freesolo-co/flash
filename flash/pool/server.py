"""The pool worker's HTTP API (the control plane's contract).

Auth: ``Authorization: Bearer <token>`` on every request; session tokens and the admin token
are defined in :mod:`flash.pool.auth`.

* ``POST /v1/pool/sessions`` (admin) -> ``{session_id, state, ...}``
* ``POST /v1/pool/ops`` (session) ``{session_id, seq_id, operation, arguments}`` ->
  ``{request_id}``; ``request_id = sha256(json([session_id, seq_id]))[:32]``
* ``GET /v1/pool/futures/{request_id}?timeout=30`` (session) ->
  ``{status, queue_state, result?, error?, usage?}``
* ``DELETE /v1/pool/sessions/{session_id}`` (admin or session), optional ``{save: true}``
* ``GET /v1/pool/health`` (admin), ``GET /v1/pool/usage?after=<cursor>`` (admin)
"""

import asyncio
import json

from flash.custom.types import MAX_BODY_BYTES, MAX_BODY_MIB
from flash.pool import auth
from flash.pool.scheduler import PoolError

MAX_POLL_SECONDS = 60


def create_app(scheduler, *, key=None, on_startup=None):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse

    @asynccontextmanager
    async def lifespan(_app):
        if on_startup is not None:
            await on_startup()
        yield

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    admin = auth.admin_token(scheduler.worker_id, key=key)

    @app.exception_handler(PoolError)
    async def pool_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    def token(request):
        return auth.bearer(request.headers.get("authorization", ""))

    def is_admin(request):
        return auth.matches(token(request), admin)

    def is_session(request, session_id, org_id):
        return auth.matches(token(request), auth.session_token(session_id, org_id, key=key))

    def require_admin(request):
        if not is_admin(request):
            raise HTTPException(401, "invalid admin token")

    async def body(request, *, optional=False):
        raw = bytearray()
        try:
            async with asyncio.timeout(30):
                async for chunk in request.stream():
                    raw.extend(chunk)
                    if len(raw) > MAX_BODY_BYTES:
                        raise HTTPException(413, f"request body exceeds {MAX_BODY_MIB} MiB")
            if optional and not raw:
                return {}
            value = json.loads(raw)
        except (ValueError, TimeoutError) as error:
            raise HTTPException(400, "invalid JSON body") from error
        if not isinstance(value, dict):
            raise HTTPException(400, "JSON body must be an object")
        return value

    @app.post("/v1/pool/sessions")
    async def create_session(request: Request):
        require_admin(request)
        return await scheduler.create_session(await body(request))

    @app.post("/v1/pool/ops")
    async def submit(request: Request):
        payload = await body(request)
        if set(payload) != {"session_id", "seq_id", "operation", "arguments"}:
            raise HTTPException(400, "ops take exactly session_id, seq_id, operation, arguments")
        session_id = payload["session_id"]
        session = scheduler.sessions.get(session_id) if isinstance(session_id, str) else None
        # unknown sessions and wrong tokens look the same to a caller without the right token.
        if session is None or not is_session(request, session_id, session.org_id):
            if session is None and session_id in scheduler.deleted:
                raise HTTPException(410, "session deleted")
            raise HTTPException(401, "invalid session token")
        request_id = scheduler.submit(
            session_id, payload["seq_id"], payload["operation"], payload["arguments"]
        )
        return {"request_id": request_id}

    @app.get("/v1/pool/futures/{request_id}")
    async def future(request_id: str, request: Request, timeout: float = 30):  # noqa: ASYNC109
        record = scheduler.requests.get(request_id)
        org_id = None
        if record is not None:
            session = scheduler.sessions.get(record.session_id)
            org_id = session.org_id if session is not None else record_org(scheduler, record)
        if record is None or not is_session(request, record.session_id, org_id):
            raise HTTPException(401 if record is not None else 404, "unknown request")
        timeout = min(max(float(timeout), 0.0), MAX_POLL_SECONDS)
        record = await scheduler.wait(request_id, timeout)
        return {"request_id": request_id, **record.view()}

    @app.delete("/v1/pool/sessions/{session_id}")
    async def delete(session_id: str, request: Request, save: bool = False):
        session = scheduler.sessions.get(session_id)
        allowed = is_admin(request) or (
            session is not None and is_session(request, session_id, session.org_id)
        )
        if not allowed:
            raise HTTPException(401, "invalid token")
        options = await body(request, optional=True)
        save = bool(options.get("save", save))
        return await scheduler.delete_session(session_id, save=save)

    @app.get("/v1/pool/health")
    async def health(request: Request):
        require_admin(request)
        return scheduler.health()

    @app.get("/v1/pool/usage")
    async def usage(request: Request, after: int = 0, limit: int = 1000):
        require_admin(request)
        return await asyncio.to_thread(
            scheduler.ledger.page, max(after, 0), min(max(limit, 1), 1000)
        )

    return app


def record_org(scheduler, record):
    """The org of a request whose session was deleted (its record outlives the session)."""
    return scheduler.deleted.get(record.session_id)
