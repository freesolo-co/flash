"""Session placement, opening, closing and migration across pool workers.

The registry (``store``) is the source of truth for which worker hosts which session. A session
row is written as ``opening`` before the worker is asked to create it, so usage the worker
reports is always attributable, and is removed again if every candidate refuses.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from flash.server.pool import store
from flash.server.pool.config import PoolSettings
from flash.server.pool.tokens import session_token
from flash.server.pool.worker_client import WorkerClient, WorkerError, checkpoint_of

_log = logging.getLogger("flash.server.pool.sessions")

ClientFactory = Callable[[dict], WorkerClient]
OPTIMIZERS = frozenset({"adamw", "adam", "sgd"})
MAX_LORA_RANK = 256
PLACEMENT_ATTEMPTS = 3
# A worker whose last good health report is older than this many polls is not offered new work.
HEALTH_STALE_POLLS = 4


class PoolUnavailable(Exception):
    """No warm worker can take the session now; the caller retries after ``retry_after`` s."""

    def __init__(self, *, code: str, message: str, retry_after: int, position: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.position = position


@dataclass(frozen=True)
class SessionRequest:
    base_model: str
    lora_rank: int = 32
    optimizer: str = "adamw"
    seed: int | None = None
    init_from: str | None = None


def default_client(row: dict) -> WorkerClient:
    return WorkerClient.for_row(row)


def worker_load(worker: dict) -> int:
    """Sessions the worker holds: the registry's count, or its own report when that is higher."""
    registered = store.row(
        "SELECT COUNT(*) AS n FROM pool_sessions WHERE worker_id = ? AND state IN"
        " ('opening', 'active', 'closing')",
        (worker["worker_id"],),
    )
    reported = int(worker.get("sessions_active") or 0) + int(worker.get("sessions_paged") or 0)
    return max(int(registered["n"]) if registered else 0, reported)


def pick_worker(
    settings: PoolSettings, base_model: str, org_id: str, *, exclude: frozenset[str] = frozenset()
) -> dict | None:
    """The ready worker to host a new session: one already serving the org first, then the least
    loaded, among fresh workers with headroom."""
    pool = settings.models.get(base_model)
    if pool is None:
        return None
    fresh_after = time.time() - HEALTH_STALE_POLLS * max(settings.health_interval_s, 1.0)
    best, best_key = None, None
    for worker in store.workers(base_model=base_model, states=("ready",)):
        if worker["worker_id"] in exclude or not worker.get("url"):
            continue
        if (worker.get("last_health_at") or 0) < fresh_after:
            continue
        load = worker_load(worker)
        if load >= pool.sessions_per_worker:
            continue
        affinity = store.row(
            "SELECT 1 AS hit FROM pool_sessions WHERE worker_id = ? AND org_id = ? AND state = "
            "'active' LIMIT 1",
            (worker["worker_id"], org_id),
        )
        key = (0 if affinity else 1, load + int(worker.get("queue_depth") or 0))
        if best_key is None or key < best_key:
            best, best_key = worker, key
    return best


def connection_info(session: dict, settings: PoolSettings) -> dict:
    """What a client needs to talk to the session's current worker (re-read after a migration)."""
    worker = store.worker(session["worker_id"]) if session.get("worker_id") else None
    out = {
        "session_id": session["session_id"],
        "state": session["state"],
        "base_model": session["base_model"],
        "lora_rank": session["lora_rank"],
        "optimizer": session["optimizer"],
        "seed": session["seed"],
        "url": worker["url"] if worker and session["state"] == "active" else None,
        "tls_cert": worker.get("tls_cert") if worker else None,
        "created_at": session["created_at"],
        "last_activity_at": session["last_activity_at"],
        "expires_at": session["last_activity_at"] + settings.session_idle_s,
        "checkpoint": session.get("checkpoint"),
        "migrations": session.get("migrations") or 0,
        "notice": session.get("notice"),
    }
    if session["state"] in ("closed", "failed"):
        out.update(closed_at=session.get("closed_at"), close_reason=session.get("close_reason"))
    return out


def _create_on(
    worker: dict, session: dict, init_from: str | None, client_factory: ClientFactory
) -> None:
    client_factory(worker).create_session(
        session_id=session["session_id"],
        org_id=session["org_id"],
        base_model=session["base_model"],
        lora_rank=int(session["lora_rank"]),
        optimizer=session["optimizer"],
        seed=session["seed"],
        init_from=init_from,
    )


def _record_failure(worker: dict, error: WorkerError) -> None:
    if error.unreachable:
        store.execute(
            "UPDATE pool_workers SET health_failures = health_failures + 1 WHERE worker_id = ?",
            (worker["worker_id"],),
        )


def place(
    settings: PoolSettings,
    session: dict,
    *,
    init_from: str | None,
    client_factory: ClientFactory = default_client,
) -> dict | None:
    """Create ``session`` on the best worker that accepts it; the worker row, or None."""
    tried: set[str] = set()
    for _ in range(PLACEMENT_ATTEMPTS):
        worker = pick_worker(
            settings, session["base_model"], session["org_id"], exclude=frozenset(tried)
        )
        if worker is None:
            return None
        tried.add(worker["worker_id"])
        if not store.reserve_on(session["session_id"], worker["worker_id"]):
            continue  # the worker left ``ready`` (retiring) or the session was closed meanwhile
        try:
            _create_on(worker, session, init_from, client_factory)
        except WorkerError as error:
            _log.warning("pool worker %s refused session: %s", worker["worker_id"], error)
            _record_failure(worker, error)
            if error.unreachable:
                # the worker may have created it before the response was lost: remove that copy
                # before moving on, or remember to (``clean_strays``)
                store.note_stray(worker["worker_id"], session["session_id"])
                _remove_stray(worker, session["session_id"], client_factory)
            continue
        return worker
    return None


def _remove_stray(worker: dict, session_id: str, client_factory: ClientFactory) -> bool:
    try:
        client_factory(worker).delete_session(session_id, save=False)
    except WorkerError as error:
        if error.status != 404:
            return False
    store.clear_stray(worker["worker_id"], session_id)
    return True


def clean_strays(*, client_factory: ClientFactory = default_client) -> int:
    """Retry removing session copies left by ambiguous creates; a gone worker holds none."""
    removed = 0
    for stray in store.strays():
        worker = store.worker(stray["worker_id"])
        session = store.session(stray["session_id"])
        if (
            session is not None
            and session.get("worker_id") == stray["worker_id"]
            and session["state"] in ("active", "migrating", "closing", "opening")
        ):
            store.clear_stray(stray["worker_id"], stray["session_id"])
            continue  # placed there after all: it is the registered copy now
        if (
            worker is None
            or worker["state"] not in store.LIVE_WORKER_STATES
            or not worker.get("url")
        ):
            store.clear_stray(stray["worker_id"], stray["session_id"])
            continue
        removed += _remove_stray(worker, stray["session_id"], client_factory)
    return removed


def validate_request(settings: PoolSettings, request: SessionRequest) -> None:
    from flash.server.pool.pricing import price_for

    if request.base_model not in settings.models:
        raise ValueError(
            f"no Flash Pool for {request.base_model!r}; see GET /v1/pool/models for pooled models"
        )
    if settings.models[request.base_model].max_workers == 0:
        raise ValueError(f"the Flash Pool for {request.base_model!r} is disabled (max=0)")
    if not 1 <= request.lora_rank <= MAX_LORA_RANK:
        raise ValueError(f"lora_rank must be between 1 and {MAX_LORA_RANK}")
    if request.optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {', '.join(sorted(OPTIMIZERS))}")
    price_for(request.base_model)  # an unpriceable model is never offered


def open_session(
    settings: PoolSettings,
    request: SessionRequest,
    *,
    org_id: str,
    key_id: int | None,
    client_factory: ClientFactory = default_client,
) -> dict:
    """Open a session on a warm worker, or raise ``PoolUnavailable`` after joining the queue."""
    validate_request(settings, request)
    session_id = "ps-" + uuid.uuid4().hex
    store.insert_session(
        session_id=session_id,
        org_id=org_id,
        key_id=key_id,
        base_model=request.base_model,
        lora_rank=request.lora_rank,
        optimizer=request.optimizer,
        seed=request.seed,
        init_from=request.init_from,
        state="opening",
    )
    session = store.session(session_id)
    assert session is not None
    worker = place(settings, session, init_from=request.init_from, client_factory=client_factory)
    if worker is None:
        store.execute("DELETE FROM pool_sessions WHERE session_id = ?", (session_id,))
        position = store.note_waiter(org_id, request.base_model)
        pool = settings.models[request.base_model]
        hosted = store.workers(base_model=request.base_model)
        full = len(hosted) >= pool.max_workers and not any(
            w["state"] in ("launching", "booting") for w in hosted
        )
        raise PoolUnavailable(
            code="pool_full" if full else "pool_warming",
            message=(
                f"every {request.base_model} pool worker is full; retry shortly"
                if full
                else f"warming a {request.base_model} pool worker; retry shortly"
            ),
            retry_after=settings.retry_after_s,
            position=position,
        )
    store.update_session(session_id, state="active", last_activity_at=time.time())
    store.clear_waiter(org_id, request.base_model)
    found = store.session(session_id)
    assert found is not None
    return {**connection_info(found, settings), "token": session_token(session_id, org_id)}


def close_session(
    session: dict,
    *,
    save: bool,
    reason: str,
    client_factory: ClientFactory = default_client,
) -> dict:
    """Close one session, asking its worker to save first when ``save``; the resulting row.

    The session is ``closed`` only once its worker confirms the delete, or the worker is gone (not
    live, or no address): until then it stays ``closing`` and ``retry_closing`` asks again, so a
    worker that missed the delete cannot keep serving the session's still-valid token.
    """
    session_id = session["session_id"]
    store.update_session(
        session_id, state="closing", close_reason=reason, close_save=1 if save else 0
    )
    checkpoint = session.get("checkpoint")
    notice = session.get("notice")
    worker = store.worker(session["worker_id"]) if session.get("worker_id") else None
    if worker is not None and worker.get("url") and worker["state"] in store.LIVE_WORKER_STATES:
        try:
            response = client_factory(worker).delete_session(session_id, save=save)
        except WorkerError as error:
            if error.status != 404:  # 404: the worker does not hold it, nothing left to close
                _log.warning("closing pool session %s: %s; will retry", session_id, error)
                store.update_session(
                    session_id, notice=f"close pending: worker error {error.status}"
                )
                found = store.session(session_id)
                assert found is not None
                return found
            response = {}
        checkpoint = checkpoint_of(response) or checkpoint
    elif worker is not None:
        notice = "worker was gone at close; the last known checkpoint is kept"
    store.update_session(
        session_id,
        state="closed",
        closed_at=time.time(),
        checkpoint=checkpoint,
        notice=notice,
    )
    found = store.session(session_id)
    assert found is not None
    return found


def retry_closing(*, client_factory: ClientFactory = default_client) -> int:
    """Ask again for every close a worker has not confirmed yet; returns how many finished."""
    finished = 0
    for session in store.open_sessions(state="closing"):
        result = close_session(
            session,
            save=bool(session.get("close_save")),
            reason=session.get("close_reason") or "closed",
            client_factory=client_factory,
        )
        finished += result["state"] == "closed"
    return finished


def evacuate(
    worker: dict, *, reachable: bool, client_factory: ClientFactory = default_client
) -> int:
    """Move every open session off ``worker`` into ``migrating`` (saving first when reachable)."""
    moved = 0
    for session in store.open_sessions(worker_id=worker["worker_id"]):
        if session["state"] == "closing":
            continue
        checkpoint = session.get("checkpoint")
        notice = None
        if reachable:
            try:
                saved = client_factory(worker).delete_session(session["session_id"], save=True)
                checkpoint = checkpoint_of(saved) or checkpoint
            except WorkerError as error:
                _log.warning("save before migrating %s failed: %s", session["session_id"], error)
        if checkpoint is None:
            notice = "worker lost before a checkpoint; resumed from the session's starting weights"
        # only a session still active on this worker moves: a close that landed while the
        # source was saving wins, and the session is never re-created elsewhere
        moved += store.execute(
            "UPDATE pool_sessions SET state = 'migrating', checkpoint = ?, notice = ?"
            " WHERE session_id = ? AND worker_id = ? AND state = 'active'",
            (
                checkpoint,
                notice or session.get("notice"),
                session["session_id"],
                worker["worker_id"],
            ),
        )
    return moved


ABANDONED_OPENING_S = 600.0


def release_abandoned_openings(*, now: float | None = None) -> int:
    """Drop ``opening`` reservations whose API request died (e.g. a plane restart mid-create).

    Any copy the worker may have created is recorded as a stray, which ``clean_strays`` deletes.
    """
    cutoff = (time.time() if now is None else now) - ABANDONED_OPENING_S
    released = 0
    for session in store.rows(
        "SELECT * FROM pool_sessions WHERE state = 'opening' AND created_at < ?", (cutoff,)
    ):
        if session.get("worker_id"):
            store.note_stray(session["worker_id"], session["session_id"])
        released += store.execute(
            "DELETE FROM pool_sessions WHERE session_id = ? AND state = 'opening'",
            (session["session_id"],),
        )
    return released


def place_migrating(settings: PoolSettings, *, client_factory: ClientFactory = default_client):
    """Re-create migrating sessions on a healthy worker from their last checkpoint."""
    placed = 0
    for session in store.open_sessions(state="migrating"):
        init_from = session.get("checkpoint") or session.get("init_from")
        worker = place(settings, session, init_from=init_from, client_factory=client_factory)
        if worker is None:
            store.note_waiter(session["org_id"], session["base_model"])
            continue
        activated = store.execute(
            "UPDATE pool_sessions SET state = 'active', migrations = migrations + 1,"
            " last_activity_at = ? WHERE session_id = ? AND state = 'migrating'",
            (time.time(), session["session_id"]),
        )
        if not activated:
            # closed by the user while the destination was creating it: undo the re-create
            try:
                client_factory(worker).delete_session(session["session_id"], save=False)
            except WorkerError:
                _log.warning(
                    "cleanup of %s on %s failed", session["session_id"], worker["worker_id"]
                )
            continue
        placed += 1
    return placed
