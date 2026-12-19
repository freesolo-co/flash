"""Routing training rounds: accept a round from the backend, run it on the lease holder, report back.

``POST /v1/routing/rounds`` (internal key) persists the round and answers 202; nothing runs in the
request. Rounds are durable: the row lives in the control-plane SQLite store and each phase's
results under ``data_dir()/routing_rounds/<round id>/``. Only the control-plane lease holder runs
rounds (``RoutingRoundRunner``, started from the leader work). A runner heartbeats the rounds it
owns; a round whose owner stopped heartbeating is claimed again and resumes where it stopped (see
flash.server.domain.ops.routing_pipeline).

The backend hears about a round through ``callback_url``: ``running`` when a runner starts it,
then ``succeeded`` (metrics and the deployed scorer checkpoint) or ``failed`` (an error). A final
status the backend did not take is retried with backoff for a day.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException

from flash._internal.paths import data_dir
from flash.server.domain.ops import routing_io
from flash.server.domain.ops.routing_pipeline import (
    RoundAborted,
    RoundExecution,
    RoundSpec,
    RoundStopped,
)
from flash.server.platform import db

logger = logging.getLogger(__name__)

PROVIDERS = frozenset({"freesolo", "openai", "anthropic", "openrouter", "google", "baseten"})
MAX_CANDIDATES = 8
ACTIVE_STATES = ("queued", "running")
TERMINAL_STATES = ("succeeded", "failed")
MAX_ACTIVE_ENV = "FLASH_ROUTING_MAX_ACTIVE_ROUNDS"
DEFAULT_MAX_ACTIVE = 4
ROUND_TIMEOUT_SECONDS = 24 * 3600  # the backend fails unfinished rounds after one day
STALE_SECONDS = 120
POLL_SECONDS = 5
CALLBACK_RETRY_SECONDS = 24 * 60 * 60
CALLBACK_MAX_BACKOFF_SECONDS = 3600
RETENTION_SECONDS = 30 * 24 * 60 * 60
_ROUND_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_COUNT_FIELDS = ("n_requests", "n_train", "n_eval")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routing_rounds (
  round_id          TEXT PRIMARY KEY,
  org_id            TEXT NOT NULL,
  payload           TEXT NOT NULL,
  state             TEXT NOT NULL,
  phase             TEXT,
  owner             TEXT,
  heartbeat_at      REAL,
  created_at        REAL NOT NULL,
  started_at        REAL,
  finished_at       REAL,
  scorer_run_id     TEXT,
  scorer_model      TEXT,
  n_requests        INTEGER,
  n_train           INTEGER,
  n_eval            INTEGER,
  metrics           TEXT,
  error             TEXT,
  callback_pending  INTEGER NOT NULL DEFAULT 0,
  callback_attempts INTEGER NOT NULL DEFAULT 0,
  callback_next_at  REAL
);
CREATE INDEX IF NOT EXISTS routing_rounds_state_idx ON routing_rounds(state);
"""
_SCHEMA_READY: set[str] = set()
_SCHEMA_LOCK = threading.Lock()


def _conn() -> sqlite3.Connection:
    conn = db._connect()
    path = db.db_path()
    if path not in _SCHEMA_READY:
        with _SCHEMA_LOCK:
            if path not in _SCHEMA_READY:
                conn.executescript(_SCHEMA)
                conn.commit()
                _SCHEMA_READY.add(path)
    return conn


def rounds_dir() -> Path:
    return data_dir() / "routing_rounds"


def get_row(round_id: str) -> dict | None:
    row = _conn().execute("SELECT * FROM routing_rounds WHERE round_id=?", (round_id,)).fetchone()
    return dict(row) if row else None


def public(row: dict) -> dict:
    return {
        "round_id": row["round_id"],
        "state": row["state"],
        "phase": row["phase"],
        "scorer_model": row["scorer_model"],
        "error": row["error"],
        **{field: row[field] for field in _COUNT_FIELDS},
    }


# ---------------------------------------------------------------------------------------------
# validation and submission


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _price(ref: dict, field: str, where: str) -> None:
    value = ref.get(field)
    if value is None:
        return
    if type(value) not in (int, float) or not 0 <= value <= 10_000:
        raise _bad(f"{where}.{field} must be a non-negative number up to 10000 or null")


def _model_ref(raw: Any, where: str) -> dict:
    if not isinstance(raw, dict):
        raise _bad(f"{where} must be a model reference object")
    if not isinstance(raw.get("provider"), str) or raw["provider"] not in PROVIDERS:
        raise _bad(f"{where}.provider must be one of: {', '.join(sorted(PROVIDERS))}")
    model = raw.get("model")
    if not isinstance(model, str) or not 0 < len(model.strip()) <= 300:
        raise _bad(f"{where}.model must be a non-empty string")
    for field in ("input_usd_per_mtok", "output_usd_per_mtok"):
        _price(raw, field, where)
    return {**raw, "model": model.strip()}


def _url(body: dict, field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str):
        raise _bad(f"{field} must be an http(s) URL")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise _bad(f"{field} must be an http(s) URL")
    return value


def _project_id(router: dict) -> str:
    raw = router.get("project_id")
    try:
        return str(uuid.UUID(raw.strip() if isinstance(raw, str) else ""))
    except ValueError:
        raise _bad("router.project_id must be a UUID") from None


def validate(body: Any) -> dict:
    """The normalized round payload; HTTP 400 on anything the round could not run with."""
    if not isinstance(body, dict):
        raise _bad("body must be a JSON object")
    round_id = body.get("round_id")
    if not isinstance(round_id, str) or not _ROUND_ID_RE.fullmatch(round_id):
        raise _bad("round_id must be 1-128 letters, digits, '_' or '-'")
    org_id = body.get("org_id")
    if not isinstance(org_id, str) or not org_id.strip():
        raise _bad("org_id is required")
    router = body.get("router")
    if not isinstance(router, dict):
        raise _bad("router must be an object")
    criteria = router.get("evaluation_criteria")
    if criteria is not None:
        if not isinstance(criteria, str) or len(criteria.strip()) > 2000:
            raise _bad("router.evaluation_criteria must be a string of up to 2000 characters")
        router = {**router, "evaluation_criteria": criteria.strip() or None}
    current = _model_ref(router.get("current"), "router.current")
    raw_candidates = router.get("candidates")
    if not isinstance(raw_candidates, list) or not 1 <= len(raw_candidates) <= MAX_CANDIDATES:
        raise _bad(f"router.candidates must list 1-{MAX_CANDIDATES} model references")
    candidates = [
        _model_ref(raw, f"router.candidates[{index}]") for index, raw in enumerate(raw_candidates)
    ]
    models = [ref["model"] for ref in candidates]
    if len(set(models)) != len(models) or current["model"] in models:
        raise _bad("router.candidates must be distinct models other than router.current")
    return {
        "round_id": round_id,
        "org_id": org_id.strip(),
        "project_id": _project_id(router),
        "router": {**router, "current": current, "candidates": candidates},
        "dataset_url": _url(body, "dataset_url"),
        "callback_url": _url(body, "callback_url"),
    }


def submit(body: Any, key: dict) -> dict:
    """Persist a round for the runner; a round id already known returns that round unchanged."""
    if key.get("auth_kind") != "internal":
        raise HTTPException(status_code=403, detail="routing rounds take the platform key")
    payload = validate(body)
    conn = _conn()
    with conn:
        conn.execute(
            "INSERT INTO routing_rounds (round_id, org_id, payload, state, created_at)"
            " VALUES (?,?,?,?,?) ON CONFLICT(round_id) DO NOTHING",
            (payload["round_id"], payload["org_id"], json.dumps(payload), "queued", time.time()),
        )
    row = get_row(payload["round_id"])
    if row is None:
        raise HTTPException(status_code=503, detail="routing round was not recorded; retry")
    if json.loads(row["payload"]) != payload:
        raise HTTPException(status_code=409, detail="round_id already has a different payload")
    return public(row)


# ---------------------------------------------------------------------------------------------
# callbacks


def callback_body(row: dict) -> dict:
    body: dict[str, Any] = {"status": row["state"]}
    body.update({field: row[field] for field in _COUNT_FIELDS if row[field] is not None})
    if row["state"] == "succeeded":
        body["metrics"] = json.loads(row["metrics"])
        body["scorer_model"] = row["scorer_model"]
    elif row["state"] == "failed":
        body["error"] = row["error"] or "routing round failed"
    return body


def _delivered(status: int | None) -> bool | None:
    """True when taken, False when refused for good, None when worth retrying."""
    if status is None or status in (408, 425, 429) or status >= 500:
        return None
    return 200 <= status < 300 or False


# ---------------------------------------------------------------------------------------------
# execution


class RoutingRoundRunner:
    """Claims and runs routing rounds on the control-plane lease holder."""

    def __init__(self, *, io=None, supervisor=None, clock=time.time, post=None) -> None:
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.io = io if io is not None else routing_io.PlaneRoundIO(supervisor)
        self.clock = clock
        self.post = post or routing_io.post_callback
        self.max_active = _max_active()
        self.stopping = threading.Event()
        self.active: dict[str, tuple[threading.Event, threading.Thread]] = {}
        self._thread: threading.Thread | None = None
        self._last_cleanup = 0.0
        # Final statuses are sent from the loop and from a round's own thread as it finishes;
        # one sender at a time keeps a status from being posted twice.
        self._deliver_lock = threading.Lock()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="routing-rounds", daemon=True)
        self._thread.start()

    def signal_stop(self) -> None:
        self.stopping.set()

    def release(self) -> None:
        """Stop and hand every round this runner owns to the next lease holder."""
        self.stopping.set()
        for stop, _ in list(self.active.values()):
            stop.set()
        if self._thread is not None:
            self._thread.join(POLL_SECONDS * 2)
        conn = _conn()
        with conn:
            conn.execute(
                "UPDATE routing_rounds SET owner=NULL, heartbeat_at=NULL WHERE owner=?",
                (self.owner,),
            )

    def _loop(self) -> None:
        while not self.stopping.is_set():
            try:
                self.tick()
            except Exception:
                logger.exception("routing_round_runner_tick_failed")
            self.stopping.wait(POLL_SECONDS)

    def tick(self) -> None:
        now = self.clock()
        for round_id, (_, thread) in list(self.active.items()):
            if not thread.is_alive():
                del self.active[round_id]
        conn = _conn()
        if self.active:
            with conn:
                conn.execute(
                    f"UPDATE routing_rounds SET heartbeat_at=? WHERE owner=? AND round_id IN "
                    f"({','.join('?' * len(self.active))})",
                    (now, self.owner, *self.active),
                )
        while len(self.active) < self.max_active and not self.stopping.is_set():
            row = self._claim(now)
            if row is None:
                break
            stop = threading.Event()
            thread = threading.Thread(
                target=self.execute,
                args=(row, stop),
                name=f"routing-round-{row['round_id'][-8:]}",
                daemon=True,
            )
            self.active[row["round_id"]] = (stop, thread)
            thread.start()
        self.deliver_pending(now)
        if now - self._last_cleanup > 3600:
            self._last_cleanup = now
            self._cleanup(now)

    def _claim(self, now: float) -> dict | None:
        # A round this runner is still executing is never claimed again, even if its heartbeat
        # lapsed (a slow tick): a second thread would replay, judge and train it twice.
        running = tuple(self.active)
        exclude = f" AND round_id NOT IN ({','.join('?' * len(running))})" if running else ""
        conn = _conn()
        with conn:
            row = conn.execute(
                "SELECT round_id FROM routing_rounds WHERE state IN (?,?) AND "
                "(owner IS NULL OR heartbeat_at IS NULL OR heartbeat_at < ?)"
                f"{exclude} ORDER BY created_at LIMIT 1",
                (*ACTIVE_STATES, now - STALE_SECONDS, *running),
            ).fetchone()
            if row is None:
                return None
            claimed = conn.execute(
                "UPDATE routing_rounds SET owner=?, heartbeat_at=? WHERE round_id=? AND state IN "
                "(?,?) AND (owner IS NULL OR heartbeat_at IS NULL OR heartbeat_at < ?)",
                (self.owner, now, row["round_id"], *ACTIVE_STATES, now - STALE_SECONDS),
            ).rowcount
        return get_row(row["round_id"]) if claimed else None

    def _update(self, round_id: str, **fields: Any) -> None:
        names = ", ".join(f"{name}=?" for name in fields)
        conn = _conn()
        with conn:
            updated = conn.execute(
                f"UPDATE routing_rounds SET {names} WHERE round_id=? AND owner=? AND state IN (?,?)",
                (*fields.values(), round_id, self.owner, *ACTIVE_STATES),
            ).rowcount
        if not updated:
            raise RoundStopped("round is no longer owned here")

    def _stopped(self, round_id: str, stop: threading.Event) -> bool:
        if self.stopping.is_set() or stop.is_set():
            return True
        owned = (
            _conn()
            .execute(
                "SELECT created_at FROM routing_rounds WHERE round_id=? AND owner=? AND state='running'",
                (round_id, self.owner),
            )
            .fetchone()
        )
        if owned is None:
            stop.set()
        elif self.clock() - owned["created_at"] >= ROUND_TIMEOUT_SECONDS:
            raise RoundAborted("routing round expired")
        return stop.is_set()

    def execute(self, row: dict, stop: threading.Event) -> None:
        round_id = row["round_id"]
        folder = rounds_dir() / round_id
        folder.mkdir(parents=True, exist_ok=True)
        # A stale owner may still be draining network calls. Serialize writers (including
        # scorer dispatch) across processes, but never hold a SQLite transaction during I/O.
        with (folder / ".execution.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = get_row(round_id)
            if current and current["owner"] == self.owner and not self.stopping.is_set():
                self._execute_locked(current, stop, folder)

    def _execute_locked(self, row: dict, stop: threading.Event, folder: Path) -> None:
        round_id = row["round_id"]
        payload = json.loads(row["payload"])
        try:
            self._update(round_id, state="running", started_at=row["started_at"] or self.clock())
            if self._stopped(round_id, stop):
                raise RoundStopped("runner stopping")
            outcome = _delivered(self.post(payload["callback_url"], {"status": "running"}))
            if outcome is None:
                # Retry after the heartbeat expires, before any potentially paid work.
                raise RoundStopped("backend unavailable")
            if not outcome:
                raise RoundAborted("backend refused the running status")
            spec = RoundSpec(
                round_id=round_id,
                org_id=payload["org_id"],
                project_id=payload["project_id"],
                router=payload["router"],
                dataset_url=payload["dataset_url"],
            )
            execution = RoundExecution(
                spec,
                self.io,
                folder,
                update=lambda **fields: self._update(round_id, **fields),
                stopped=lambda: self._stopped(round_id, stop),
                scorer_run_id=row["scorer_run_id"],
                scorer_model=row["scorer_model"],
            )
            metrics = execution.run()
            self._finish(round_id, "succeeded", metrics=json.dumps(metrics))
        except RoundStopped:
            return
        except RoundAborted as exc:
            logger.warning("routing_round_aborted round=%s error=%s", round_id, exc)
            self._finish(round_id, "failed", error=str(exc))
        except Exception as exc:
            logger.exception("routing_round_failed round=%s", round_id)
            self._finish(round_id, "failed", error=f"routing round failed: {type(exc).__name__}")

    def _finish(self, round_id: str, state: str, **fields: Any) -> None:
        try:
            self._update(
                round_id,
                state=state,
                finished_at=self.clock(),
                callback_pending=1,
                callback_next_at=0.0,
                **fields,
            )
        except RoundStopped:
            return
        self.deliver_pending(self.clock(), round_id=round_id)

    def deliver_pending(self, now: float, *, round_id: str | None = None) -> None:
        """Send due final statuses; a refused or day-old one is dropped with a log line."""
        with self._deliver_lock:
            self._deliver_pending(now, round_id)

    def _deliver_pending(self, now: float, round_id: str | None) -> None:
        query = "SELECT * FROM routing_rounds WHERE callback_pending=1 AND callback_next_at<=?"
        args: list[Any] = [now]
        if round_id is not None:
            query += " AND round_id=?"
            args.append(round_id)
        for row in [dict(r) for r in _conn().execute(query, args).fetchall()]:
            url = json.loads(row["payload"])["callback_url"]
            outcome = _delivered(self.post(url, callback_body(row)))
            attempts = row["callback_attempts"] + 1
            give_up = outcome is None and now - (row["finished_at"] or now) > CALLBACK_RETRY_SECONDS
            if outcome is False or give_up:
                logger.error(
                    "routing_callback_dropped round=%s attempts=%d", row["round_id"], attempts
                )
            pending = 1 if outcome is None and not give_up else 0
            delay = min(CALLBACK_MAX_BACKOFF_SECONDS, 30 * 2 ** min(attempts, 10))
            conn = _conn()
            with conn:
                conn.execute(
                    "UPDATE routing_rounds SET callback_pending=?, callback_attempts=?,"
                    " callback_next_at=? WHERE round_id=?",
                    (pending, attempts, now + delay, row["round_id"]),
                )

    def _cleanup(self, now: float) -> None:
        conn = _conn()
        rows = conn.execute(
            "SELECT round_id FROM routing_rounds WHERE state IN (?,?) AND callback_pending=0"
            " AND finished_at < ?",
            (*TERMINAL_STATES, now - RETENTION_SECONDS),
        ).fetchall()
        for row in rows:
            shutil.rmtree(rounds_dir() / row["round_id"], ignore_errors=True)
            with conn:
                conn.execute("DELETE FROM routing_rounds WHERE round_id=?", (row["round_id"],))


def _max_active() -> int:
    raw = (os.environ.get(MAX_ACTIVE_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_ACTIVE
    except ValueError:
        value = DEFAULT_MAX_ACTIVE
    return value if value > 0 else DEFAULT_MAX_ACTIVE
