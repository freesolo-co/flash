"""Durable Flash Pool state: workers, sessions, waiters, the usage outbox and settlements.

One SQLite file beside the plane's ``server.db`` (``FLASH_POOL_DB`` overrides the path), in WAL
mode with a busy timeout, so the API threads and the leader's loops share it safely. Every
mutation that must be atomic (ingesting a usage page with its cursor, sealing a settlement with
its events) runs in one ``transaction()``.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from flash._internal.paths import data_dir

DB_ENV = "FLASH_POOL_DB"

SCHEMA = """
CREATE TABLE IF NOT EXISTS pool_workers (
  worker_id TEXT PRIMARY KEY,
  base_model TEXT NOT NULL,
  provider TEXT NOT NULL,
  instance_id TEXT,
  region TEXT,
  gpu TEXT,
  hourly_usd REAL,
  url TEXT,
  tls_cert TEXT,
  state TEXT NOT NULL,
  created_at REAL NOT NULL,
  ready_at REAL,
  last_health_at REAL,
  health_failures INTEGER NOT NULL DEFAULT 0,
  sessions_active INTEGER NOT NULL DEFAULT 0,
  sessions_paged INTEGER NOT NULL DEFAULT 0,
  queue_depth INTEGER NOT NULL DEFAULT 0,
  health_json TEXT,
  empty_since REAL,
  usage_cursor TEXT,
  detail TEXT
);
CREATE INDEX IF NOT EXISTS pool_workers_model_idx ON pool_workers(base_model, state);
CREATE TABLE IF NOT EXISTS pool_sessions (
  session_id TEXT PRIMARY KEY,
  org_id TEXT NOT NULL,
  key_id INTEGER,
  base_model TEXT NOT NULL,
  lora_rank INTEGER NOT NULL,
  optimizer TEXT NOT NULL,
  seed INTEGER,
  init_from TEXT,
  worker_id TEXT,
  state TEXT NOT NULL,
  checkpoint TEXT,
  created_at REAL NOT NULL,
  last_activity_at REAL NOT NULL,
  closed_at REAL,
  close_reason TEXT,
  notice TEXT,
  close_save INTEGER,
  migrations INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pool_sessions_org_idx ON pool_sessions(org_id, state);
CREATE INDEX IF NOT EXISTS pool_sessions_worker_idx ON pool_sessions(worker_id, state);
CREATE TABLE IF NOT EXISTS pool_waiters (
  org_id TEXT NOT NULL,
  base_model TEXT NOT NULL,
  first_seen REAL NOT NULL,
  last_seen REAL NOT NULL,
  PRIMARY KEY (org_id, base_model)
);
CREATE TABLE IF NOT EXISTS pool_usage_events (
  worker_id TEXT NOT NULL,
  event_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  org_id TEXT NOT NULL,
  base_model TEXT NOT NULL,
  kind TEXT NOT NULL,
  tokens INTEGER NOT NULL,
  at REAL,
  cost_usd TEXT NOT NULL,
  price_version TEXT NOT NULL,
  settlement_id TEXT,
  ingested_at REAL NOT NULL,
  PRIMARY KEY (worker_id, event_id)
);
CREATE INDEX IF NOT EXISTS pool_usage_unsettled_idx
  ON pool_usage_events(settlement_id, session_id);
CREATE TABLE IF NOT EXISTS pool_session_billing (
  session_id TEXT PRIMARY KEY,
  carry_usd TEXT NOT NULL DEFAULT '0',
  next_seq INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pool_settlements (
  settlement_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  org_id TEXT NOT NULL,
  base_model TEXT NOT NULL,
  amount_cents INTEGER NOT NULL,
  detail_json TEXT NOT NULL,
  state TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_at REAL NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at REAL NOT NULL,
  charged_at REAL
);
CREATE TABLE IF NOT EXISTS pool_strays (
  worker_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  created_at REAL NOT NULL,
  PRIMARY KEY (worker_id, session_id)
);
CREATE INDEX IF NOT EXISTS pool_settlements_state_idx ON pool_settlements(state);
"""

_LOCAL = threading.local()
_INIT_LOCK = threading.Lock()
_INITIALIZED: set[str] = set()


def db_path() -> str:
    configured = os.environ.get(DB_ENV, "").strip()
    return configured or str(data_dir() / "pool.db")


def _connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    with _INIT_LOCK:
        if path not in _INITIALIZED or not Path(path).exists():
            conn.executescript(SCHEMA)
            _INITIALIZED.add(path)
    return conn


def connection() -> sqlite3.Connection:
    """This thread's connection to the current pool database (reopened when the path changes)."""
    path = db_path()
    cached = getattr(_LOCAL, "conns", None)
    if cached is None:
        cached = _LOCAL.conns = {}
    conn = cached.get(path)
    if conn is None or not Path(path).exists():
        conn = cached[path] = _connect(path)
    return conn


def reset_for_tests() -> None:
    """Drop cached connections and schema marks (tests point ``FLASH_POOL_DB`` at a tmp file)."""
    conns = getattr(_LOCAL, "conns", None) or {}
    for conn in conns.values():
        with contextlib.suppress(Exception):
            conn.close()
    _LOCAL.conns = {}
    with _INIT_LOCK:
        _INITIALIZED.clear()


@contextlib.contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` .. ``COMMIT``: one writer at a time, rolled back on any error."""
    conn = connection()
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def rows(sql: str, params: tuple = ()) -> list[dict]:
    return [dict(row) for row in connection().execute(sql, params).fetchall()]


def row(sql: str, params: tuple = ()) -> dict | None:
    found = connection().execute(sql, params).fetchone()
    return dict(found) if found is not None else None


def execute(sql: str, params: tuple = ()) -> int:
    """Run one autocommitted statement; returns the changed row count."""
    return connection().execute(sql, params).rowcount


# --- workers -------------------------------------------------------------------------------------

LIVE_WORKER_STATES = ("launching", "booting", "ready", "unhealthy", "draining")


def insert_worker(**fields) -> None:
    fields.setdefault("created_at", time.time())
    columns = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    execute(f"INSERT INTO pool_workers ({columns}) VALUES ({marks})", tuple(fields.values()))


def update_worker(worker_id: str, **fields) -> None:
    assignments = ", ".join(f"{name} = ?" for name in fields)
    execute(
        f"UPDATE pool_workers SET {assignments} WHERE worker_id = ?",
        (*fields.values(), worker_id),
    )


def worker(worker_id: str) -> dict | None:
    return row("SELECT * FROM pool_workers WHERE worker_id = ?", (worker_id,))


def workers(*, base_model: str | None = None, states: tuple[str, ...] = LIVE_WORKER_STATES):
    marks = ", ".join("?" for _ in states)
    sql = f"SELECT * FROM pool_workers WHERE state IN ({marks})"
    params: tuple = tuple(states)
    if base_model is not None:
        sql += " AND base_model = ?"
        params = (*params, base_model)
    return rows(sql + " ORDER BY created_at", params)


# --- sessions ------------------------------------------------------------------------------------

OPEN_SESSION_STATES = ("active", "migrating", "closing")


def insert_session(**fields) -> None:
    now = time.time()
    fields.setdefault("created_at", now)
    fields.setdefault("last_activity_at", now)
    columns = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    execute(f"INSERT INTO pool_sessions ({columns}) VALUES ({marks})", tuple(fields.values()))


def update_session(session_id: str, **fields) -> None:
    assignments = ", ".join(f"{name} = ?" for name in fields)
    execute(
        f"UPDATE pool_sessions SET {assignments} WHERE session_id = ?",
        (*fields.values(), session_id),
    )


def session(session_id: str) -> dict | None:
    return row("SELECT * FROM pool_sessions WHERE session_id = ?", (session_id,))


def sessions_for_org(org_id: str, *, include_closed: bool = False, limit: int | None = 200):
    """An org's sessions, newest first; ``limit=None`` returns every one (enforcement paths)."""
    sql = "SELECT * FROM pool_sessions WHERE org_id = ?"
    if not include_closed:
        sql += " AND state IN ('active', 'migrating', 'closing')"
    sql += " ORDER BY created_at DESC"
    if limit is None:
        return rows(sql, (org_id,))
    return rows(sql + " LIMIT ?", (org_id, limit))


# --- stray copies: sessions a worker may hold that the registry does not point at --------------


def note_stray(worker_id: str, session_id: str) -> None:
    execute(
        "INSERT OR IGNORE INTO pool_strays (worker_id, session_id, created_at) VALUES (?, ?, ?)",
        (worker_id, session_id, time.time()),
    )


def strays() -> list[dict]:
    return rows("SELECT * FROM pool_strays ORDER BY created_at")


def clear_stray(worker_id: str, session_id: str) -> None:
    execute(
        "DELETE FROM pool_strays WHERE worker_id = ? AND session_id = ?", (worker_id, session_id)
    )


def open_sessions(*, worker_id: str | None = None, state: str | None = None) -> list[dict]:
    sql = "SELECT * FROM pool_sessions WHERE state IN ('active', 'migrating', 'closing')"
    params: tuple = ()
    if worker_id is not None:
        sql += " AND worker_id = ?"
        params = (*params, worker_id)
    if state is not None:
        sql += " AND state = ?"
        params = (*params, state)
    return rows(sql + " ORDER BY created_at", params)


HOSTED_SESSION_STATES = ("opening", "active", "migrating", "closing")


def hosted_sessions(worker_id: str) -> int:
    """Sessions that pin a worker: reserved (``opening``) ones included, so it is never retired."""
    found = row(
        "SELECT COUNT(*) AS n FROM pool_sessions WHERE worker_id = ? AND state IN"
        " ('opening', 'active', 'migrating', 'closing')",
        (worker_id,),
    )
    return int(found["n"]) if found else 0


def reserve_on(session_id: str, worker_id: str) -> bool:
    """Point an opening/migrating session at ``worker_id`` iff that worker is still ``ready``.

    One statement, so it serializes against ``retire_if_empty``: either the reservation lands
    first (and the worker is no longer empty) or the worker left ``ready`` first (and the
    reservation is refused).
    """
    return (
        execute(
            "UPDATE pool_sessions SET worker_id = ? WHERE session_id = ?"
            " AND state IN ('opening', 'migrating')"
            " AND EXISTS (SELECT 1 FROM pool_workers WHERE worker_id = ? AND state = 'ready')",
            (worker_id, session_id, worker_id),
        )
        == 1
    )


def drain_if_empty(worker_id: str, reason: str) -> bool:
    """Move a ready worker to ``draining`` iff no session pins it (atomic with ``reserve_on``)."""
    return (
        execute(
            "UPDATE pool_workers SET state = 'draining', detail = ?, empty_since = ?"
            " WHERE worker_id = ? AND state = 'ready' AND NOT EXISTS (SELECT 1 FROM pool_sessions"
            " WHERE worker_id = ? AND state IN ('opening', 'active', 'migrating', 'closing'))",
            (reason, time.time(), worker_id, worker_id),
        )
        == 1
    )


def touch_session(session_id: str, at: float | None = None) -> None:
    """Record activity; never moves ``last_activity_at`` backwards."""
    stamp = time.time() if at is None else at
    execute(
        "UPDATE pool_sessions SET last_activity_at = MAX(last_activity_at, ?) WHERE session_id = ?",
        (stamp, session_id),
    )


# --- waiters (the queue a 503 reports a position in) ----------------------------------------------

WAITER_TTL_S = 180.0


def note_waiter(org_id: str, base_model: str) -> int:
    """Record that ``org_id`` waits for ``base_model``; its 1-based position among live waiters."""
    now = time.time()
    with transaction() as conn:
        conn.execute("DELETE FROM pool_waiters WHERE last_seen < ?", (now - WAITER_TTL_S,))
        conn.execute(
            "INSERT INTO pool_waiters (org_id, base_model, first_seen, last_seen) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(org_id, base_model) DO UPDATE SET last_seen = ?",
            (org_id, base_model, now, now, now),
        )
        ahead = conn.execute(
            "SELECT COUNT(*) FROM pool_waiters WHERE base_model = ? AND first_seen < "
            "(SELECT first_seen FROM pool_waiters WHERE org_id = ? AND base_model = ?)",
            (base_model, org_id, base_model),
        ).fetchone()[0]
    return int(ahead) + 1


def clear_waiter(org_id: str, base_model: str) -> None:
    execute("DELETE FROM pool_waiters WHERE org_id = ? AND base_model = ?", (org_id, base_model))


def waiting(base_model: str) -> int:
    cutoff = time.time() - WAITER_TTL_S
    found = row(
        "SELECT COUNT(*) AS n FROM pool_waiters WHERE base_model = ? AND last_seen >= ?",
        (base_model, cutoff),
    )
    return int(found["n"]) if found else 0
