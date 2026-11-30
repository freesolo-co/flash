"""SQLite store for control-plane keys and run ownership."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import threading
import time
from pathlib import Path

from flash._internal.paths import data_dir

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  key_hash     TEXT NOT NULL UNIQUE,
  key_prefix   TEXT NOT NULL,
  email        TEXT,
  created_at   REAL NOT NULL,
  last_used_at REAL,
  disabled     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
  run_id     TEXT PRIMARY KEY,
  key_id     INTEGER NOT NULL REFERENCES api_keys(id),
  kind       TEXT NOT NULL DEFAULT 'train',
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_key_idx ON runs(key_id);
CREATE TABLE IF NOT EXISTS run_submissions (
  key_id INTEGER NOT NULL REFERENCES api_keys(id),
  submission_id TEXT NOT NULL,
  request_hash TEXT,
  run_id TEXT NOT NULL UNIQUE,
  accepted INTEGER NOT NULL DEFAULT 0,
  cancelled INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  PRIMARY KEY (key_id, submission_id)
);
"""


# Tests override with monkeypatch.setattr(db, "DB_PATH", tmp).
DB_PATH = str(data_dir() / "server.db")

BUSY_TIMEOUT_ENV = "FLASH_SQLITE_BUSY_TIMEOUT_SECONDS"
_DEFAULT_BUSY_TIMEOUT_S = 30.0
_LAST_USED_WRITE_INTERVAL_S = 60.0
_INITIALIZATION_LOCK = threading.Lock()
_INITIALIZED_DATABASES: dict[tuple[int, str], tuple[int, int]] = {}
_CONNECTIONS = threading.local()


def db_path() -> str:
    return DB_PATH


def busy_timeout_s() -> float:
    """How long to wait for a lock held by another writer before giving up.

    Networked storage can hold a lock far longer than a local volume, and the only symptom is a
    "database is locked" error surfacing as a failed API call. This raises the patience, not the
    durability: journal mode, ``synchronous``, and foreign keys are correctness choices and are
    deliberately not configurable. A non-positive or unparseable value falls back to the default
    rather than disabling the wait, since a zero timeout turns ordinary contention into errors.
    """
    raw = os.environ.get(BUSY_TIMEOUT_ENV, "").strip()
    if not raw:
        return _DEFAULT_BUSY_TIMEOUT_S
    try:
        seconds = float(raw)
    except ValueError:
        return _DEFAULT_BUSY_TIMEOUT_S
    return seconds if math.isfinite(seconds) and seconds > 0 else _DEFAULT_BUSY_TIMEOUT_S


def _database_file_identity(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_dev, stat.st_ino


def _initialize_database(path: str) -> None:
    database = (os.getpid(), path)
    identity = _database_file_identity(path)
    if identity is not None and _INITIALIZED_DATABASES.get(database) == identity:
        return
    _INITIALIZATION_LOCK.acquire()
    try:
        identity = _database_file_identity(path)
        if identity is not None and _INITIALIZED_DATABASES.get(database) == identity:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + busy_timeout_s()
        backoff = 0.01
        schema_identity = None
        while True:
            conn = None
            retry_delay = None
            try:
                remaining = max(deadline - time.monotonic(), 0.0)
                conn = sqlite3.connect(path, timeout=remaining)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                _migrate_runs_org(conn)
                conn.commit()
                # Record the identity of the file the schema actually ran on while
                # the connection is still open, so a file replaced at the same path
                # afterwards can't be cached as initialized without _SCHEMA on it.
                schema_identity = _database_file_identity(path)
            except sqlite3.OperationalError as exc:
                error_code = getattr(exc, "sqlite_errorcode", None)
                primary_error_code = error_code & 0xFF if isinstance(error_code, int) else None
                lock_message = "locked" in str(exc).lower() or "busy" in str(exc).lower()
                if (
                    primary_error_code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
                    and not lock_message
                ):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                retry_delay = min(backoff, remaining)
            finally:
                if conn is not None:
                    conn.close()
            if retry_delay is None:
                break
            # Don't hold the initialization lock while backing off: another process
            # may finish creating the schema, and sibling threads shouldn't block on
            # in-process init for the whole deadline.
            _INITIALIZATION_LOCK.release()
            try:
                time.sleep(retry_delay)
            finally:
                _INITIALIZATION_LOCK.acquire()
            backoff = min(backoff * 2, 0.25)
            identity = _database_file_identity(path)
            if identity is not None and _INITIALIZED_DATABASES.get(database) == identity:
                return
        if schema_identity is None:
            _INITIALIZED_DATABASES.pop(database, None)
            raise sqlite3.OperationalError("database disappeared during schema initialization")
        _INITIALIZED_DATABASES[database] = schema_identity
    finally:
        _INITIALIZATION_LOCK.release()


def _migrate_runs_org(conn: sqlite3.Connection) -> None:
    """Add ``runs.org_id`` (the org-wide listing index) to a store created before it existed.

    NULL means "not yet known": ``deps.listed_runs`` backfills it from the persisted status. Two
    processes can both see the column missing; the loser's duplicate-column error is a no-op.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    if "org_id" not in columns:
        try:
            conn.execute("ALTER TABLE runs ADD COLUMN org_id TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc).lower():
                raise
    conn.execute("CREATE INDEX IF NOT EXISTS runs_org_idx ON runs(org_id)")


def _connect() -> sqlite3.Connection:
    path = db_path()
    process_id = os.getpid()
    _initialize_database(path)
    file_identity = _database_file_identity(path)
    if file_identity is None:
        raise sqlite3.OperationalError("database disappeared after schema initialization")

    conn = getattr(_CONNECTIONS, "connection", None)
    if (
        conn is None
        or getattr(_CONNECTIONS, "path", None) != path
        or getattr(_CONNECTIONS, "process_id", None) != process_id
        or getattr(_CONNECTIONS, "file_identity", None) != file_identity
    ):
        # Clear the pooled handle before reopening so a failed reconnect never
        # leaves a stale/closed connection behind for this thread to reuse.
        _CONNECTIONS.connection = None
        _CONNECTIONS.path = None
        _CONNECTIONS.process_id = None
        _CONNECTIONS.file_identity = None
        if conn is not None:
            conn.close()
        conn = sqlite3.connect(path, timeout=busy_timeout_s())
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        opened_identity = _database_file_identity(path)
        if opened_identity is None or opened_identity != file_identity:
            # The file was removed or replaced between the identity check and the
            # open, so this connection may point at a ghost inode. Discard it and
            # let the caller retry rather than caching a mismatched identity pair.
            conn.close()
            raise sqlite3.OperationalError("database changed while opening a pooled connection")
        _CONNECTIONS.connection = conn
        _CONNECTIONS.path = path
        _CONNECTIONS.process_id = process_id
        _CONNECTIONS.file_identity = opened_identity
    return conn


def hash_key(api_key: str) -> str:
    # High-entropy machine tokens — unsalted SHA-256 is fine; CodeQL password-hashing rule doesn't apply.
    return hashlib.sha256(api_key.encode()).hexdigest()


def ensure_internal_key(api_key: str) -> dict:
    """Provision a row for the shared freesolo internal/service key (idempotent)."""
    now = time.time()
    internal_email = "internal@freesolo.co"
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO api_keys (key_hash, key_prefix, email, created_at) "
            "VALUES (?, ?, ?, ?)",
            (hash_key(api_key), INTERNAL_KEY_PREFIX, internal_email, now),
        )
        conn.execute(
            "UPDATE api_keys SET email = ? WHERE key_hash = ? AND key_prefix = ?",
            (internal_email, hash_key(api_key), INTERNAL_KEY_PREFIX),
        )
    row = lookup_key(api_key)
    if row is None:  # pragma: no cover - the row was just inserted
        raise RuntimeError("failed to provision the internal service key")
    return row


# The standalone plane's owner row is keyed on this sentinel instead of a key hash, so its `id`
# -- which every `runs.key_id` points at -- does NOT change when the operator rotates
# FREESOLO_INTERNAL_KEY. A sha256 digest is 64 hex chars, so this can never collide with one.
_STANDALONE_OWNER_HASH = "standalone-operator"


def ensure_standalone_owner() -> dict:
    """The single owner row for a standalone plane, independent of the operator key's VALUE.

    Standalone is single-tenant: the operator key is the only credential, so it owns every run.
    Deriving the owner row from the key's hash meant rotating that key (or regenerating it after
    a restart) minted a NEW row with a new id, and every existing run -- matched by
    ``runs.key_id`` -- became invisible: absent from the listing, 404 on status, logs, cancel.
    An in-flight job would keep burning GPU hours with no supported way for the new credential to
    stop it, which makes rotating a COMPROMISED key the thing that costs you control of the plane.

    Not reachable by presenting a token: nothing hashes to the sentinel, so this row is only ever
    returned to a caller who already matched the operator key in ``authenticate``.

    Runs already in the store are ADOPTED, not orphaned. A plane that ran managed first -- or ran
    on an earlier build of this code -- has runs pointing at whichever key row created them, and
    leaving them there would reproduce the bug this row exists to fix the moment standalone is
    switched on: empty listing, 404 on status/logs/cancel, an in-flight job still spending. Adopting
    is sound precisely because standalone is SINGLE-TENANT: there is exactly one principal, so
    every run in this store is already the operator's, and there is no second identity that
    reassignment could take a run away from.

    Called on EVERY authenticated request, so in the steady state this function must issue NO
    write statements at all. SQLite has a single write slot and takes it for any write regardless
    of how many rows the statement touches, so a no-op write still serializes concurrent
    status/logs/submit behind whichever request happens to be recording a run -- up to the
    connection's 30s timeout. Measured under WAL, both of the writes below block a second writer
    exactly as hard as a real INSERT does when they change nothing, so both are guarded by a read:

    - The `INSERT OR IGNORE` is read-guarded rather than fired blind. It is NOT a cost problem
      (the unique-index probe is cheaper per call than the SELECT that replaces it) -- it is
      purely that it takes the write slot. Kept as OR IGNORE in the miss path because two threads
      can both miss the SELECT and race to insert; OR IGNORE makes the loser a no-op instead of
      an IntegrityError, and the re-read then returns the winner's row.
    - The adoption `UPDATE` cannot use `runs_key_idx` (`WHERE key_id != ?` plans as `SCAN runs`),
      so unguarded it would also full-scan the whole run history every request. The `< or >`
      split is a MULTI-INDEX OR over the covering index that stops at the first foreign row: at
      50k runs, 1.22 ms/call becomes 0.003 ms/call. Standalone mints no new foreign rows --
      `record_run` takes the key_id of the authenticated identity, which is this row -- so the
      guard cannot miss a run that appears later.
    """
    now = time.time()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM api_keys WHERE key_hash = ?", (_STANDALONE_OWNER_HASH,)
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT OR IGNORE INTO api_keys (key_hash, key_prefix, email, created_at) "
                "VALUES (?, ?, ?, ?)",
                (_STANDALONE_OWNER_HASH, "standalone", "operator@localhost", now),
            )
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?", (_STANDALONE_OWNER_HASH,)
            ).fetchone()
        if row is None:  # pragma: no cover - the row was just inserted
            raise RuntimeError("failed to provision the standalone owner row")
        unowned = conn.execute(
            "SELECT 1 FROM runs WHERE key_id < ? OR key_id > ? LIMIT 1", (row["id"], row["id"])
        ).fetchone()
        if unowned is not None:
            conn.execute("UPDATE runs SET key_id = ? WHERE key_id != ?", (row["id"], row["id"]))
    return dict(row)


def ensure_external_key(
    api_key: str, *, key_prefix: str | None = None, email: str | None = None
) -> dict | None:
    """Provision a per-token row for a verified external (freesolo USER) key (idempotent).

    Returns None if the key exists but is disabled (revoked keys stay rejected, not revived)."""
    now = time.time()
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO api_keys (key_hash, key_prefix, email, created_at) "
            "VALUES (?, ?, ?, ?)",
            (hash_key(api_key), key_prefix or "freesolo", email, now),
        )
    return lookup_key(api_key)


def lookup_key(api_key: str) -> dict | None:
    """Resolve a presented key to its row (and touch last_used_at); None if unknown/disabled."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM api_keys WHERE key_hash = ? AND disabled = 0",
            (hash_key(api_key),),
        ).fetchone()
        if row is None:
            return None
        now = time.time()
        stale_before = now - _LAST_USED_WRITE_INTERVAL_S
        if row["last_used_at"] is None or row["last_used_at"] <= stale_before:
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? "
                "WHERE id = ? AND (last_used_at IS NULL OR last_used_at <= ?)",
                (now, row["id"], stale_before),
            )
        return dict(row)


def record_run(run_id: str, key_id: int, *, kind: str = "train", org_id: str | None = None) -> None:
    if kind != "train":
        raise ValueError("run kind must be 'train'")
    with _connect() as conn:
        conn.execute(
            "INSERT INTO runs (run_id, key_id, kind, created_at, org_id) VALUES (?, ?, ?, ?, ?)",
            (run_id, key_id, kind, time.time(), org_id or None),
        )


def delete_run(run_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))


def run_owner(run_id: str) -> int | None:
    with _connect() as conn:
        row = conn.execute("SELECT key_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return row["key_id"] if row else None


def runs_for_key(key_id: int) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT run_id, key_id, kind, created_at FROM runs WHERE key_id = ? ORDER BY created_at",
            (key_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# The internal/platform service key's row (see ensure_internal_key). Runs it owns were submitted
# by the platform -- the Agent Training worker acting for a training job -- not by a user key.
INTERNAL_KEY_PREFIX = "internal"


def run_submitted_by_user_key(run_id: str) -> bool:
    """Whether the run exists and its owner is not the internal/platform service key."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM runs r JOIN api_keys k ON k.id = r.key_id "
            "WHERE r.run_id = ? AND k.key_prefix != ?",
            (run_id, INTERNAL_KEY_PREFIX),
        ).fetchone()
    return row is not None


def user_runs_missing_org() -> list[str]:
    """User-submitted runs whose ``org_id`` has not been recorded yet (pre-column rows)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT r.run_id FROM runs r JOIN api_keys k ON k.id = r.key_id "
            "WHERE r.org_id IS NULL AND k.key_prefix != ?",
            (INTERNAL_KEY_PREFIX,),
        ).fetchall()
    return [row["run_id"] for row in rows]


def set_run_org(run_id: str, org_id: str) -> None:
    """Record a run's org once; ``""`` marks a run with no org so it is not re-read."""
    with _connect() as conn:
        conn.execute(
            "UPDATE runs SET org_id = ? WHERE run_id = ? AND org_id IS NULL", (org_id, run_id)
        )


def user_runs_for_org(org_id: str) -> list[dict]:
    """Runs any user key in ``org_id`` submitted, newest first (internal-key runs excluded)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT r.run_id, r.key_id, r.kind, r.created_at FROM runs r "
            "JOIN api_keys k ON k.id = r.key_id "
            "WHERE r.org_id = ? AND k.key_prefix != ? ORDER BY r.created_at DESC",
            (org_id, INTERNAL_KEY_PREFIX),
        ).fetchall()
    return [dict(r) for r in rows]


def all_runs() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT run_id, key_id, kind, created_at FROM runs").fetchall()
        return [dict(r) for r in rows]


def reserve_submission(
    key_id: int, submission_id: str, request_hash: str | None, run_id: str, *, cancelled=False
) -> dict:
    """Bind an owner-scoped logical submission to one run, durably before any launch."""
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO run_submissions "
            "(key_id, submission_id, request_hash, run_id, created_at, cancelled) VALUES (?, ?, ?, ?, ?, ?)",
            (key_id, submission_id, request_hash, run_id, time.time(), int(cancelled)),
        )
        if cancelled:
            conn.execute(
                "UPDATE run_submissions SET cancelled = 1 WHERE key_id = ? AND submission_id = ?",
                (key_id, submission_id),
            )
        row = conn.execute(
            "SELECT * FROM run_submissions WHERE key_id = ? AND submission_id = ?",
            (key_id, submission_id),
        ).fetchone()
    return dict(row)


def get_submission(key_id: int, submission_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM run_submissions WHERE key_id = ? AND submission_id = ?",
            (key_id, submission_id),
        ).fetchone()
    return dict(row) if row else None


def submission_for_run(run_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM run_submissions WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def accept_submission(run_id: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE run_submissions SET accepted = 1 WHERE run_id = ?", (run_id,))
