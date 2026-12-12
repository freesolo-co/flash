"""Durable per-token usage events, drained by the control plane with a cursor.

Events live in SQLite on the worker's local disk. ``event_id`` is deterministic
(``<request_id>:<kind>``), so recording the same request twice is a no-op and a control plane
that re-reads a page after a lost response bills nothing twice. The cursor is SQLite's
monotonically increasing rowid.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

KINDS = ("train", "prefill", "cached_prefill", "sample")
USAGE_FIELDS = {
    "train": "train_tokens",
    "prefill": "prefill_tokens",
    "cached_prefill": "cached_prefill_tokens",
    "sample": "sample_tokens",
}
PAGE_LIMIT = 1000


def empty_usage():
    return dict.fromkeys(USAGE_FIELDS.values(), 0)


class UsageLedger:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS usage ("
            " cursor INTEGER PRIMARY KEY AUTOINCREMENT,"
            " event_id TEXT NOT NULL UNIQUE,"
            " session_id TEXT NOT NULL,"
            " org_id TEXT NOT NULL,"
            " kind TEXT NOT NULL,"
            " tokens INTEGER NOT NULL,"
            " at REAL NOT NULL)"
        )

    def record(self, request_id, session_id, org_id, usage):
        """Insert one event per nonzero kind of a request's usage, atomically."""
        rows = [
            (f"{request_id}:{kind}", session_id, org_id, kind, int(usage[field]), time.time())
            for kind, field in USAGE_FIELDS.items()
            if usage.get(field)
        ]
        if not rows:
            return
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._db.executemany(
                    "INSERT OR IGNORE INTO usage (event_id, session_id, org_id, kind, tokens, at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def page(self, after=0, limit=PAGE_LIMIT):
        with self._lock:
            rows = self._db.execute(
                "SELECT cursor, event_id, session_id, org_id, kind, tokens, at FROM usage"
                " WHERE cursor > ? ORDER BY cursor LIMIT ?",
                (int(after), int(limit)),
            ).fetchall()
        events = [
            {
                "event_id": event_id,
                "session_id": session_id,
                "org_id": org_id,
                "kind": kind,
                "tokens": tokens,
                "at": at,
            }
            for _, event_id, session_id, org_id, kind, tokens, at in rows
        ]
        return {"events": events, "next_cursor": rows[-1][0] if rows else int(after)}

    def close(self):
        with self._lock:
            self._db.close()
