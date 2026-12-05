"""Durable key/value tables for the Azure serving host (one SQLite file per environment).

Replaces the Modal Dicts behind the Lambda lease ledger and the shared-capacity state with the
same ``get``/``put``/``delete``/``items`` surface ``Fleet`` and ``SharedCapacity`` use. One
process owns the file; every call is a short local transaction, run inline on the event loop.
"""

import json
import os
import sqlite3
import stat


class SqliteLedger:
    def __init__(self, connection, table):
        if not table.isidentifier():
            raise ValueError("ledger table must be an identifier")
        self._db, self._table = connection, table
        with self._db:
            self._db.execute(
                f"CREATE TABLE IF NOT EXISTS {table} (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    async def get(self, key):
        row = self._db.execute(f"SELECT value FROM {self._table} WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    async def put(self, key, value):
        with self._db:
            self._db.execute(
                f"INSERT INTO {self._table} (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, allow_nan=False)),
            )

    async def delete(self, key):
        with self._db:
            self._db.execute(f"DELETE FROM {self._table} WHERE key = ?", (key,))

    async def items(self):
        # Snapshot first: callers write to the same table while iterating.
        rows = self._db.execute(f"SELECT key, value FROM {self._table}").fetchall()
        for key, value in rows:
            yield key, json.loads(value)


def open_database(path):
    """Open (creating, owner-only) the host's SQLite file. It holds worker bearer tokens."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    if stat.S_IMODE(os.stat(path).st_mode) & 0o077:
        os.chmod(path, 0o600)
    connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    # NORMAL is crash-safe under WAL (only the last commits can roll back on power loss) and
    # avoids an fsync per request for the shared-capacity demand stamps.
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.isolation_level = "DEFERRED"
    return connection
