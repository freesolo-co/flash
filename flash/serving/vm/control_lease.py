"""Which serving-host process controls the fleet while two of them overlap during a deploy.

A deploy starts the new router beside the old one and lets the old one drain its in-flight requests
(``deploy/vm-serving/deploy.sh``). Both processes open the same SQLite file, but only one may run
the fleet controller: launches, scaling, reaping, lease heartbeats, the shared-capacity state, the
reserved-H100 cycle and the DeepSeek pool floor. Two controllers would launch duplicate workers and
overwrite each other's lease records. This row says which process that is.

The holder renews it every few seconds and deletes it when it starts draining, so the new process
takes over at once; a crashed holder's row expires after ``TTL_SECONDS``.
"""

import sqlite3
import time
import uuid

# How long a process that stopped taking requests may finish the ones it has (uvicorn's graceful
# shutdown in ``server.py``; deploy.sh and docker-compose.yml allow it). It covers a Modal cold
# start plus a long generation or stream.
DRAIN_SECONDS = 900
TTL_SECONDS = 30
RENEW_SECONDS = 5
POLL_SECONDS = 1
_KEY = "fleet-controller"


class ControlLease:
    def __init__(self, connection, *, holder=None, clock=time.time, ttl=TTL_SECONDS):
        self._db, self._clock, self._ttl = connection, clock, ttl
        self.holder = holder or uuid.uuid4().hex
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS control_lease "
                "(key TEXT PRIMARY KEY, holder TEXT NOT NULL, expires REAL NOT NULL)"
            )

    def acquire(self):
        """Take or renew the lease: True if held, False while another live process holds it, None
        when the file was busy (unknown; ask again).

        One statement, so two processes racing for an expired row cannot both win.
        """
        now = self._clock()
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO control_lease (key, holder, expires) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET holder = excluded.holder, "
                    "expires = excluded.expires "
                    "WHERE control_lease.holder = excluded.holder OR control_lease.expires < ?",
                    (_KEY, self.holder, now + self._ttl, now),
                )
            row = self._db.execute(
                "SELECT holder FROM control_lease WHERE key = ?", (_KEY,)
            ).fetchone()
        except sqlite3.OperationalError:  # the other process held the write lock too long
            return None
        return row is not None and row[0] == self.holder

    def release(self):
        """Hand control over now (the next process need not wait for the row to expire)."""
        try:
            with self._db:
                self._db.execute(
                    "DELETE FROM control_lease WHERE key = ? AND holder = ?", (_KEY, self.holder)
                )
        except sqlite3.OperationalError:
            pass  # it expires within TTL_SECONDS
