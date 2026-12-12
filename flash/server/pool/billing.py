"""Per-token billing for Flash Pool: drain worker usage into a durable outbox, settle, charge.

Three steps, each idempotent and safe to repeat after a crash at any point:

1. **Drain.** ``GET /v1/pool/usage?after=<cursor>`` on each worker. A page's events are priced and
   inserted with ``INSERT OR IGNORE`` keyed by ``(worker_id, event_id)``, and the worker's cursor
   advances in the same transaction, so a replayed page (lost cursor, retried drain, two leaders)
   records each event once.
2. **Settle.** Unsettled events of one session are sealed into a settlement of whole cents under
   the deterministic id ``pool-<session_id>-<n>``; the sub-cent remainder carries to the next one,
   and is rounded half-up once the session has been closed for a grace period. Sealing marks the
   events in the same transaction, so an event lands in exactly one settlement.
3. **Charge.** Each pending settlement is posted to the backend's existing training charge route
   (``/api/billing/training-usage/internal``), which is idempotent per org by ``runId``: a retried
   post after a lost response bills once. No new backend RPC or migration is needed.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

from flash.server.pool import store
from flash.server.pool.pricing import KINDS, PricingError, price_for, price_version
from flash.server.pool.worker_client import WorkerClient, WorkerError

_log = logging.getLogger("flash.server.pool.billing")

MAX_PAGES_PER_DRAIN = 50
CHARGE_PATH = "/api/billing/training-usage/internal"
CHARGE_METHOD = "pool"
CHARGE_PROVIDER = "flash-pool"
_CENT = Decimal("0.01")
MAX_BACKOFF_S = 3600.0


def _valid_event(event: object) -> dict | None:
    if not isinstance(event, dict):
        return None
    event_id, session_id = event.get("event_id"), event.get("session_id")
    tokens, kind = event.get("tokens"), event.get("kind")
    if not isinstance(event_id, (str, int)) or isinstance(event_id, bool) or str(event_id) == "":
        return None
    if not isinstance(session_id, str) or not session_id or kind not in KINDS:
        return None
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        return None
    at = event.get("at")
    if isinstance(at, str):
        from datetime import datetime

        try:
            at = datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
        except ValueError:
            at = None
    at = float(at) if isinstance(at, (int, float)) and not isinstance(at, bool) else None
    return {**event, "event_id": str(event_id), "at": at}


def ingest(worker: dict, events: list, next_cursor: str | None) -> int:
    """Price and record one usage page and advance the worker's cursor, atomically.

    Returns how many events were new. The session row, not the worker's report, decides the org
    and model billed, so a worker cannot bill one org's tokens to another.
    """
    prices: dict[str, tuple] = {}
    inserted = 0
    now = time.time()
    with store.transaction() as conn:
        for raw in events:
            event = _valid_event(raw)
            if event is None:
                _log.warning("skipping malformed pool usage event from %s", worker["worker_id"])
                continue
            session = conn.execute(
                "SELECT org_id, base_model FROM pool_sessions WHERE session_id = ?",
                (event["session_id"],),
            ).fetchone()
            org = session["org_id"] if session else str(event.get("org_id") or "")
            model = session["base_model"] if session else worker["base_model"]
            if not org:
                _log.warning("pool usage event %s has no org; skipped", event["event_id"])
                continue
            if session and event.get("org_id") and event["org_id"] != org:
                _log.warning("pool usage event %s org differs from its session", event["event_id"])
            if model not in prices:
                price = price_for(model)
                prices[model] = (price, price_version(price))
            price, version = prices[model]
            cost = price.cost_usd(event["kind"], event["tokens"])
            cursor = conn.execute(
                "INSERT OR IGNORE INTO pool_usage_events (worker_id, event_id, session_id, org_id,"
                " base_model, kind, tokens, at, cost_usd, price_version, ingested_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    worker["worker_id"],
                    event["event_id"],
                    event["session_id"],
                    org,
                    model,
                    event["kind"],
                    event["tokens"],
                    event["at"],
                    str(cost),
                    version,
                    now,
                ),
            )
            inserted += cursor.rowcount
            if cursor.rowcount:
                conn.execute(
                    "UPDATE pool_sessions SET last_activity_at = MAX(last_activity_at, ?)"
                    " WHERE session_id = ?",
                    (min(event["at"] or now, now), event["session_id"]),
                )
        if next_cursor is not None:
            conn.execute(
                "UPDATE pool_workers SET usage_cursor = ? WHERE worker_id = ?",
                (str(next_cursor), worker["worker_id"]),
            )
    return inserted


def drain_worker(worker: dict, client: WorkerClient | None = None) -> int:
    """Drain every available usage page of one worker; returns the number of new events."""
    client = client or WorkerClient.for_row(worker)
    cursor = worker.get("usage_cursor")
    total = 0
    for _ in range(MAX_PAGES_PER_DRAIN):
        page = client.usage(cursor)
        events = page.get("events")
        events = events if isinstance(events, list) else []
        next_cursor = page.get("next_cursor")
        next_cursor = str(next_cursor) if next_cursor not in (None, "") else None
        try:
            total += ingest(worker, events, next_cursor)
        except PricingError:
            _log.exception("cannot price usage of pool worker %s", worker["worker_id"])
            raise
        if not events or next_cursor is None or next_cursor == cursor:
            break
        cursor = next_cursor
    return total


def _decimal_text(value: Decimal) -> str:
    """Canonical text for a stored amount; every zero is exactly ``"0"``."""
    return "0" if value == 0 else str(value)


def _session_totals(conn, session_id: str):
    events = conn.execute(
        "SELECT worker_id, event_id, kind, tokens, cost_usd, price_version FROM pool_usage_events"
        " WHERE settlement_id IS NULL AND session_id = ?",
        (session_id,),
    ).fetchall()
    tokens: dict[str, int] = defaultdict(int)
    cost = Decimal(0)
    versions = set()
    for event in events:
        tokens[event["kind"]] += int(event["tokens"])
        cost += Decimal(event["cost_usd"])
        versions.add(event["price_version"])
    return events, dict(tokens), cost, sorted(versions)


def _seal_session(conn, session: dict, *, final: bool, now: float) -> str | None:
    session_id = session["session_id"]
    events, tokens, cost, versions = _session_totals(conn, session_id)
    billing = conn.execute(
        "SELECT carry_usd, next_seq FROM pool_session_billing WHERE session_id = ?", (session_id,)
    ).fetchone()
    carry_in = Decimal(billing["carry_usd"]) if billing else Decimal(0)
    seq = int(billing["next_seq"]) if billing else 0
    total = carry_in + cost
    rounding = ROUND_HALF_UP if final else ROUND_FLOOR
    dollars = max(Decimal(0), total.quantize(_CENT, rounding=rounding))
    if not events and (not final or dollars == 0):
        return None  # nothing new, and no remainder that rounds to a cent
    if dollars <= 0 and not final:
        return None  # under a cent so far: the events stay unsettled and accumulate
    settlement_id = f"pool-{session_id}-{seq}"
    # The rounding adjustment always carries (negative after rounding up), so usage that arrives
    # after a final settlement nets against it and late batches never round up twice.
    carry_out = total - dollars
    detail = {
        "sessionId": session_id,
        "tokens": tokens,
        "costUsd": str(cost),
        "carryInUsd": str(carry_in),
        "carryOutUsd": _decimal_text(carry_out),
        "priceVersions": versions,
        "events": len(events),
        "final": final,
    }
    conn.execute(
        "INSERT INTO pool_settlements (settlement_id, session_id, org_id, base_model,"
        " amount_cents, detail_json, state, created_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)",
        (
            settlement_id,
            session_id,
            session["org_id"],
            session["base_model"],
            int(dollars / _CENT),
            json.dumps(detail, sort_keys=True),
            now,
        ),
    )
    conn.executemany(
        "UPDATE pool_usage_events SET settlement_id = ? WHERE worker_id = ? AND event_id = ?",
        [(settlement_id, e["worker_id"], e["event_id"]) for e in events],
    )
    conn.execute(
        "INSERT INTO pool_session_billing (session_id, carry_usd, next_seq) VALUES (?, ?, ?)"
        " ON CONFLICT(session_id) DO UPDATE SET carry_usd = excluded.carry_usd,"
        " next_seq = excluded.next_seq",
        (session_id, _decimal_text(carry_out), seq + 1),
    )
    return settlement_id


def _settle_candidates(conn) -> list[dict]:
    """Sessions with unsettled usage or a carried remainder.

    A session the registry does not know (its row lost, or usage reported for a session this plane
    never opened) still bills: it settles from its own events' org and model, as already closed.
    """
    candidates = [
        dict(row)
        for row in conn.execute(
            "SELECT s.* FROM pool_sessions s WHERE s.session_id IN ("
            " SELECT session_id FROM pool_usage_events WHERE settlement_id IS NULL"
            " UNION SELECT session_id FROM pool_session_billing WHERE carry_usd != '0')"
        ).fetchall()
    ]
    known = {row["session_id"] for row in candidates}
    for row in conn.execute(
        "SELECT session_id, org_id, base_model, MAX(ingested_at) AS last_at"
        " FROM pool_usage_events WHERE settlement_id IS NULL GROUP BY session_id, org_id, base_model"
    ).fetchall():
        if row["session_id"] not in known:
            known.add(row["session_id"])
            candidates.append(
                {
                    "session_id": row["session_id"],
                    "org_id": row["org_id"],
                    "base_model": row["base_model"],
                    "state": "closed",
                    "closed_at": row["last_at"],
                }
            )
    return candidates


def settle(*, final_grace_s: float, now: float | None = None) -> list[str]:
    """Seal every session's unsettled usage into whole-cent settlements; returns the new ids."""
    now = time.time() if now is None else now
    sealed = []
    with store.transaction() as conn:
        for session in _settle_candidates(conn):
            closed_at = session["closed_at"] if session["closed_at"] is not None else now
            final = session["state"] in ("closed", "failed") and closed_at <= now - final_grace_s
            settlement_id = _seal_session(conn, session, final=final, now=now)
            if settlement_id:
                sealed.append(settlement_id)
    return sealed


def _charge_body(settlement: dict) -> dict:
    detail = json.loads(settlement["detail_json"])
    return {
        "orgId": settlement["org_id"],
        "runId": settlement["settlement_id"],
        "costCents": int(settlement["amount_cents"]),
        "gpu": None,
        "provider": CHARGE_PROVIDER,
        "method": CHARGE_METHOD,
        "model": settlement["base_model"],
        "estimate": {"costBasis": "tokens", "costSource": "flash-pool usage", **detail},
    }


def _default_post(body: dict) -> dict:
    from flash.server.billing.charges import _post_billing
    from flash.server.platform.internal_client import internal_key

    key = internal_key()
    if key is None:
        raise RuntimeError("billing disabled")
    return _post_billing(token=key, path=CHARGE_PATH, body=body)


def billing_enabled() -> bool:
    from flash.server.platform.internal_client import internal_key

    return internal_key() is not None


def deliver(
    *,
    post: Callable[[dict], dict] | None = None,
    on_unpaid: Callable[[str], object] | None = None,
    now: float | None = None,
    limit: int = 100,
) -> dict[str, int]:
    """Post due settlements; ``on_unpaid(org_id)`` runs when the org cannot pay (HTTP 402)."""
    from flash.server.billing.charges import BillingError

    now = time.time() if now is None else now
    post = post or _default_post
    counts = {"charged": 0, "retry": 0, "rejected": 0}
    due = store.rows(
        "SELECT * FROM pool_settlements WHERE state = 'pending' AND next_attempt_at <= ?"
        " ORDER BY created_at LIMIT ?",
        (now, limit),
    )
    for settlement in due:
        sid, attempts = settlement["settlement_id"], int(settlement["attempts"]) + 1
        if int(settlement["amount_cents"]) == 0:
            store.execute(
                "UPDATE pool_settlements SET state = 'charged', charged_at = ? WHERE settlement_id = ?",
                (now, sid),
            )
            counts["charged"] += 1
            continue
        try:
            post(_charge_body(settlement))
        except BillingError as exc:
            permanent = exc.status_code in (400, 401, 403, 404, 422)
            store.execute(
                "UPDATE pool_settlements SET state = ?, attempts = ?, last_error = ?,"
                " next_attempt_at = ? WHERE settlement_id = ?",
                (
                    "rejected" if permanent else "pending",
                    attempts,
                    f"{exc.status_code}: {exc.detail}"[:500],
                    now + min(MAX_BACKOFF_S, 30.0 * 2 ** min(attempts, 7)),
                    sid,
                ),
            )
            counts["rejected" if permanent else "retry"] += 1
            if exc.status_code == 402 and on_unpaid is not None:
                on_unpaid(settlement["org_id"])
            continue
        store.execute(
            "UPDATE pool_settlements SET state = 'charged', attempts = ?, charged_at = ?,"
            " last_error = NULL WHERE settlement_id = ?",
            (attempts, now, sid),
        )
        counts["charged"] += 1
    return counts


def drain_all(workers: list[dict]) -> int:
    """Drain every reachable worker; one unreachable worker never blocks the others."""
    total = 0
    for worker in workers:
        if not worker.get("url"):
            continue
        try:
            total += drain_worker(worker)
        except (WorkerError, PricingError):
            _log.warning("pool usage drain failed for %s", worker["worker_id"], exc_info=True)
    return total
