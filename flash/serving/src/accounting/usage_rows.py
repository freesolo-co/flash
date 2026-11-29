"""Pure validation of the outbox rows and RPC results the durable usage drainer reads."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

TRAINING_AGENT_TRAFFIC_SOURCE = "training_agent"


class UsageOutboxError(RuntimeError):
    """Sanitized durable accounting failure safe to expose by class only."""


def settles_at_zero(row: Mapping[str, Any]) -> bool:
    """The training agent's own traffic: settled at $0 in one batched RPC, not per row.

    The database decides for itself (settle_nonbilling_serving_usage_batch only settles rows that
    acknowledge_serving_usage_delivered would treat as non-billing), so this only routes a row.
    Anything it misroutes stays leased and goes through the per-row backend path. The principal is
    validated exactly as the per-row path does, so a malformed row still fails the same way.
    """
    if row.get("traffic_source") != TRAINING_AGENT_TRAFFIC_SOURCE:
        return False
    settlement_principal(row)
    return True


def generation_capture_result(data: Any) -> dict[str, Any]:
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        raise UsageOutboxError("generation_capture_invalid")
    state = data.get("state")
    heartbeat_seconds = data.get("heartbeat_seconds")
    lease_seconds = data.get("lease_seconds")
    if state not in {"in_progress", "pending", "quarantined"}:
        raise UsageOutboxError("generation_capture_invalid")
    if (
        not isinstance(heartbeat_seconds, int)
        or isinstance(heartbeat_seconds, bool)
        or heartbeat_seconds <= 0
        or not isinstance(lease_seconds, int)
        or isinstance(lease_seconds, bool)
        or lease_seconds <= heartbeat_seconds
    ):
        raise UsageOutboxError("generation_lease_timing_invalid")
    return {
        "state": state,
        "heartbeat_seconds": heartbeat_seconds,
        "lease_seconds": lease_seconds,
    }


def settlement_principal(row: Mapping[str, Any]) -> dict[str, Any]:
    kind = row.get("traffic_principal_kind")
    org_id = row.get("org_id")
    if not isinstance(org_id, str) or not org_id.strip():
        raise UsageOutboxError("usage_principal_invalid")
    if kind == "freesolo_org":
        return {"kind": "freesolo_org", "orgId": org_id}
    if kind == "trusted_internal" and row.get("billing_attribution_explicit") is True:
        return {
            "kind": "trusted_internal",
            "orgId": org_id,
            "billingAttributionExplicit": True,
        }
    raise UsageOutboxError("usage_principal_invalid")


def parse_datetime(value: Any) -> datetime:
    if not isinstance(value, str):
        raise UsageOutboxError("usage_snapshot_timestamp_invalid")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise UsageOutboxError("usage_snapshot_timestamp_invalid") from exc
    if parsed.tzinfo is None:
        raise UsageOutboxError("usage_snapshot_timestamp_invalid")
    return parsed
