from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from flash.core.checkpoint_ref import format_checkpoint_ref, parse_checkpoint_ref
from flash.serving.src.io.schemas import AdapterRecord, PersistedAdapterRecord
from flash.serving.src.store.persisted_columns import PERSISTED_COLUMNS
from flash.serving.src.store.settings import ADAPTER_TABLE, Settings
from flash.serving.src.store.supabase_rest import (
    postgrest_error,
    raise_for_supabase,
    supabase_headers,
    supabase_table_url,
)

FOREIGN_KEY_VIOLATION = "23503"
UNIQUE_VIOLATION = "23505"


class PersistenceConflict(RuntimeError):
    """the checkpoint binding already exists with different immutable facts."""


class PersistenceReferenceError(RuntimeError):
    """a referenced row does not exist."""


class PersistenceRecordError(RuntimeError):
    pass


_ADAPTER_PAGE = 1000
_PERSISTED_ROW_FIELDS = frozenset(PERSISTED_COLUMNS.split(","))


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def load_adapters(settings: Settings) -> list[AdapterRecord]:
    if not settings.has_supabase:
        return []
    return _list_adapters(
        settings,
        {"status": "eq.ready", "order": "org_id.asc,checkpoint_id.asc"},
        "load hosted checkpoints",
        skip_invalid=True,
    )


def load_checkpoint_bindings(settings: Settings) -> list[AdapterRecord]:
    """Read every durable binding for artifact protection, regardless of deployment state.

    Unlike routing reloads, cleanup must reject unavailable or malformed storage instead of
    silently omitting a checkpoint whose source files are still needed.
    """
    if not settings.has_supabase:
        raise PersistenceRecordError("checkpoint binding storage is not configured")
    return _list_adapters(
        settings,
        {"order": "org_id.asc,checkpoint_id.asc"},
        "load checkpoint artifact protections",
    )


def _list_adapters(
    settings: Settings,
    filters: dict[str, str],
    operation: str,
    *,
    skip_invalid: bool = False,
) -> list[AdapterRecord]:
    params = {"select": PERSISTED_COLUMNS, "limit": str(_ADAPTER_PAGE), **filters}
    records: list[AdapterRecord] = []
    offset = 0
    with httpx.Client(timeout=30.0) as client:
        while True:
            page_params = {**params, "offset": str(offset)}
            response = client.get(
                supabase_table_url(settings, ADAPTER_TABLE),
                params=page_params,
                headers=supabase_headers(settings, "flash"),
            )
            raise_for_supabase(response, operation)
            rows = response.json()
            if not isinstance(rows, list):
                raise PersistenceRecordError(f"Supabase {operation} response must be a list")
            records.extend(_records_from_response(response, operation, skip_invalid=skip_invalid))
            if len(rows) < _ADAPTER_PAGE:
                return records
            offset += len(rows)


# One keep-alive client shared by every request-path lookup. httpx.Client is thread-safe, and the
# request path calls get_adapter from worker threads (asyncio.to_thread), so a per-call client
# paid a fresh TCP+TLS handshake to Supabase on every checkpoint request.
_SHARED_CLIENT: httpx.Client | None = None
_SHARED_CLIENT_LOCK = threading.Lock()

# Short positive cache for the request-path checkpoint read. Only ready rows are cached, so a
# deploy/redeploy is never hidden; an undeploy committed by another container is visible after at
# most READY_CACHE_SECONDS, and one committed through this process invalidates immediately.
READY_CACHE_SECONDS = 2.0
_ready_cache: dict[tuple[str, str], tuple[float, AdapterRecord]] = {}
_ready_cache_generation = 0
_ready_cache_lock = threading.Lock()


def _shared_client() -> httpx.Client:
    global _SHARED_CLIENT
    client = _SHARED_CLIENT
    if client is None:
        with _SHARED_CLIENT_LOCK:
            client = _SHARED_CLIENT
            if client is None:
                client = httpx.Client(
                    timeout=30.0,
                    limits=httpx.Limits(
                        max_connections=64, max_keepalive_connections=32, keepalive_expiry=60.0
                    ),
                )
                _SHARED_CLIENT = client
    return client


def reset_shared_client() -> None:
    """Drop the shared client and the ready cache (tests and settings changes)."""
    global _SHARED_CLIENT
    with _SHARED_CLIENT_LOCK:
        client, _SHARED_CLIENT = _SHARED_CLIENT, None
    if client is not None and hasattr(client, "close"):
        client.close()
    invalidate_ready_cache()


def invalidate_ready_cache(org_id: str | None = None, checkpoint_id: str | None = None) -> None:
    """Forget cached ready rows; any lookup already in flight will not repopulate the cache."""
    global _ready_cache_generation
    with _ready_cache_lock:
        _ready_cache_generation += 1
        if org_id is None or checkpoint_id is None:
            _ready_cache.clear()
        else:
            _ready_cache.pop((org_id, checkpoint_id), None)


def get_adapter(org_id: str, checkpoint_id: str, settings: Settings) -> AdapterRecord | None:
    """Authoritative uncached read of one checkpoint row (control-plane paths)."""
    if not settings.has_supabase:
        return None
    response = _shared_client().get(
        supabase_table_url(settings, ADAPTER_TABLE),
        params={
            "select": PERSISTED_COLUMNS,
            "org_id": f"eq.{org_id}",
            "checkpoint_id": f"eq.{checkpoint_id}",
            "limit": "1",
        },
        headers=supabase_headers(settings, "flash"),
    )
    raise_for_supabase(response, "read hosted checkpoint")
    records = _records_from_response(response, "read hosted checkpoint")
    return records[0] if records else None


def get_adapter_for_request(
    org_id: str, checkpoint_id: str, settings: Settings
) -> AdapterRecord | None:
    """Request-path read: get_adapter behind a READY_CACHE_SECONDS positive cache of ready rows."""
    key = (org_id, checkpoint_id)
    now = time.monotonic()
    with _ready_cache_lock:
        hit = _ready_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        generation = _ready_cache_generation
    record = get_adapter(org_id, checkpoint_id, settings)
    with _ready_cache_lock:
        if record is not None and record.status == "ready":
            if generation == _ready_cache_generation:
                _ready_cache[key] = (now + READY_CACHE_SECONDS, record)
        else:
            _ready_cache.pop(key, None)
    return record


def insert_adapter(record: AdapterRecord, settings: Settings) -> AdapterRecord:
    now = utc_now_iso()
    if not settings.has_supabase:
        return PersistedAdapterRecord.model_validate(
            {
                **record.model_dump(mode="json"),
                "org_id": record.org_id,
                "created_at": record.created_at or now,
                "updated_at": record.updated_at or now,
                "deployment_generation": record.deployment_generation,
                "run_id": record.run_id,
                "checkpoint_step": record.checkpoint_step,
                "artifact_revision": record.artifact_revision,
                "artifact_digest": record.artifact_digest,
                "artifact_fingerprint": record.artifact_fingerprint,
                "lora_rank": record.lora_rank,
            }
        )
    payload = _bind_payload(record)
    invalidate_ready_cache(record.org_id, record.model_id)
    url = f"{str(settings.supabase_url).rstrip('/')}/rest/v1/rpc/bind_hosted_checkpoint"
    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            url,
            # The binding RPC lives in public; its implementation writes flash's tables.
            headers=supabase_headers(settings, "public"),
            json=payload,
        )
    if response.status_code == 409:
        code, detail = postgrest_error(response)
        if code == FOREIGN_KEY_VIOLATION:
            raise PersistenceReferenceError(detail or "hosted checkpoint references a missing row")
        if code == UNIQUE_VIOLATION:
            raise PersistenceConflict(detail or "immutable checkpoint binding conflict")
    raise_for_supabase(response, "bind hosted checkpoint")
    records = _records_from_response(response, "bind hosted checkpoint")
    if len(records) != 1:
        raise PersistenceRecordError("bind hosted checkpoint must return exactly one row")
    return records[0]


def replace_adapter_cas(
    record: AdapterRecord,
    *,
    expected_updated_at: str,
    settings: Settings,
) -> AdapterRecord | None:
    now = utc_now_iso()
    if not settings.has_supabase:
        return PersistedAdapterRecord.model_validate(
            {
                **record.model_dump(mode="json"),
                "org_id": record.org_id,
                "updated_at": now,
                "deployment_generation": record.deployment_generation,
                "run_id": record.run_id,
                "checkpoint_step": record.checkpoint_step,
                "artifact_revision": record.artifact_revision,
                "artifact_digest": record.artifact_digest,
                "artifact_fingerprint": record.artifact_fingerprint,
                "lora_rank": record.lora_rank,
            }
        )
    # Invalidate before and after the write: a lookup racing the CAS must not keep a ready row.
    invalidate_ready_cache(record.org_id, record.model_id)
    with httpx.Client(timeout=30.0) as client:
        response = client.patch(
            supabase_table_url(settings, ADAPTER_TABLE),
            params={
                "select": PERSISTED_COLUMNS,
                "org_id": f"eq.{record.org_id}",
                "checkpoint_id": f"eq.{record.model_id}",
                "updated_at": f"eq.{expected_updated_at}",
            },
            headers={**supabase_headers(settings, "flash"), "Prefer": "return=representation"},
            json={
                "status": record.status,
                "url": record.url,
                "deployment_generation": record.deployment_generation,
            },
        )
    invalidate_ready_cache(record.org_id, record.model_id)
    raise_for_supabase(response, "conditionally update hosted checkpoint lifecycle")
    records = _records_from_response(response, "conditionally update hosted checkpoint lifecycle")
    if len(records) > 1:
        raise PersistenceRecordError("conditional checkpoint update returned more than one row")
    return records[0] if records else None


def _bind_payload(record: AdapterRecord) -> dict[str, Any]:
    if record.org_id is None or record.run_id is None:
        raise PersistenceRecordError("checkpoint registration requires org_id and run_id")
    return {
        "p_org_id": record.org_id,
        "p_run_id": record.run_id,
        "p_checkpoint_id": record.model_id,
        "p_source_repo_type": record.repo_type,
        "p_source_repository": record.repo_id,
        "p_source_revision": record.artifact_revision,
        "p_source_subfolder": record.subfolder,
        "p_artifact_digest": record.artifact_digest,
        "p_artifact_fingerprint": record.artifact_fingerprint,
        "p_base_model": record.base_model,
        "p_lora_config": {"rank": record.lora_rank},
        "p_serving_defaults": {
            "thinking": record.thinking,
            "structured_outputs": record.structured_outputs,
        },
    }


def _records_from_response(
    response: httpx.Response,
    operation: str,
    *,
    skip_invalid: bool = False,
) -> list[AdapterRecord]:
    rows = response.json()
    if not isinstance(rows, list):
        raise PersistenceRecordError(f"Supabase {operation} response must be a list")
    records: list[AdapterRecord] = []
    for row in rows:
        try:
            records.append(PersistedAdapterRecord.model_validate(_row_to_adapter(row)))
        except (RuntimeError, ValueError) as exc:
            if skip_invalid:
                continue
            raise PersistenceRecordError(
                f"Supabase {operation} returned an invalid checkpoint row"
            ) from exc
    return records


def _required_row_value(row: dict[str, Any], key: str) -> Any:
    if key not in row or row[key] is None:
        checkpoint_id = row.get("checkpoint_id") or "<unknown>"
        raise RuntimeError(f"Supabase checkpoint row {checkpoint_id!r} must include {key}")
    return row[key]


def _row_to_adapter(row: Any) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise RuntimeError("Supabase checkpoint row must be an object")
    extra_fields = set(row) - _PERSISTED_ROW_FIELDS
    if extra_fields:
        extras = ", ".join(sorted(extra_fields))
        raise RuntimeError(f"Supabase checkpoint row has unsupported fields: {extras}")
    run_id = _required_row_value(row, "run_id")
    checkpoint_id = _required_row_value(row, "checkpoint_id")
    parsed = parse_checkpoint_ref(checkpoint_id)
    if parsed is None or parsed[0] != run_id:
        raise RuntimeError("Supabase checkpoint row has inconsistent checkpoint identity")
    if row.get("checkpoint") != ("final" if parsed[1] is None else f"step-{parsed[1]}"):
        raise RuntimeError("Supabase checkpoint row has inconsistent checkpoint selector")
    lora_config = _required_row_value(row, "lora_config")
    defaults = _required_row_value(row, "serving_defaults")
    if not isinstance(lora_config, dict) or not isinstance(defaults, dict):
        raise RuntimeError("Supabase checkpoint row config fields must be objects")
    return {
        "model_id": checkpoint_id,
        "repo_id": _required_row_value(row, "source_repository"),
        "org_id": _required_row_value(row, "org_id"),
        "url": row.get("url"),
        "base_model": _required_row_value(row, "base_model"),
        "subfolder": row.get("source_subfolder"),
        "repo_type": _required_row_value(row, "source_repo_type"),
        "checkpoint": format_checkpoint_ref(run_id, parsed[1]),
        "private": True,
        "thinking": defaults.get("thinking"),
        "structured_outputs": defaults.get("structured_outputs"),
        "status": _required_row_value(row, "status"),
        "created_at": row.get("created_at"),
        "updated_at": _required_row_value(row, "updated_at"),
        "deployment_generation": row.get("deployment_generation"),
        "run_id": run_id,
        "checkpoint_step": parsed[1],
        "artifact_revision": _required_row_value(row, "source_revision"),
        "artifact_digest": _required_row_value(row, "artifact_digest"),
        "artifact_fingerprint": _required_row_value(row, "artifact_fingerprint"),
        "lora_rank": lora_config.get("rank"),
    }
