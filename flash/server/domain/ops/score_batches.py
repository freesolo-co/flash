"""Score batches: run many chat requests against one model on Lambda and return them together.

A caller submits every request at once (``POST /v1/score-batches``) and polls one batch id. The
batch runs on Lambda, the only GPU pool hosted Qwen serves on. Lambda does not always have
capacity, so the batch first sends one probe request and keeps resending it until Lambda serves it
(the router itself waits up to an hour for a Lambda worker per attempt). Only then does it fan out the rest. Results are returned
only when every request has finished, all at once.

Batches are durable. The row lives in the control-plane SQLite store and the requests and results
live under ``data_dir()/score_batches/<id>/``. Only the control-plane lease holder runs batches
(``ScoreBatchRunner``, started from the leader work). A runner heartbeats the batches it owns; a
batch whose owner stopped heartbeating (a restarted or demoted plane) is claimed again and resumes
with only the requests that have no recorded result.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import json
import logging
import os
import random
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from flash._internal.paths import data_dir
from flash.server.platform import db

logger = logging.getLogger(__name__)

MAX_REQUESTS = 20_000
DEFAULT_CONCURRENCY = 32
MAX_CONCURRENCY = 64
MIN_DEADLINE_SECONDS = 60
MAX_DEADLINE_SECONDS = 24 * 60 * 60
# One generation may wait inside serving for a Lambda worker (the router's own bound), plus slack.
REQUEST_TIMEOUT_SECONDS = 2 * 60 * 60 + 60
# How long a batch keeps waiting for Lambda capacity before it fails its remaining requests.
CAPACITY_WAIT_ENV = "FLASH_SCORE_BATCH_CAPACITY_WAIT_SECONDS"
DEFAULT_CAPACITY_WAIT_SECONDS = 24 * 60 * 60
PROBE_RETRY_SECONDS = 60
# After capacity is confirmed, a request makes at most this many attempts on retryable failures.
ITEM_ATTEMPTS = 6
ITEM_BACKOFF_SECONDS = 5
ITEM_MAX_BACKOFF_SECONDS = 60
# Generation slots in flight across every batch on this plane.
MAX_INFLIGHT_ENV = "FLASH_SCORE_BATCH_MAX_INFLIGHT"
# 5 reserved 9B-Base H100s (reserved.SLOT_COUNT) x 48 sequences, under each engine's 64-sequence
# limit; a test keeps it in step with the fleet. At 32 per worker the 8-H100 fleet already logged
# engine timeouts under 16k-token generations, so do not raise the per-worker share. 27B has no
# reserved slot (it is served by its on-demand pool), so it adds nothing here. The budget counts
# slots: a long request holds one, a short one (see SHORT_MAX_TOKENS) 1/SHORT_ITEMS_PER_SLOT of
# one, so logprob scoring (max_tokens=1) runs many more requests at once without adding
# long-generation load.
DEFAULT_MAX_INFLIGHT = 240
# A request is "short" when it asks for at most this many tokens per choice (max_tokens or
# max_completion_tokens, times n) and its messages are under SHORT_MAX_PROMPT_CHARS when
# serialized, so its prefill is small too. A request without a token limit is long.
SHORT_MAX_TOKENS = 16
SHORT_MAX_PROMPT_CHARS = 32_000
# Short requests that share one slot, both in the plane-wide budget and in a batch's
# `concurrency` (which counts slots).
SHORT_ITEMS_PER_SLOT = 8
# Threads (requests in flight) one batch may use at most; a batch of short requests uses up to
# concurrency * SHORT_ITEMS_PER_SLOT of them, a batch of long ones `concurrency`.
MAX_BATCH_THREADS = 256
# Chunked sending (off by default): short requests go to serving's /chat/completions/batch route
# in chunks of up to CHUNK_SIZE, one call per chunk, instead of one call each. Serving resolves
# auth and the model once per chunk and runs the chunk's items concurrently so the engine batches
# them; each item is still admitted, billed and reported on its own. A serving release without the
# route makes the batch fall back to one request per call.
CHUNKED_ENV = "FLASH_SCORE_BATCH_CHUNKED"
CHUNK_SIZE_ENV = "FLASH_SCORE_BATCH_CHUNK_SIZE"
DEFAULT_CHUNK_SIZE = 128
MAX_CHUNK_SIZE = 256
# Batches this plane runs at once; the rest wait queued. Every running batch still shares the
# MAX_INFLIGHT generation budget above, so raising this lets small batches start without adding
# GPU load. Each running batch holds up to its `concurrency` mostly idle threads.
MAX_ACTIVE_ENV = "FLASH_SCORE_BATCH_MAX_ACTIVE"
DEFAULT_MAX_ACTIVE_BATCHES = 96
STALE_SECONDS = 120
POLL_SECONDS = 5
RETENTION_SECONDS = 7 * 24 * 60 * 60

ACTIVE_STATES = ("queued", "waiting_for_capacity", "running")
TERMINAL_STATES = ("done", "failed", "cancelled")
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS score_batches (
  batch_id        TEXT PRIMARY KEY,
  key_id          INTEGER NOT NULL,
  auth_kind       TEXT,
  api_key_id      TEXT,
  client_batch_id TEXT,
  scope           TEXT NOT NULL DEFAULT '',
  org_id          TEXT,
  project_id      TEXT,
  run_id          TEXT,
  target          TEXT NOT NULL,
  total           INTEGER NOT NULL,
  concurrency     INTEGER NOT NULL,
  deadline_s      REAL,
  thinking        INTEGER,
  state           TEXT NOT NULL,
  owner           TEXT,
  heartbeat_at    REAL,
  created_at      REAL NOT NULL,
  capacity_at     REAL,
  finished_at     REAL,
  error           TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS score_batches_client_idx
  ON score_batches(key_id, scope, client_batch_id) WHERE client_batch_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS score_batches_state_idx ON score_batches(state);
"""
_SCHEMA_READY: set[str] = set()
_SCHEMA_LOCK = threading.Lock()


class _Cancelled(RuntimeError):
    pass


class WeightedSemaphore:
    """A FIFO semaphore whose holders take ``weight`` integer units of a fixed capacity.

    Waiters are served strictly in arrival order: a heavy waiter at the head blocks lighter ones
    behind it until enough units free up, so a stream of light requests cannot starve a heavy one.
    A weight above the capacity is clamped to it, so every request can eventually run.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.available = capacity
        self._cond = threading.Condition()
        self._queue: collections.deque[object] = collections.deque()

    def _clamp(self, weight: int) -> int:
        return max(1, min(int(weight), self.capacity))

    def acquire(
        self, weight: int = 1, *, blocking: bool = True, timeout: float | None = None
    ) -> bool:
        weight = self._clamp(weight)
        ticket = object()
        with self._cond:
            if not self._queue and self.available >= weight:
                self.available -= weight
                return True
            if not blocking:
                return False
            self._queue.append(ticket)
            deadline = None if timeout is None else time.monotonic() + timeout
            try:
                while not (self._queue[0] is ticket and self.available >= weight):
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    self._cond.wait(remaining)
                self.available -= weight
                return True
            finally:
                self._queue.remove(ticket)
                # The next waiter may now be at the head (or able to run with what is left).
                self._cond.notify_all()

    def release(self, weight: int = 1) -> None:
        weight = self._clamp(weight)
        with self._cond:
            if self.available + weight > self.capacity:
                raise ValueError("WeightedSemaphore released too many units")
            self.available += weight
            self._cond.notify_all()

    @contextlib.contextmanager
    def hold(self, weight: int = 1):
        self.acquire(weight)
        try:
            yield
        finally:
            self.release(weight)


def _token_limit(request: dict) -> int | None:
    limits = [
        value
        for value in (request.get("max_tokens"), request.get("max_completion_tokens"))
        if type(value) is int
    ]
    return min(limits) if limits else None


def is_short_request(request: dict) -> bool:
    """True when ``request`` generates at most SHORT_MAX_TOKENS tokens from a small prompt."""
    limit = _token_limit(request)
    if limit is None:
        return False
    n = request.get("n")
    choices = n if type(n) is int and n > 0 else 1
    if limit * choices > SHORT_MAX_TOKENS:
        return False
    try:
        prompt_chars = len(json.dumps(request.get("messages"), separators=(",", ":")))
    except (TypeError, ValueError):
        return False
    return prompt_chars <= SHORT_MAX_PROMPT_CHARS


def request_units(request: dict) -> int:
    """Budget units ``request`` holds while in flight: 1 when short, a whole slot when long."""
    return 1 if is_short_request(request) else SHORT_ITEMS_PER_SLOT


class _DeadlineReached(RuntimeError):
    pass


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


def batches_dir() -> Path:
    return data_dir() / "score_batches"


def _batch_dir(batch_id: str) -> Path:
    return batches_dir() / batch_id


def _positive_env(name: str, default: float, cast: type) -> Any:
    """A positive number from ``name``, or ``default`` when it is unset, invalid or not positive."""
    raw = (os.environ.get(name) or "").strip()
    try:
        value = cast(raw) if raw else default
    except ValueError:
        value = default
    return value if value > 0 else default


def capacity_wait_seconds() -> float:
    return _positive_env(CAPACITY_WAIT_ENV, DEFAULT_CAPACITY_WAIT_SECONDS, float)


def _max_inflight() -> int:
    return _positive_env(MAX_INFLIGHT_ENV, DEFAULT_MAX_INFLIGHT, int)


def _max_active() -> int:
    return _positive_env(MAX_ACTIVE_ENV, DEFAULT_MAX_ACTIVE_BATCHES, int)


def chunked_enabled() -> bool:
    return (os.environ.get(CHUNKED_ENV) or "").strip().lower() in {"1", "true", "yes", "on"}


def _chunk_size() -> int:
    return min(MAX_CHUNK_SIZE, _positive_env(CHUNK_SIZE_ENV, DEFAULT_CHUNK_SIZE, int))


# ---------------------------------------------------------------------------------------------
# validation and submission


def lambda_models() -> list[str]:
    from flash.serving.app.inference_provider import lambda_models as served

    return list(served())


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _int_field(body: dict, name: str, default: int | None, low: int, high: int) -> int | None:
    value = body.get(name, default)
    if value is None:
        if default is not None:
            raise _bad(f"{name} must be an integer in [{low}, {high}]")
        return None
    if type(value) is not int or not low <= value <= high:
        raise _bad(f"{name} must be an integer in [{low}, {high}]")
    return value


def _request_items(body: dict) -> list[tuple[Any, dict]]:
    items = body.get("requests")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_REQUESTS:
        raise _bad(f"requests must be a list of 1-{MAX_REQUESTS} chat requests")
    out = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise _bad(f"request {number}: must be a JSON object")
        item = dict(item)
        identity = item.pop("id", None)
        if identity is not None and type(identity) not in (str, int):
            raise _bad(f"request {number}: id must be a string or integer")
        for selector in ("model", "checkpoint_id"):
            if selector in item:
                raise _bad(f"request {number}: {selector} is set once for the whole batch")
        if item.get("stream"):
            raise _bad(f"request {number}: score batch requests cannot stream")
        out.append((identity, item))
    return out


def _base_org(key: dict, org_header: str | None) -> str:
    from flash.server.platform.auth import serving_org_id

    if key.get("auth_kind") == "internal":
        org = serving_org_id(org_header)
    else:
        org = str(key.get("org_id") or "").strip()
    if not org:
        raise HTTPException(
            status_code=400,
            detail="base-model score batches need an organization to bill; send X-Freesolo-Org-Id",
        )
    return org


def _scope(key: dict, org: str | None, project: str | None) -> str:
    """The tenant namespace of a caller's batches.

    Every caller of a managed plane's shared internal key has the same key id, so for that key the
    organization and project it names are part of the batch identity: one tenant can neither
    collide with nor read or cancel another's batches. A user key is its own tenant.
    """
    if key.get("auth_kind") != "internal":
        return ""
    return f"internal:{(org or '').strip()}/{(project or '').strip()}"


def _acting_api_key_id(key: dict) -> str | None:
    """The external key a base-model batch acts for, so serving keeps its per-key limits."""
    if key.get("auth_kind") == "internal":
        return None
    value = str(key.get("api_key_id") or "").strip()
    return value or None


def _validate_checkpoint_items(run_id, checkpoint, items, key, org, project) -> None:
    from flash.serve.request.openai import OpenAIRequestError, merge_stop_sequences
    from flash.serve.request.tool_calls import validate_tool_stop_sequences
    from flash.server.routes import serving_chat

    for number, (_, item) in enumerate(items, 1):
        try:
            request, _, spec, _, _ = serving_chat._resolve_chat_request(
                run_id, {**item, "checkpoint_id": checkpoint}, key, org, project
            )
            _validate_images(spec.model, item["messages"])
            # The run's trained stops merge into every request at execution (managed_chat);
            # check them against tool calls now so no request runs before that rejection.
            mandatory = tuple(getattr(spec.train, "stop_sequences", ()) or ())
            try:
                validate_tool_stop_sequences(
                    merge_stop_sequences(mandatory, request.stop) or (),
                    tools=request.tools,
                    tool_choice=request.tool_choice,
                    error_type=OpenAIRequestError,
                )
            except OpenAIRequestError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException as exc:
            if exc.status_code == 400:
                raise _bad(f"request {number}: {exc.detail}. No requests were sent.") from None
            raise


def _validate_base_items(model, items, thinking) -> None:
    from flash.serve.request.openai import (
        OpenAIRequestError,
        parse_chat_request,
        reject_thinking_logprobs,
        reject_tool_capability,
    )
    from flash.serve.request.tool_calls import qualified_tool_parser

    enabled = bool(thinking)
    for number, (_, item) in enumerate(items, 1):
        try:
            parsed = parse_chat_request(
                {**item, "model": model}, require_model=True, allow_managed_selectors=False
            )
            _validate_images(model, parsed.messages)
            # The same thinking-dependent checks serving applies, so no request runs (and is
            # charged) before a deterministic rejection of another one in the batch.
            reject_thinking_logprobs(thinking=enabled, logprobs=parsed.logprobs)
            reject_tool_capability(
                tools=parsed.tools,
                tool_choice=parsed.tool_choice,
                thinking=enabled,
                tool_parser=qualified_tool_parser(model),
            )
        except (OpenAIRequestError, HTTPException) as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else exc
            raise _bad(f"request {number}: {detail}. No requests were sent.") from None


def _validate_images(model: str, messages: Any) -> None:
    """Serving's per-model image checks (support, count, size, decoding), applied at submit."""
    from flash.serving.src.engine.model_config import image_limit_for, supports_image_input
    from flash.serving.src.io.multimodal import MultimodalRequestError, normalize_chat_messages

    try:
        normalize_chat_messages(
            messages,
            supports_images=supports_image_input(model),
            image_limit=image_limit_for(model),
        )
    except MultimodalRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def submit(body: Any, key: dict, org: str | None, project: str | None) -> dict:
    """Validate every request, persist the batch, and return its id; nothing is sent here."""
    from flash.schema import parse_checkpoint_ref

    if not isinstance(body, dict):
        raise _bad("body must be a JSON object")
    unknown = sorted(
        set(body)
        - {
            "requests",
            "checkpoint_id",
            "model",
            "concurrency",
            "deadline_seconds",
            "thinking",
            "batch_id",
        }
    )
    if unknown:
        raise _bad(f"unsupported score batch field(s): {', '.join(unknown)}")
    client_batch_id = body.get("batch_id")
    if client_batch_id is not None and (
        not isinstance(client_batch_id, str) or not 1 <= len(client_batch_id) <= 128
    ):
        raise _bad("batch_id must be a string of 1-128 characters")
    scope = _scope(key, org, project)
    if client_batch_id is not None:
        existing = _row_for_client(key["id"], scope, client_batch_id)
        if existing is not None:
            return public(existing, include_results=False)
    concurrency = _int_field(body, "concurrency", DEFAULT_CONCURRENCY, 1, MAX_CONCURRENCY)
    deadline = _int_field(
        body, "deadline_seconds", None, MIN_DEADLINE_SECONDS, MAX_DEADLINE_SECONDS
    )
    thinking = body.get("thinking")
    if thinking is not None and type(thinking) is not bool:
        raise _bad("thinking must be a boolean")
    items = _request_items(body)
    checkpoint, model = body.get("checkpoint_id"), body.get("model")
    if (checkpoint is None) == (model is None):
        raise _bad(
            "name exactly one of checkpoint_id (a deployed checkpoint) or model (a base model)"
        )
    if checkpoint is not None:
        ref = parse_checkpoint_ref(checkpoint) if isinstance(checkpoint, str) else None
        if ref is None:
            raise _bad("checkpoint_id must be `<run_id>/final` or `<run_id>/step-N`")
        if thinking is not None:
            raise _bad("thinking comes from the run's spec for checkpoint batches; omit it")
        run_id = ref[0]
        _validate_checkpoint_items(run_id, checkpoint, items, key, org, project)
        target, scope_org = checkpoint, org
    else:
        if not isinstance(model, str) or model not in lambda_models():
            raise _bad(f"model must be a Lambda-served base model: {', '.join(lambda_models())}")
        _validate_base_items(model, items, thinking)
        run_id, target, scope_org = None, model, _base_org(key, org)
    batch_id = "sb-" + uuid.uuid4().hex
    folder = _batch_dir(batch_id)
    folder.mkdir(parents=True, exist_ok=False)
    _write_json(folder / "requests.json", [{"id": i, "request": r} for i, r in items])
    (folder / "results.jsonl").touch()
    now = time.time()
    conn = _conn()
    try:
        with conn:
            conn.execute(
                "INSERT INTO score_batches (batch_id, key_id, auth_kind, api_key_id,"
                " client_batch_id, scope, org_id, project_id, run_id, target, total, concurrency,"
                " deadline_s, thinking, state, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    batch_id,
                    key["id"],
                    key.get("auth_kind"),
                    _acting_api_key_id(key),
                    client_batch_id,
                    scope,
                    scope_org,
                    project,
                    run_id,
                    target,
                    len(items),
                    concurrency,
                    deadline,
                    None if thinking is None else int(thinking),
                    "queued",
                    now,
                ),
            )
    except sqlite3.IntegrityError:
        # A concurrent retry with the same batch_id won the insert; return that batch.
        shutil.rmtree(folder, ignore_errors=True)
        existing = _row_for_client(key["id"], scope, client_batch_id)
        if existing is None:
            raise
        return public(existing, include_results=False)
    return public(get_row(batch_id), include_results=False)


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# reads


def _row_for_client(key_id: int, scope: str, client_batch_id: str) -> dict | None:
    row = (
        _conn()
        .execute(
            "SELECT * FROM score_batches WHERE key_id=? AND scope=? AND client_batch_id=?",
            (key_id, scope, client_batch_id),
        )
        .fetchone()
    )
    return dict(row) if row else None


def get_row(batch_id: str) -> dict | None:
    row = _conn().execute("SELECT * FROM score_batches WHERE batch_id=?", (batch_id,)).fetchone()
    return dict(row) if row else None


def owned_row(batch_id: str, key: dict, org: str | None = None, project: str | None = None) -> dict:
    """The caller's batch by Flash's id or by the caller's own batch_id (idempotency key).

    The second form lets a caller whose submit reply was lost still poll or cancel the batch.
    Either way the batch must belong to the caller's key and tenant scope.
    """
    scope = _scope(key, org, project)
    row = get_row(batch_id)
    if row is None or row["key_id"] != key["id"] or row["scope"] != scope:
        row = _row_for_client(key["id"], scope, batch_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown score batch: {batch_id}")
    return row


def _results(batch_id: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    path = _batch_dir(batch_id) / "results.jsonl"
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return out
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue  # a torn final line from a crash mid-write; that request runs again
        if isinstance(record, dict) and isinstance(record.get("index"), int):
            # First record wins: a late answer from a plane that lost the batch cannot replace
            # a result already recorded (and possibly already returned).
            out.setdefault(record["index"], record)
    return out


def public(row: dict, *, include_results: bool) -> dict:
    results = _results(row["batch_id"])
    failed = sum(1 for r in results.values() if "error" in r)
    now = time.time()
    waited_until = row["capacity_at"] or row["finished_at"] or now
    body = {
        "batch_id": row["batch_id"],
        "client_batch_id": row["client_batch_id"],
        "state": row["state"],
        "provider": "lambda",
        ("checkpoint_id" if row["run_id"] else "model"): row["target"],
        "total": row["total"],
        "completed": len(results),
        "succeeded": len(results) - failed,
        "failed": failed,
        "concurrency": row["concurrency"],
        "deadline_seconds": row["deadline_s"],
        "created_at": row["created_at"],
        "capacity_at": row["capacity_at"],
        "finished_at": row["finished_at"],
        "capacity_wait_seconds": round(max(0.0, waited_until - row["created_at"]), 3),
        "error": row["error"],
    }
    if include_results and row["state"] in TERMINAL_STATES:
        records = []
        for index in range(row["total"]):
            record = dict(results.get(index) or {"error": row["error"] or "not run"})
            record.pop("index", None)
            record.pop("owner", None)
            records.append(record)
        body["results"] = records
    return body


def cancel(batch_id: str, key: dict, org: str | None = None, project: str | None = None) -> dict:
    batch_id = owned_row(batch_id, key, org, project)["batch_id"]
    conn = _conn()
    with conn:
        conn.execute(
            "UPDATE score_batches SET state='cancelled', finished_at=?, error=COALESCE(error, ?)"
            " WHERE batch_id=? AND state IN (?,?,?)",
            (time.time(), "cancelled by the caller", batch_id, *ACTIVE_STATES),
        )
    return public(get_row(batch_id), include_results=True)


# ---------------------------------------------------------------------------------------------
# execution


def _status_of(exc: BaseException) -> int | None:
    if isinstance(exc, HTTPException):
        return exc.status_code
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    return None


def _retryable(exc: BaseException) -> bool:
    status = _status_of(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    return isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError))


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, HTTPException):
        return str(exc.detail)
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        return f"serving HTTP {exc.response.status_code}" + (f": {detail}" if detail else "")
    return str(exc) or type(exc).__name__


class _Batch:
    """One claimed batch on this plane."""

    def __init__(self, runner: ScoreBatchRunner, row: dict) -> None:
        self.runner, self.row = runner, row
        self.batch_id = row["batch_id"]
        self.folder = _batch_dir(self.batch_id)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.stop_at: float | None = None
        # `concurrency` counts slots: long requests take a whole one, short ones a fraction.
        self.budget = WeightedSemaphore(int(row["concurrency"]) * SHORT_ITEMS_PER_SLOT)

    # persistence -----------------------------------------------------------------------------

    def _update(self, **fields: Any) -> None:
        names = ", ".join(f"{name}=?" for name in fields)
        conn = _conn()
        with conn:
            updated = conn.execute(
                f"UPDATE score_batches SET {names} WHERE batch_id=? AND owner=? AND state IN (?,?,?)",
                (*fields.values(), self.batch_id, self.runner.owner, *ACTIVE_STATES),
            ).rowcount
        if not updated:
            # Cancelled (or claimed by another plane) since this runner last looked.
            raise _Cancelled("batch is no longer active here")
        self.row.update(fields)

    def _record(self, index: int, identity: Any, **result: Any) -> None:
        record = {"index": index, **({"id": identity} if identity is not None else {}), **result}
        line = json.dumps({**record, "owner": self.runner.owner}) + "\n"
        row = get_row(self.batch_id)
        if row is None or row["owner"] != self.runner.owner or row["state"] not in ACTIVE_STATES:
            # Released, cancelled or claimed elsewhere while this request ran: do not publish.
            raise _Cancelled("batch is no longer active here")
        with self.lock, (self.folder / "results.jsonl").open("a") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def _check_live(self) -> None:
        if self.stop.is_set() or self.runner.stopping.is_set():
            raise _Cancelled("runner stopping")
        row = get_row(self.batch_id)
        if row is None or row["state"] == "cancelled" or row["owner"] != self.runner.owner:
            raise _Cancelled("batch cancelled or claimed elsewhere")

    # one request -----------------------------------------------------------------------------

    def _key(self) -> dict:
        return {"id": self.row["key_id"], "auth_kind": self.row["auth_kind"]}

    def send(self, request: dict) -> dict:
        units = request_units(request)
        # The batch's own budget first, then the plane-wide one; every sender takes them in this
        # order, so neither wait can deadlock the other.
        with self.budget.hold(units), self.runner.inflight.hold(units):
            # The slot may have been a long wait; never start a generation for a dead batch
            # or one past its deadline.
            self._check_live()
            if self.stop_at is not None and time.time() >= self.stop_at:
                raise _DeadlineReached
            return self.runner.send(self.row, self._key(), request)

    def send_chunk(self, chunk: list[dict]) -> list[Any]:
        """Send short requests in one serving call; one outcome (response or exception) each."""
        units = sum(request_units(request) for request in chunk)
        with self.budget.hold(units), self.runner.inflight.hold(units):
            self._check_live()
            if self.stop_at is not None and time.time() >= self.stop_at:
                raise _DeadlineReached
            outcomes = self.runner.send_chunk(self.row, self._key(), chunk)
        if len(outcomes) != len(chunk):
            raise ValueError("chunked send returned the wrong number of outcomes")
        return outcomes

    # phases ----------------------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._run()
        except _Cancelled:
            return
        except Exception as exc:
            logger.exception("score_batch_failed batch=%s", self.batch_id)
            self._finish("failed", error=f"score batch failed: {_error_text(exc)}")

    def _repair_tail(self) -> None:
        """Drop a partly written final line so new records start on a record boundary."""
        path = self.folder / "results.jsonl"
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            path.touch()
            return
        if data and not data.endswith(b"\n"):
            with path.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)
                handle.flush()
                os.fsync(handle.fileno())

    def _run(self) -> None:
        requests = json.loads((self.folder / "requests.json").read_text())
        self._repair_tail()
        done = _results(self.batch_id)
        pending = [i for i in range(len(requests)) if i not in done]
        if self.row["capacity_at"] is None:
            self._update(state="waiting_for_capacity")
            pending = self._wait_for_capacity(requests, pending)
            if pending is None:
                return
        self._update(state="running")
        self._fan_out(requests, pending)
        self._check_live()
        self._finish("done")

    def _wait_for_capacity(self, requests: list, pending: list[int]) -> list[int] | None:
        """Send one request at a time until Lambda serves one; returns the requests still to run.

        A retryable failure moves that request to the back, so one request that fails for its own
        reasons cannot hold the batch; capacity is confirmed by whichever request succeeds first.
        """
        deadline = self.row["created_at"] + self.runner.capacity_wait
        while pending:
            index = pending[0]
            entry = requests[index]
            self._check_live()
            try:
                response = self.send(entry["request"])
            except _Cancelled:
                raise
            except Exception as exc:
                if not _retryable(exc):
                    # This request is bad on its own; it is not evidence about capacity.
                    self._record(
                        index, entry["id"], error=_error_text(exc), status_code=_status_of(exc)
                    )
                    pending.pop(0)
                    continue
                remaining = deadline - self.runner.clock()
                if remaining <= 0:
                    message = (
                        "Lambda capacity was unavailable for "
                        f"{self.runner.capacity_wait / 3600:g} hours; no requests ran"
                    )
                    self._finish("failed", error=message)
                    return None
                logger.warning(
                    "score_batch_waiting_for_lambda batch=%s error=%s retry_in=%ss",
                    self.batch_id,
                    _error_text(exc)[:200],
                    PROBE_RETRY_SECONDS,
                )
                pending.append(pending.pop(0))
                self._sleep(min(PROBE_RETRY_SECONDS, remaining))
                continue
            self._record(index, entry["id"], response=response)
            self._update(capacity_at=time.time())
            return pending[1:]
        self._update(capacity_at=time.time())
        return []

    def _work(self, requests: list, pending: list[int]) -> list[int | list[int]]:
        """Units of work: single request indices, and (when chunking) chunks of short ones."""
        if not self.runner.chunked or self.runner.chunks_unsupported.is_set():
            return list(pending)
        size = min(self.runner.chunk_size, self.budget.capacity, self.runner.inflight.capacity)
        short = [index for index in pending if is_short_request(requests[index]["request"])]
        if len(short) < 2 or size < 2:
            return list(pending)
        chosen = set(short)
        chunks: list[int | list[int]] = [
            short[start : start + size] for start in range(0, len(short), size)
        ]
        return chunks + [index for index in pending if index not in chosen]

    def _unfinished(self, index: int, entry: dict) -> None:
        self._record(
            index,
            entry["id"],
            error="unfinished: the batch deadline was reached before this request ran",
            unfinished=True,
        )

    def _fan_out(self, requests: list, pending: list[int]) -> None:
        if not pending:
            return
        deadline_s = self.row["deadline_s"]
        stop_at = None if deadline_s is None else self.row["capacity_at"] + deadline_s
        self.stop_at = stop_at
        work = collections.deque(self._work(requests, pending))
        work_lock = threading.Lock()

        def next_work() -> int | list[int] | None:
            with work_lock:
                return work.popleft() if work else None

        def requeue(indices: list[int]) -> None:
            with work_lock:
                work.extendleft(reversed(indices))

        def worker() -> None:
            while (unit := next_work()) is not None:
                if isinstance(unit, list):
                    self._run_chunk(unit, requests, requeue)
                    continue
                entry = requests[unit]
                try:
                    if stop_at is not None and time.time() >= stop_at:
                        raise _DeadlineReached
                    self._run_item(unit, entry)
                except _DeadlineReached:
                    self._unfinished(unit, entry)

        workers = min(self._threads(requests, pending), len(work))
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix=f"score-{self.batch_id[-6:]}"
        ) as pool:
            futures = [pool.submit(worker) for _ in range(workers)]
            for future in futures:
                future.result()

    def _threads(self, requests: list, pending: list[int]) -> int:
        """Threads to fan out on: enough to fill the batch's slot budget with its requests."""
        concurrency = int(self.row["concurrency"])
        if any(is_short_request(requests[index]["request"]) for index in pending):
            return min(MAX_BATCH_THREADS, max(concurrency, concurrency * SHORT_ITEMS_PER_SLOT))
        return concurrency

    def _run_item(self, index: int, entry: dict) -> None:
        last: BaseException | None = None
        for attempt in range(ITEM_ATTEMPTS):
            self._check_live()
            try:
                response = self.send(entry["request"])
            except (_Cancelled, _DeadlineReached):
                raise
            except Exception as exc:
                last = exc
                if not _retryable(exc):
                    break
                delay = min(ITEM_MAX_BACKOFF_SECONDS, ITEM_BACKOFF_SECONDS * 2**attempt)
                self._sleep(delay * random.uniform(0.5, 1.0))
                continue
            self._record(index, entry["id"], response=response)
            return
        assert last is not None
        self._record(index, entry["id"], error=_error_text(last), status_code=_status_of(last))

    def _run_chunk(self, indices: list[int], requests: list, requeue) -> None:
        """Send a chunk of short requests; record each outcome, retrying only failed items.

        Retryable item failures (and retryable failures of the whole call) are resent as a smaller
        chunk with the same backoff and attempt budget as a single request. A serving release
        without the chunk route hands the items back to the queue to run one at a time.
        """
        pending = list(indices)
        last: dict[int, BaseException] = {}
        for attempt in range(ITEM_ATTEMPTS):
            self._check_live()
            if self.stop_at is not None and time.time() >= self.stop_at:
                for index in pending:
                    self._unfinished(index, requests[index])
                return
            try:
                outcomes = self.send_chunk([requests[index]["request"] for index in pending])
            except (_Cancelled, _DeadlineReached):
                if self.stop_at is not None and time.time() >= self.stop_at:
                    for index in pending:
                        self._unfinished(index, requests[index])
                    return
                raise
            except Exception as exc:
                if _chunks_unsupported(exc):
                    if not self.runner.chunks_unsupported.is_set():
                        logger.warning("score_batch_chunks_unsupported batch=%s", self.batch_id)
                    self.runner.chunks_unsupported.set()
                    requeue(pending)
                    return
                if not _retryable(exc):
                    for index in pending:
                        entry = requests[index]
                        self._record(
                            index, entry["id"], error=_error_text(exc), status_code=_status_of(exc)
                        )
                    return
                last.update(dict.fromkeys(pending, exc))
            else:
                retry = []
                for index, outcome in zip(pending, outcomes, strict=True):
                    entry = requests[index]
                    if not isinstance(outcome, BaseException):
                        self._record(index, entry["id"], response=outcome)
                    elif _retryable(outcome):
                        last[index] = outcome
                        retry.append(index)
                    else:
                        self._record(
                            index,
                            entry["id"],
                            error=_error_text(outcome),
                            status_code=_status_of(outcome),
                        )
                pending = retry
                if not pending:
                    return
            if attempt + 1 < ITEM_ATTEMPTS:
                delay = min(ITEM_MAX_BACKOFF_SECONDS, ITEM_BACKOFF_SECONDS * 2**attempt)
                self._sleep(delay * random.uniform(0.5, 1.0))
        for index in pending:
            error = last[index]
            self._record(
                index,
                requests[index]["id"],
                error=_error_text(error),
                status_code=_status_of(error),
            )

    def _sleep(self, seconds: float) -> None:
        if self.stop.wait(seconds) or self.runner.stopping.is_set():
            raise _Cancelled("runner stopping")

    def _finish(self, state: str, *, error: str | None = None) -> None:
        conn = _conn()
        with conn:
            conn.execute(
                "UPDATE score_batches SET state=?, finished_at=?, error=? "
                "WHERE batch_id=? AND owner=? AND state IN (?,?,?)",
                (state, time.time(), error, self.batch_id, self.runner.owner, *ACTIVE_STATES),
            )


def _send_request(row: dict, key: dict, request: dict) -> dict:
    """Forward one request to serving (Lambda). Raises on failure."""
    if row["run_id"]:
        from flash.server.routes import serving_chat

        return serving_chat.managed_chat(
            row["run_id"],
            {**request, "checkpoint_id": row["target"]},
            key,
            row["org_id"],
            row["project_id"],
            timeout_s=REQUEST_TIMEOUT_SECONDS,
        )
    import flash.serve.deployment.deploy as serving_deploy

    return serving_deploy.base_chat(
        row["target"],
        org_id=row["org_id"],
        timeout_s=REQUEST_TIMEOUT_SECONDS,
        api_key_id=row.get("api_key_id"),
        **_base_fields(row, request),
    )


def _base_fields(row: dict, request: dict) -> dict[str, Any]:
    """The chat fields a base-model request forwards to serving (raises when it is invalid)."""
    from flash.serve.request.openai import parse_chat_request

    parsed = parse_chat_request(
        {**request, "model": row["target"]}, require_model=True, allow_managed_selectors=False
    )
    thinking = bool(row["thinking"]) if row["thinking"] is not None else False
    tools: dict[str, Any] = {}
    if parsed.tools is not None:
        tools = {
            "tools": parsed.tools,
            "tool_choice": parsed.tool_choice,
            "parallel_tool_calls": parsed.parallel_tool_calls,
        }
    logprob_ids = getattr(parsed, "logprob_token_ids", None)
    return {
        "messages": parsed.messages,
        "temperature": parsed.temperature,
        "max_tokens": parsed.max_tokens,
        "thinking": thinking,
        "stop": list(parsed.stop) or None,
        "structured_outputs": parsed.structured_outputs,
        "top_p": parsed.top_p,
        "chat_template_kwargs": {**parsed.chat_template_kwargs, "enable_thinking": thinking},
        "n": parsed.n,
        "seed": parsed.seed,
        "frequency_penalty": parsed.frequency_penalty,
        "presence_penalty": parsed.presence_penalty,
        "logprobs": parsed.logprobs,
        "top_logprobs": parsed.top_logprobs,
        **tools,
        **({"logprob_token_ids": list(logprob_ids)} if logprob_ids is not None else {}),
    }


def _chunks_unsupported(exc: BaseException) -> bool:
    import flash.serve.deployment.deploy as serving_deploy

    return isinstance(exc, serving_deploy.ChatBatchUnsupported)


def _send_chunk(row: dict, key: dict, requests: list[dict]) -> list[Any]:
    """Forward short requests to serving in one call; one outcome (response or exception) each.

    Raises when the call as a whole fails; ``deploy.ChatBatchUnsupported`` when serving has no
    chunk route.
    """
    if row["run_id"]:
        from flash.server.routes import serving_chat

        return serving_chat.managed_chat_batch(
            row["run_id"],
            row["target"],
            [{**request, "checkpoint_id": row["target"]} for request in requests],
            key,
            row["org_id"],
            row["project_id"],
            timeout_s=REQUEST_TIMEOUT_SECONDS,
        )
    import flash.serve.deployment.deploy as serving_deploy

    outcomes: list[Any] = [None] * len(requests)
    items: list[dict[str, Any]] = []
    sent: list[int] = []
    for index, request in enumerate(requests):
        try:
            items.append(_base_fields(row, request))
        except Exception as exc:  # invalid on its own, as the single-request path would find
            outcomes[index] = exc
            continue
        sent.append(index)
    if items:
        responses = serving_deploy.chat_batch(
            row["target"],
            items,
            org_id=row["org_id"],
            timeout_s=REQUEST_TIMEOUT_SECONDS,
            api_key_id=row.get("api_key_id"),
        )
        for index, response in zip(sent, responses, strict=True):
            outcomes[index] = response
    return outcomes


class ScoreBatchRunner:
    """Claims and runs score batches on the control-plane lease holder."""

    def __init__(
        self,
        *,
        send=_send_request,
        send_chunk=_send_chunk,
        clock=time.time,
        capacity_wait: float | None = None,
        chunked: bool | None = None,
    ) -> None:
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.send = send
        self.send_chunk = send_chunk
        self.chunked = chunked_enabled() if chunked is None else chunked
        self.chunk_size = _chunk_size()
        # Set once serving answers that it has no chunk route; later batches send one at a time.
        self.chunks_unsupported = threading.Event()
        self.clock = clock
        # Environment settings are read once here: a process's environment cannot change while it
        # runs, so changing any of them means restarting the control plane.
        self.capacity_wait = capacity_wait_seconds() if capacity_wait is None else capacity_wait
        self.max_active = _max_active()
        self.stopping = threading.Event()
        # Slot budget for every batch on this plane, in units (SHORT_ITEMS_PER_SLOT per slot).
        self.inflight = WeightedSemaphore(_max_inflight() * SHORT_ITEMS_PER_SLOT)
        self.active: dict[str, tuple[_Batch, threading.Thread]] = {}
        self._thread: threading.Thread | None = None
        self._last_cleanup = 0.0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="score-batches", daemon=True)
        self._thread.start()

    def signal_stop(self) -> None:
        self.stopping.set()

    def release(self) -> None:
        """Stop running and give up every batch this runner owns, for the next lease holder."""
        self.stopping.set()
        for batch, _ in list(self.active.values()):
            batch.stop.set()
        if self._thread is not None:
            self._thread.join(POLL_SECONDS * 2)
        conn = _conn()
        with conn:
            conn.execute(
                "UPDATE score_batches SET owner=NULL, heartbeat_at=NULL WHERE owner=?",
                (self.owner,),
            )

    def _loop(self) -> None:
        while not self.stopping.is_set():
            try:
                self.tick()
            except Exception:
                logger.exception("score_batch_runner_tick_failed")
            self.stopping.wait(POLL_SECONDS)

    def tick(self) -> None:
        now = self.clock()
        for batch_id, (_batch, thread) in list(self.active.items()):
            if not thread.is_alive():
                del self.active[batch_id]
        conn = _conn()
        if self.active:
            with conn:
                conn.execute(
                    f"UPDATE score_batches SET heartbeat_at=? WHERE owner=? AND batch_id IN "
                    f"({','.join('?' * len(self.active))})",
                    (now, self.owner, *self.active),
                )
        for batch_id, (batch, _) in list(self.active.items()):
            row = get_row(batch_id)
            if row is None or row["state"] == "cancelled" or row["owner"] != self.owner:
                batch.stop.set()
        while len(self.active) < self.max_active:
            row = self._claim(now)
            if row is None:
                break
            batch = _Batch(self, row)
            thread = threading.Thread(
                target=batch.run, name=f"score-batch-{row['batch_id'][-8:]}", daemon=True
            )
            self.active[row["batch_id"]] = (batch, thread)
            thread.start()
        if now - self._last_cleanup > 3600:
            self._last_cleanup = now
            self._cleanup(now)

    def _claim(self, now: float) -> dict | None:
        conn = _conn()
        with conn:
            row = conn.execute(
                "SELECT batch_id FROM score_batches WHERE state IN (?,?,?) AND "
                "(owner IS NULL OR heartbeat_at IS NULL OR heartbeat_at < ?) "
                "ORDER BY created_at LIMIT 1",
                (*ACTIVE_STATES, now - STALE_SECONDS),
            ).fetchone()
            if row is None:
                return None
            claimed = conn.execute(
                "UPDATE score_batches SET owner=?, heartbeat_at=? WHERE batch_id=? AND state IN "
                "(?,?,?) AND (owner IS NULL OR heartbeat_at IS NULL OR heartbeat_at < ?)",
                (self.owner, now, row["batch_id"], *ACTIVE_STATES, now - STALE_SECONDS),
            ).rowcount
        return get_row(row["batch_id"]) if claimed else None

    def _cleanup(self, now: float) -> None:
        conn = _conn()
        rows = conn.execute(
            "SELECT batch_id FROM score_batches WHERE state IN (?,?,?) AND finished_at < ?",
            (*TERMINAL_STATES, now - RETENTION_SECONDS),
        ).fetchall()
        for row in rows:
            shutil.rmtree(_batch_dir(row["batch_id"]), ignore_errors=True)
            with conn:
                conn.execute("DELETE FROM score_batches WHERE batch_id=?", (row["batch_id"],))
