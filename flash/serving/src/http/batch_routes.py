"""Chunked chat: many non-streaming chat requests for one model in a single call.

``POST /v1/chat/completions/batch`` takes ``{"model": ..., "requests": [<chat body>, ...]}``. The
caller is authorized, and the model resolved and attributed, once for the whole chunk. Every item
is then an ordinary generation: it is admitted against the rate limit on its own, gets its own
generation id and usage session (so billing stays exactly once per generation, with that item's
own token counts), and runs concurrently with the rest of the chunk so the engine batches them.

The response is always 200 once the chunk is authorized; each item carries its own outcome::

    {"status_code": 200, "body": <chat.completion>, "headers": {...provenance}}
    {"status_code": 429, "detail": ..., "headers": {"Retry-After": "5"}}

so a caller records per-item results and retries only failed items. Chunk-level errors (auth,
unknown model, a malformed chunk) fail the whole call with their usual status. Every response from
this route, success or error, carries ``X-Freesolo-Chat-Batch: 1``, so a caller can tell this
route's 404 (unknown model) from a serving release that predates it (no header).
"""

import asyncio
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from flash.serving.src.accounting.usage import captured_now, new_request_identity
from flash.serving.src.accounting.usage_outbox import UsageOutboxError
from flash.serving.src.http.context import ServingContext, require_attributed_traffic
from flash.serving.src.http.inference_routes import (
    _authorization_org_id,
    _openai_model_id,
    chat_completion_response,
    chat_generate_request,
    parse_chat_payload,
)
from flash.serving.src.http.stream_response import await_until_disconnect
from flash.serving.src.io.multimodal import _prepare_generate_request
from flash.serving.src.io.requests import _expected_checkpoint

logger = logging.getLogger(__name__)

BATCH_HEADER = "X-Freesolo-Chat-Batch"
BATCH_CAPABILITY = "chat_completions_batch_v1"
MAX_BATCH_REQUESTS = 256

batch_router = APIRouter()


@batch_router.post("/v1/chat/completions/batch", tags=["openai"])
async def chat_completions_batch(payload: dict[str, Any], request: Request) -> JSONResponse:
    try:
        results = await _run_chunk(payload, request)
    except HTTPException as exc:
        raise HTTPException(
            exc.status_code, exc.detail, headers={**(exc.headers or {}), BATCH_HEADER: "1"}
        ) from exc
    return JSONResponse(
        {"object": "chat.completion.batch", "results": results}, headers={BATCH_HEADER: "1"}
    )


async def _run_chunk(payload: dict[str, Any], request: Request) -> list[dict[str, Any]]:
    context = ServingContext.of(request)
    items = payload.get("requests")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH_REQUESTS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"requests must be a list of 1-{MAX_BATCH_REQUESTS} chat requests",
        )
    unknown = sorted(set(payload) - {"model", "requests"})
    if unknown:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"unsupported batch field(s): {', '.join(unknown)}"
        )
    model_id = _openai_model_id(payload)
    authorization = await context.authorize_inference(request, model_id)
    requested, target = await context.lookup.resolve(
        model_id, org_id=_authorization_org_id(authorization)
    )
    traffic = require_attributed_traffic(authorization, target)
    expected_checkpoint = _expected_checkpoint(request)

    async def one(item: Any) -> dict[str, Any]:
        try:
            if not isinstance(item, dict):
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "request must be a JSON object")
            if item.get("model", model_id) != model_id:
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST, "every request must name the batch's model"
                )
            if item.get("stream"):
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "batch requests cannot stream")
            normalized = parse_chat_payload({**item, "model": model_id})
            req = chat_generate_request(normalized, model_id, target)
            await context.admit_inference(traffic, req, target)
            await _prepare_generate_request(req, target)
            completion_id = f"chatcmpl-{uuid.uuid4().hex}"
            identity = new_request_identity(request, openai_completion_id=completion_id)
            admitted_at = captured_now()
            created = int(time.time())
            generation = await context.generate(
                req,
                requested,
                target,
                identity=identity,
                traffic=traffic,
                captured_at=admitted_at,
                expected_checkpoint=expected_checkpoint,
            )
            body, headers = chat_completion_response(
                generation, target, completion_id=completion_id, created=created, model_id=model_id
            )
            return {"status_code": 200, "body": body, "headers": headers}
        except HTTPException as exc:
            return {
                "status_code": exc.status_code,
                "detail": exc.detail,
                "headers": dict(exc.headers or {}),
            }
        except UsageOutboxError:
            return {
                "status_code": status.HTTP_503_SERVICE_UNAVAILABLE,
                "detail": "durable serving accounting unavailable",
                "headers": {},
            }
        except Exception as exc:
            # The single-request route answers an unexpected failure with a bare 500; do the same
            # for this item without failing the rest of the chunk.
            logger.warning("chat_batch_item_failed model=%s error=%s", model_id, type(exc).__name__)
            return {"status_code": 500, "detail": "Internal Server Error", "headers": {}}

    return await await_until_disconnect(request, asyncio.gather(*(one(item) for item in items)))
