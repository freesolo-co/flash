"""``/v1/chat/completions`` for ``model: "router/<slug>"``.

The caller's key is authorized for the router id, the router is resolved through the backend, the
scorer picks the answering model (``routing.decision``), and the request is dispatched either to
this deployment's normal generation path (Freesolo models, billed as usual for that model) or to
the backend's upstream forwarder (external providers, on the customer's key). The response keeps
``model: router/<slug>`` and names the answering model in ``X-Freesolo-Routed-Model``. Every
dispatched request is logged asynchronously; logging never blocks or fails the request.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from functools import partial
from typing import Any

import httpx
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse, Response

from flash.serving.src.accounting.usage import AuthorizedTraffic, TrustedInternalAuthorization
from flash.serving.src.accounting.usage_outbox import TRAINING_AGENT_TRAFFIC_SOURCE
from flash.serving.src.http.context import ServingContext
from flash.serving.src.http.stream_response import ClosingStreamingResponse
from flash.serving.src.routing.config import ModelRef, RouterConfig, router_slug
from flash.serving.src.routing.decision import SCORER_TOP_LOGPROBS, RoutingDecision, decide
from flash.serving.src.routing.request_log import RouterRequestLog
from flash.serving.src.routing.stream_capture import StreamCapture, relay
from flash.serving.src.routing.upstream import PROVIDER_KEY_HEADER, UpstreamClient

ROUTED_MODEL_HEADER = "X-Freesolo-Routed-Model"
# the backend rejects a logged row whose error text is longer.
_MAX_ERROR_CHARS = 4000
# local_chat_completion in inference_routes, injected to keep the import graph acyclic.
LocalChat = Callable[..., Awaitable[Any]]


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class RoutedRequest:
    """One routed request's log row, recorded exactly once and never raising."""

    def __init__(
        self,
        log: RouterRequestLog,
        config: RouterConfig,
        decision: RoutingDecision,
        payload: dict[str, Any],
        started: float,
        created_at: datetime,
    ) -> None:
        self._log = log
        self._config = config
        self._decision = decision
        self._payload = payload
        self._started = started
        self._created_at = created_at
        self._recorded = False

    def record(
        self,
        status_code: int,
        response_payload: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if self._recorded:
            return
        self._recorded = True
        try:
            target = self._decision.target
            usage = (response_payload or {}).get("usage") or {}
            prompt_tokens = _int_or_none(usage.get("prompt_tokens"))
            completion_tokens = _int_or_none(usage.get("completion_tokens"))
            self._log.record(
                {
                    "id": str(uuid.uuid4()),
                    "router_id": self._config.id,
                    "org_id": self._config.org_id,
                    "created_at": self._created_at.isoformat(),
                    "routed_provider": target.provider,
                    "routed_model": target.model,
                    "request_payload": self._payload,
                    "response_payload": response_payload,
                    "decision": self._decision.as_json(),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "latency_ms": int((time.monotonic() - self._started) * 1000),
                    "cost_micro_usd": target.cost_micro_usd(prompt_tokens, completion_tokens),
                    "status_code": status_code,
                    "error": error[:_MAX_ERROR_CHARS] if error is not None else None,
                }
            )
        except Exception:  # never let logging fail a request
            pass

    def stream_done(self, capture: StreamCapture, failure: BaseException | None) -> None:
        if failure is None:
            error = None if capture.error is None else json.dumps(capture.error, default=str)
            self.record(status.HTTP_200_OK, capture.response_payload(), error)
        elif isinstance(failure, Exception):
            self.record(500, capture.response_payload(), type(failure).__name__)
        else:
            self.record(499, capture.response_payload(), "client_disconnected")

    def observe_stream(self, source: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        return relay(source, StreamCapture(), self.stream_done)


async def _score(
    context: ServingContext,
    request: Request,
    org_id: str,
    local_chat: LocalChat,
    scorer_model: str,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    # scorer calls are internal traffic in the router's org that settles at $0.
    authorization = TrustedInternalAuthorization(
        org_id=org_id, traffic_source=TRAINING_AGENT_TRAFFIC_SOURCE
    )
    payload = {
        "model": scorer_model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": SCORER_TOP_LOGPROBS,
    }
    response = await local_chat(
        context, request, payload, authorization, model_id=scorer_model, expected_checkpoint=None
    )
    return json.loads(response.body)


def _org_id(authorization: Any) -> str | None:
    if isinstance(authorization, AuthorizedTraffic):
        return authorization.principal.orgId
    return authorization.org_id


async def routed_chat_completion(
    context: ServingContext,
    request: Request,
    payload: dict[str, Any],
    model_id: str,
    *,
    local_chat: LocalChat,
) -> Any:
    started, created_at = time.monotonic(), datetime.now(UTC)
    slug = router_slug(model_id)
    routing = context.routing
    if routing is None or slug is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "routing is not configured")
    authorization = await context.authorize_inference(request, model_id)
    org_id = _org_id(authorization)
    if not org_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "router requests need an organization")
    config = await routing.resolver.resolve(org_id, slug)
    if config is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown model: {model_id}")
    decision = await decide(config, payload, partial(_score, context, request, org_id, local_chat))
    routed = RoutedRequest(routing.request_log, config, decision, payload, started, created_at)
    headers = {ROUTED_MODEL_HEADER: decision.target.label}
    try:
        if decision.target.is_freesolo:
            return await _dispatch_local(
                context, request, payload, model_id, decision.target, headers, routed, local_chat
            )
        return await _dispatch_external(
            routing.upstream, request, payload, model_id, config, decision.target, headers, routed
        )
    except HTTPException as exc:
        routed.record(exc.status_code, None, str(exc.detail))
        raise
    except Exception as exc:
        routed.record(500, None, type(exc).__name__)
        raise


async def _dispatch_local(
    context: ServingContext,
    request: Request,
    payload: dict[str, Any],
    model_id: str,
    target: ModelRef,
    headers: dict[str, str],
    routed: RoutedRequest,
    local_chat: LocalChat,
) -> Any:
    # bill and gate the answering model exactly as a direct request for it would be.
    authorization = await context.authorize_inference(request, target.model)
    stream = payload.get("stream") is True
    response = await local_chat(
        context,
        request,
        {**payload, "model": target.model},
        authorization,
        model_id=target.model,
        expected_checkpoint=None,
        response_model_id=model_id,
        extra_headers=headers,
        wrap_stream=routed.observe_stream if stream else None,
    )
    if not stream:
        routed.record(response.status_code, json.loads(response.body))
    return response


async def _upstream_bytes(response: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()


async def _dispatch_external(
    upstream: UpstreamClient,
    request: Request,
    payload: dict[str, Any],
    model_id: str,
    config: RouterConfig,
    target: ModelRef,
    headers: dict[str, str],
    routed: RoutedRequest,
) -> Any:
    stream = payload.get("stream") is True
    try:
        response = await upstream.send(
            org_id=config.org_id,
            provider=target.provider,
            body={**payload, "model": target.model},
            stream=stream,
            provider_key=request.headers.get(PROVIDER_KEY_HEADER),
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "routed model provider is unreachable"
        ) from exc
    if stream and response.status_code == status.HTTP_200_OK:
        capture = StreamCapture(model=model_id)
        return ClosingStreamingResponse(
            relay(_upstream_bytes(response), capture, routed.stream_done),
            on_unstarted=response.aclose,
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache", **headers},
        )
    if stream:
        await response.aread()
        await response.aclose()
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code == status.HTTP_200_OK and isinstance(body, dict):
        body["model"] = model_id
        routed.record(response.status_code, body)
        return JSONResponse(body, headers=headers)
    routed.record(response.status_code, body if isinstance(body, dict) else None, "upstream_error")
    return Response(
        response.content,
        status_code=response.status_code,
        media_type=response.headers.get("content-type"),
        headers=headers,
    )
