"""``/v1/chat/completions`` for ``model: "router/<slug>"``.

The caller's key is authorized for the router id, the router is resolved through the backend, the
scorer picks the answering model (``routing.decision``), and the request is dispatched either to
this deployment's normal generation path (Freesolo models, billed as usual for that model) or to
the backend's upstream forwarder (external providers, on the customer's key). The response keeps
``model: router/<slug>`` and names the answering model in ``X-Freesolo-Routed-Model``. Every
dispatched request is logged asynchronously; logging never blocks or fails the request.
"""

import asyncio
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

from flash.serving.src.accounting.usage import (
    AuthorizedTraffic,
    InferenceAuthorization,
    TrustedInternalAuthorization,
)
from flash.serving.src.accounting.usage_outbox import TRAINING_AGENT_TRAFFIC_SOURCE
from flash.serving.src.http.context import ServingContext, admit_caller
from flash.serving.src.http.headers import _bearer_token
from flash.serving.src.http.stream_response import ClosingStreamingResponse, await_until_disconnect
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


def _redact(value: Any, credentials: tuple[str, ...]) -> Any:
    """The backend sanitizer knows field names but not the caller's literal secrets."""
    if isinstance(value, str):
        for secret in credentials:
            value = value.replace(secret, "[redacted]")
    elif isinstance(value, dict):
        return {_redact(k, credentials): _redact(v, credentials) for k, v in value.items()}
    elif isinstance(value, list):
        return [_redact(v, credentials) for v in value]
    return value


class RoutedRequest:
    """One routed request's log row, recorded exactly once and never raising."""

    def __init__(
        self,
        log: RouterRequestLog | None,
        config: RouterConfig,
        decision: RoutingDecision,
        payload: dict[str, Any],
        started: float,
        created_at: datetime,
        credentials: tuple[str, ...] = (),
    ) -> None:
        self._log = log
        self._config = config
        self._credentials = credentials
        self.decision = decision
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
        if self._recorded or self._log is None:
            return
        self._recorded = True
        try:
            target = self.decision.target
            usage = (response_payload or {}).get("usage")
            if not isinstance(usage, dict):
                usage = {}
            if error is not None:
                error = _redact(error, self._credentials)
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
                    "response_payload": _redact(response_payload, self._credentials),
                    "decision": self.decision.as_json(),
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

    @property
    def recording(self) -> bool:
        return self._log is not None

    def stream_done(self, capture: StreamCapture, failure: BaseException | None) -> None:
        if not self.recording:
            return
        if failure is None:
            error = None if capture.error is None else json.dumps(capture.error, default=str)
            if error is None and not capture.complete:
                error = "incomplete_stream"
            self.record(status.HTTP_200_OK, capture.response_payload(), error)
        elif isinstance(failure, Exception):
            self.record(500, capture.response_payload(), type(failure).__name__)
        else:
            self.record(499, capture.response_payload(), "client_disconnected")

    def observe_stream(
        self, source: AsyncIterator[bytes], *, include_usage: bool
    ) -> AsyncIterator[bytes]:
        return relay(source, StreamCapture(hide_usage=not include_usage), self.stream_done)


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
        context,
        request,
        payload,
        authorization,
        model_id=scorer_model,
        expected_checkpoint=None,
        admitted=True,
    )
    return json.loads(response.body)


def _org_id(authorization: InferenceAuthorization) -> str | None:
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
    record = request.headers.get("X-Freesolo-Record", "true").strip().casefold() != "false"
    provider_key = (request.headers.get(PROVIDER_KEY_HEADER) or "").strip()
    credentials = tuple(key for key in (_bearer_token(request), provider_key) if key)
    # A literal credential embedded in a message must not reach another provider or the log.
    payload = _redact(payload, credentials)
    routed = RoutedRequest(
        routing.request_log if record else None,
        config,
        RoutingDecision(config.current, "admission_failed", config.mode, config.round_id),
        payload,
        started,
        created_at,
        credentials,
    )
    try:
        # Admit once before any free scorer work. Neither a scorer failure nor an
        # external target may bypass the original caller's per-key or org limits.
        await await_until_disconnect(
            request, admit_caller(context.rate_limiter, org_id, authorization.api_key_id)
        )
        routed.decision = await decide(
            config, payload, partial(_score, context, request, org_id, local_chat)
        )
        target = routed.decision.target
        headers = {ROUTED_MODEL_HEADER: target.label}
        if target.is_freesolo:
            return await _dispatch_local(
                context, request, payload, model_id, target, headers, routed, local_chat, org_id
            )
        # A single, unqualified key belongs to the current provider. Other
        # candidates must use the selected provider's org secret on the backend.
        return await _dispatch_external(
            routing.upstream,
            request,
            payload,
            model_id,
            config,
            target,
            headers,
            routed,
            provider_key=provider_key if target.provider == config.current.provider else None,
        )
    except HTTPException as exc:
        routed.record(exc.status_code, None, str(exc.detail))
        raise
    except asyncio.CancelledError:
        routed.record(499, None, "client_disconnected")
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
    org_id: str,
) -> Any:
    # Bill and gate the answering model exactly as a direct request for it would be.
    authorization = await context.authorize_inference(request, target.model)
    if _org_id(authorization) != org_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "router and model organizations differ")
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
        admitted=True,
        routed=routed if stream and routed.recording else None,
    )
    if not stream and routed.recording:
        try:
            body = json.loads(response.body)
        except ValueError:
            body = None
        routed.record(response.status_code, body if isinstance(body, dict) else None)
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
    *,
    provider_key: str | None,
) -> Any:
    stream = payload.get("stream") is True
    # OpenAI omits usage unless requested. Keep this change internal: do not
    # mutate the logged request or send the extra usage event to the caller.
    hide_usage = False
    if stream and routed.recording and target.provider == "openai":
        options = payload.get("stream_options")
        if options is None or isinstance(options, dict):
            options = options or {}
            if options.get("include_usage", False) is False:
                payload = {**payload, "stream_options": {**options, "include_usage": True}}
                hide_usage = True
    opened: httpx.Response | None = None

    async def send() -> httpx.Response:
        nonlocal opened
        opened = await upstream.send(
            org_id=config.org_id,
            provider=target.provider,
            body={**payload, "model": target.model},
            stream=stream,
            provider_key=provider_key,
        )
        if stream and opened.status_code != status.HTTP_200_OK:
            await opened.aread()
        return opened

    try:
        response = await await_until_disconnect(request, send())
    except BaseException as exc:
        # A disconnect can race the arrival of streaming headers, before
        # ClosingStreamingResponse has taken ownership of the connection.
        if opened is not None:
            await opened.aclose()
        if isinstance(exc, httpx.HTTPError):
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "routed model provider is unreachable"
            ) from exc
        raise
    if stream and response.status_code == status.HTTP_200_OK:
        capture = StreamCapture(model=model_id, record=routed.recording, hide_usage=hide_usage)

        async def unstarted() -> None:
            routed.record(499, None, "client_disconnected")
            await response.aclose()

        return ClosingStreamingResponse(
            relay(_upstream_bytes(response), capture, routed.stream_done),
            on_unstarted=unstarted,
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache", **headers},
        )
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
