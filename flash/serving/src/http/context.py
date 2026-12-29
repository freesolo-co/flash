"""The per-app collaborators serving request handlers use."""

import asyncio
import hashlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import HTTPException, Request, status

from flash.serve.contract.protocol import ACTING_API_KEY_HEADER, TRAFFIC_SOURCE_HEADER
from flash.serving.src.accounting.usage import (
    AuthorizedTraffic,
    InferenceAuthorization,
    TrustedInternalAuthorization,
    UsageSession,
    build_usage_session,
    principal_for_external_org,
    principal_for_trusted_internal,
)
from flash.serving.src.accounting.usage_outbox import (
    RequestIdentity,
    UsageStore,
    traffic_source_or_default,
)
from flash.serving.src.http.headers import (
    _bearer_token,
    assert_internal,
    internal_org_id,
    is_trusted_internal,
    optional_internal_org_id,
    training_scope_headers,
)
from flash.serving.src.http.rate_limit import RateLimiter
from flash.serving.src.http.routing import AdapterRouter, EnginePool
from flash.serving.src.io.schemas import AdapterRecord
from flash.serving.src.io.streaming import generate_once, openai_chat_stream, prepare_stream
from flash.serving.src.routing.services import RoutingServices
from flash.serving.src.store.lookup import AdapterLookup

APP_STATE_ATTR = "serving_context"


def require_attributed_traffic(
    authorization: InferenceAuthorization, target: AdapterRecord
) -> AuthorizedTraffic:
    """Validate the routed generation and attribute trusted internal traffic.

    a trusted internal caller is authenticated but not yet billable. it may state its tenant
    explicitly, otherwise the resolved target's owner supplies it. a request with neither fails
    closed rather than producing a chargeable event nobody can be billed for.
    """

    if isinstance(authorization, AuthorizedTraffic):
        if target.is_checkpoint and (
            not authorization.deployment_generation
            or authorization.deployment_generation != target.deployment_generation
        ):
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "checkpoint deployment changed after authorization; retry the request",
            )
        return authorization
    org_id = authorization.org_id or target.org_id
    if org_id is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "serving request lacks required organization attribution",
        )
    return AuthorizedTraffic(
        principal=principal_for_trusted_internal(org_id),
        api_key_id=authorization.api_key_id,
        traffic_source=authorization.traffic_source,
    )


def bind_cache_namespace(payload: Any, traffic: AuthorizedTraffic) -> Any:
    """Only authenticated traffic attribution can select a shared inference cache."""
    bound = payload.model_copy()
    bound._cache_namespace = hashlib.sha256(
        (traffic.principal.kind + ":" + traffic.principal.orgId).encode()
    ).hexdigest()
    return bound


async def admit_caller(rate_limiter: RateLimiter, org_id: str, api_key_id: str | None) -> None:
    """Apply the org and key limits once per caller request, including routed requests."""
    if api_key_id is None:
        await rate_limiter(org_id)
    else:
        await rate_limiter(org_id, api_key_id=api_key_id)


class ServingContext:
    def __init__(
        self,
        pool: EnginePool,
        router: AdapterRouter,
        lookup: AdapterLookup,
        usage: UsageStore,
        *,
        rate_limiter: RateLimiter,
        internal_key: str | None,
        deployment_id: str,
        serving_release: str,
        reload_records: Callable[[], list[AdapterRecord]] | None,
        lookup_record: Callable[[str, str], AdapterRecord | None] | None,
        chat_authorizer: Callable[
            [str, str, dict[str, str]], Awaitable[str | AuthorizedTraffic | None]
        ]
        | None,
        routing: RoutingServices | None = None,
    ) -> None:
        self.rate_limiter = rate_limiter
        self.pool = pool
        self.router = router
        self.lookup = lookup
        self.usage = usage
        self.internal_key = internal_key
        self.deployment_id = deployment_id
        self.serving_release = serving_release
        self.reload_records = reload_records
        self.lookup_record = lookup_record
        self.chat_authorizer = chat_authorizer
        self.trusted_internal_keys = (internal_key,) if internal_key else ()
        # backend clients for ``router/<slug>`` requests; None leaves routers unavailable (503).
        self.routing = routing

    @staticmethod
    def of(request: Request) -> "ServingContext":
        return getattr(request.app.state, APP_STATE_ATTR)

    def assert_internal(self, request: Request) -> None:
        assert_internal(request, self.internal_key)

    def internal_org_id(self, request: Request) -> str:
        self.assert_internal(request)
        return internal_org_id(request)

    async def authorize_inference(self, request: Request, model_id: str) -> InferenceAuthorization:
        if is_trusted_internal(request, self.trusted_internal_keys):
            acting = (request.headers.get(ACTING_API_KEY_HEADER) or "").strip() or None
            # only a trusted internal caller may say whose traffic this is (the Flash control
            # plane marks the training agent's own chats); anything unknown bills as usual.
            return TrustedInternalAuthorization(
                org_id=optional_internal_org_id(request),
                api_key_id=acting,
                traffic_source=traffic_source_or_default(
                    request.headers.get(TRAFFIC_SOURCE_HEADER)
                ),
            )
        token = _bearer_token(request)
        if not token:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "Missing Freesolo API key (send 'Authorization: Bearer <key>')",
            )
        if self.chat_authorizer is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "serving auth is not configured"
            )
        authorized = await self.chat_authorizer(token, model_id, training_scope_headers(request))
        if isinstance(authorized, AuthorizedTraffic):
            if authorized.principal.kind == "trusted_internal":
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE,
                    "serving auth did not return an attributable principal",
                )
            return authorized
        if isinstance(authorized, str) and authorized.strip():
            return AuthorizedTraffic(principal=principal_for_external_org(authorized))
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "serving auth did not return an attributable principal",
        )

    async def admit_inference(
        self, traffic: AuthorizedTraffic, payload: Any, target: AdapterRecord
    ) -> None:
        await admit_caller(self.rate_limiter, traffic.principal.orgId, traffic.api_key_id)

    def assert_accounting_healthy(self) -> None:
        try:
            self.usage.assert_healthy()
        except Exception as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "durable serving accounting unavailable",
            ) from exc

    async def reload_if_configured(self) -> None:
        if self.reload_records is not None:
            await self.lookup.reload()

    async def unregister_safe(
        self,
        base_model: str,
        org_id: str,
        model_id: str,
        expected_generation: str | None,
    ) -> None:
        # gpu cleanup may cold-start a scaled-to-zero engine. the engine compares this deployment
        # generation under its per-adapter lock so stale cleanup cannot remove a redeployment of the
        # same immutable revision id. durable routing is already disabled, but an exact eviction
        # failure must remain observable rather than making the successful api response imply it ran.
        try:
            await self.pool.unregister(base_model, org_id, model_id, expected_generation)
        except Exception as error:
            print(
                f"hosted adapter gpu cleanup failed for {model_id} on {base_model}: {error!r}",
                flush=True,
            )

    async def generate(
        self,
        payload: Any,
        requested: AdapterRecord,
        target: AdapterRecord,
        *,
        identity: RequestIdentity,
        traffic: AuthorizedTraffic,
        captured_at: Any,
        expected_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        self.assert_accounting_healthy()
        result = await generate_once(
            self.pool,
            self.router,
            bind_cache_namespace(payload, traffic),
            requested,
            target,
            generation_id=identity.request_id,
            require_generation_id=self.usage.enabled,
            expected_checkpoint=expected_checkpoint,
        )
        session = build_usage_session(
            self.usage,
            identity,
            traffic.principal,
            requested,
            target,
            result,
            deployment_id=self.deployment_id,
            serving_release=self.serving_release,
            captured_at=captured_at,
            api_key_id=traffic.api_key_id,
            traffic_source=traffic.traffic_source,
        )
        finalization = asyncio.create_task(session.finalize(result))
        try:
            await asyncio.shield(finalization)
        except asyncio.CancelledError:
            await finalization
            raise
        return result

    def usage_session(
        self,
        identity: RequestIdentity,
        traffic: AuthorizedTraffic,
        requested: AdapterRecord,
        target: AdapterRecord,
        result: dict[str, Any],
        captured_at: Any,
    ) -> UsageSession:
        return build_usage_session(
            self.usage,
            identity,
            traffic.principal,
            requested,
            target,
            result,
            deployment_id=self.deployment_id,
            serving_release=self.serving_release,
            captured_at=captured_at,
            api_key_id=traffic.api_key_id,
            traffic_source=traffic.traffic_source,
        )

    async def prepare_stream(
        self,
        payload: Any,
        requested: AdapterRecord,
        target: AdapterRecord,
        *,
        generation_id: str,
        expected_checkpoint: str | None,
    ) -> tuple[AsyncIterator[dict[str, Any]], dict[str, str], bool, dict[str, Any]]:
        self.assert_accounting_healthy()
        return await prepare_stream(
            self.pool,
            self.router,
            payload,
            requested,
            target,
            generation_id=generation_id,
            require_generation_id=self.usage.enabled,
            expected_checkpoint=expected_checkpoint,
        )

    def chat_stream(
        self,
        *,
        record: AdapterRecord,
        events: AsyncIterator[dict[str, Any]],
        model_id: str,
        completion_id: str,
        created: int,
        include_usage: bool,
        usage_session: UsageSession,
        thinking: bool = False,
        choice_count: int = 1,
    ) -> AsyncIterator[bytes]:
        return openai_chat_stream(
            self.router,
            record=record,
            events=events,
            model_id=model_id,
            completion_id=completion_id,
            created=created,
            include_usage=include_usage,
            usage_session=usage_session,
            thinking=thinking,
            choice_count=choice_count,
        )
