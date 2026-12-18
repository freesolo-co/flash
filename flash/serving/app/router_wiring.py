"""Router wiring shared by every serving host: durable usage, chat authorization, base records.

Free of the Modal SDK, so the Azure serving host (``flash.serving.vm``) builds the same router
that the Modal deployment did.
"""

import asyncio
import os
from typing import TYPE_CHECKING, Any

from flash.core.checkpoint_ref import parse_checkpoint_ref
from flash.serving.app.authorization_response import _authorize_response
from flash.serving.src.http.authorization_stale_config import (
    stale_if_error_seconds as _stale_if_error_seconds,
)

if TYPE_CHECKING:
    from flash.serving.src.accounting.usage import AuthorizedTraffic


def _build_usage_outbox(settings: Any) -> Any:
    """Build mandatory durable accounting for the hosted serving application."""
    from flash.serving.src.accounting.usage_outbox import hosted_usage_outbox

    return hosted_usage_outbox(settings, os.environ)


# Short-TTL positive-authorization cache + single-flight for the serving->backend authorize call.
# That call runs on EVERY external chat request; an eval fires many requests with the SAME
# (api_key, model_id), so without this a thundering herd of identical auth lookups stampedes the
# backend's Supabase auth path — it 5xx's under the load, which the caller sees as a serving error
# (the intermittent HTTP 502 burst observed under concurrent evals). Coalescing concurrent identical
# lookups into ONE backend call and reusing a SUCCESSFUL result for a short window removes that
# self-inflicted load (no retry). Only ALLOW results are cached; denials (401/402/403) and transient
# failures are never cached, so a revoked key / drained balance is re-checked within at most the TTL.
# Hardcoded (no deploy-time knobs), consistent with src/settings.py.
_AUTH_CACHE_TTL_SECONDS = 60.0
_AUTH_CACHE_REFRESH_SECONDS = 10.0
_AUTH_CACHE_MAX_ENTRIES = 4096
# Recent approvals survive transient backend failures this long (authorization_stale.py); an
# invalid FLASH_SERVING_AUTH_STALE_IF_ERROR_SECONDS fails the deploy and router boot.
_AUTH_STALE_IF_ERROR_SECONDS = _stale_if_error_seconds(os.environ)


def _build_chat_authorizer(settings: Any) -> Any:
    """Build the serving->backend chat authorizer, or None when not configured.

    Returns an async ``authorize(api_key, model_id)`` that POSTs to the backend's
    ``/api/serving/authorize`` (authenticated with the shared internal key) and raises an
    ``HTTPException`` (401/402/403/503) when the Freesolo API key's org does not own the adapter or
    the backend can't be reached. Shares one persistent ``httpx.AsyncClient`` to keep the backend
    connection warm across calls. Chat auth is always enforced, so this must be configured in any
    real deployment (backend URL + internal key) — when it returns None, non-internal chat fails
    closed (503).

    Successful base-model authorizations are cached per API-key digest and model ID for
    ``_AUTH_CACHE_TTL_SECONDS`` and concurrent identical lookups are coalesced into a single backend
    call, so an eval's many same-key requests don't stampede the backend auth path into transient
    5xx failures. A backend 5xx maps to a retryable 503 (never a permanent-looking 502), unless a
    recent approval for the same key may be served stale (``authorization_stale``).
    """
    base = (settings.backend_url or "").rstrip("/")
    key = settings.internal_key
    if not base or not key:
        return None
    url = f"{base}/api/serving/authorize"

    import hashlib
    import time

    import httpx

    from flash.serving.src.http.authorization_stale import StaleIfError
    from flash.serving.src.http.authorization_transport import (
        TransientAuthorizationError,
        post_authorization,
    )

    _client = httpx.AsyncClient(timeout=10.0, headers={"Authorization": f"Bearer {key}"})

    # (api_key_sha256, model_id, scope_digest) -> (expires_at_monotonic, authorization).
    # Only successful authorizations are cached, per router container.
    _cache: dict[tuple[str, str, str], tuple[float, AuthorizedTraffic]] = {}
    # In-flight single-flight tasks so concurrent identical misses share ONE backend call.
    _inflight: dict[tuple[str, str, str], asyncio.Task[AuthorizedTraffic]] = {}
    _refresh_after: dict[tuple[str, str, str], float] = {}
    stale = StaleIfError(_AUTH_STALE_IF_ERROR_SECONDS, max_entries=_AUTH_CACHE_MAX_ENTRIES)

    async def _authorize_backend(api_key, model_id, scope, on_transient) -> "AuthorizedTraffic":
        resp = await post_authorization(
            _client, url, api_key=api_key, model_id=model_id, scope=scope, on_transient=on_transient
        )
        return _authorize_response(resp, model_id, require_api_key_id=api_key.startswith("fslo_"))

    def _prune(now: float) -> None:
        for expired in [k for k, (exp, _) in _cache.items() if exp <= now]:
            _cache.pop(expired, None)
            _refresh_after.pop(expired, None)
        if len(_cache) > _AUTH_CACHE_MAX_ENTRIES:
            n_drop = len(_cache) - _AUTH_CACHE_MAX_ENTRIES
            for k in sorted(_cache, key=lambda c: _cache[c][0])[:n_drop]:
                _cache.pop(k, None)
                _refresh_after.pop(k, None)

    async def _authorize_and_cache(
        ck: tuple[str, str, str], api_key: str, model_id: str, scope: "dict[str, str]"
    ) -> "AuthorizedTraffic":
        on_transient = stale.on_transient(ck)
        try:
            authorization = await _authorize_backend(api_key, model_id, scope, on_transient)
        except TransientAuthorizationError:
            # Keep the original approval only until its existing expiry; never renew it on error.
            cached = _cache.get(ck)
            now = time.monotonic()
            if cached is not None and cached[0] > now:
                _refresh_after[ck] = min(cached[0], now + 1.0)
            else:
                _cache.pop(ck, None)
                _refresh_after.pop(ck, None)
            raise
        except BaseException:
            _cache.pop(ck, None)
            _refresh_after.pop(ck, None)
            stale.deny(ck)  # a denial or malformed answer: nothing stale may outlive it
            raise
        finally:
            # Drop the single-flight slot regardless of outcome so a failed lookup re-checks next
            # time (failures are never cached) and a success can be re-driven once the cache expires.
            _inflight.pop(ck, None)
            stale.end(ck, on_transient)
        now = time.monotonic()
        # Cache the ALLOW only — reached iff _authorize_backend did not raise above.
        _refresh_after.pop(ck, None)
        fresh_until = now
        if parse_checkpoint_ref(model_id) is None:
            fresh_until = now + _AUTH_CACHE_TTL_SECONDS
            _cache[ck] = (fresh_until, authorization)
            _prune(now)
        stale.approve(ck, fresh_until, authorization)
        return authorization

    def refresh(ck, api_key, model_id, scope):
        task = _inflight.get(ck)
        if task is None:
            stale.begin(ck)
            task = asyncio.ensure_future(_authorize_and_cache(ck, api_key, model_id, scope))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            _inflight[ck] = task
        return task

    async def authorize(
        api_key: str, model_id: str, scope: "dict[str, str] | None" = None
    ) -> "AuthorizedTraffic":
        # do not retain raw user credentials as live dict keys beyond the request that supplied them.
        scope = scope or {}

        # A checkpoint can be disabled and reloaded within the positive-auth TTL.
        # Always recheck its verified generation; base-model authorization remains cached.
        # The scope is part of the key, not just the payload. Every training container presents
        # the SAME platform internal key, so keying on (key, model) alone would let one job's
        # cached authorization answer another job's request -- and the cached value is the
        # billing org, so the second job's usage would be metered to the first job's tenant.
        scope_digest = hashlib.sha256(
            "\x00".join(f"{k}={scope[k]}" for k in sorted(scope)).encode("utf-8")
        ).hexdigest()
        ck = (hashlib.sha256(api_key.encode("utf-8")).hexdigest(), model_id, scope_digest)
        if parse_checkpoint_ref(model_id) is not None:
            # Coalesce simultaneous generation checks only; reuse a completed approval only
            # while the backend cannot answer (stale-if-error).
            return await stale.await_lookup(ck, refresh(ck, api_key, model_id, scope))
        cached = _cache.get(ck)
        now = time.monotonic()
        if cached is not None:
            if cached[0] > now:
                # Refresh active keys before expiry, but never serve past the original TTL
                # unless approved again. Denials evict immediately; transient failures do not.
                if cached[0] - now <= _AUTH_CACHE_REFRESH_SECONDS and now >= _refresh_after.get(
                    ck, 0
                ):
                    refresh(ck, api_key, model_id, scope)
                return cached[1]
            _cache.pop(ck, None)
            _refresh_after.pop(ck, None)
        return await stale.await_lookup(ck, refresh(ck, api_key, model_id, scope))

    async def close():
        tasks = list(_inflight.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _client.aclose()

    authorize.aclose = close
    return authorize


def _base_model_records() -> list:
    """One open, no-LoRA record per served base model, seeded into the router IN MEMORY.

    Each base model already has its weights loaded by the per-model engine, so a base serve needs no
    LoRA download and no registration/DB row — we just make the base model addressable by name. These
    records are never persisted and never org-owned; ``serve_base_model`` marks them so the engine
    generates against the base weights (lora_request=None) and the router serves them openly.
    """
    from flash.serving.src.engine.model_config import hosted_base_models
    from flash.serving.src.io.schemas import AdapterRecord

    return [
        AdapterRecord(
            model_id=m,
            repo_id=m,
            base_model=m,
            serve_base_model=True,
            thinking=False,
            org_id=None,
            status="ready",
        )
        for m in hosted_base_models()
    ]
