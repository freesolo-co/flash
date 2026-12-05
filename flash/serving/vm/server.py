"""Public serving router on the Azure serving host (``python -m flash.serving.vm.server``).

Builds the same application as the Modal ``router`` function (``app/modal_app.py``) around
``VmEnginePool``. Environment (``deploy/vm-serving/README.md``):

- everything the Modal router secret carried (``modal_app._RUNTIME_SECRET_NAMES``);
- ``FLASH_SERVING_ENVIRONMENT`` (main|dev), ``FREESOLO_DEPLOYMENT_SHA`` (40 hex, pushed: Lambda
  workers fetch that source), ``FLASH_SERVING_DB`` (SQLite path);
- ``FLASH_VM_LAMBDA_CONTROL`` (1: this host owns the Lambda fleet and shared capacity; 0: route
  every Qwen request to the Modal GPU engines only), with ``LAMBDA_API_KEY`` when 1;
- ``FLASH_VM_DEEPSEEK_SCALER`` (1 in main once Modal's ``scale_pool`` is gone);
- ``MODAL_TOKEN_ID``/``MODAL_TOKEN_SECRET`` for the GPU engines, ``PORT`` (default 8100).
"""

import hmac
import logging
import os
import re

from flash.serving.app.router_wiring import (
    _base_model_records,
    _build_chat_authorizer,
    _build_usage_outbox,
)

from .host import VmEnginePool

logger = logging.getLogger(__name__)


def _flag(name):
    value = os.environ.get(name, "0").strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def create_app():
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from flash.serving.src.http.rate_limit import SupabaseRateLimiter
    from flash.serving.src.http.router import AdapterRouter, build_serving_app
    from flash.serving.src.store import settings as cfg
    from flash.serving.src.store.persistence import get_adapter_for_request, load_adapters
    from flash.serving.src.store.settings import Settings

    environment = os.environ["FLASH_SERVING_ENVIRONMENT"].strip()
    revision = os.environ["FREESOLO_DEPLOYMENT_SHA"].strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("FREESOLO_DEPLOYMENT_SHA must be a full commit id")
    lambda_control = _flag("FLASH_VM_LAMBDA_CONTROL")
    if lambda_control and not os.environ.get("LAMBDA_API_KEY"):
        raise ValueError("FLASH_VM_LAMBDA_CONTROL=1 needs LAMBDA_API_KEY")
    settings = Settings()
    pool = VmEnginePool(
        environment=environment,
        revision=revision,
        credentials=dict(os.environ),
        database_path=os.environ.get(
            "FLASH_SERVING_DB", f"/var/lib/flash-serving/{environment}.db"
        ),
        lambda_control=lambda_control,
        deepseek_scaler=_flag("FLASH_VM_DEEPSEEK_SCALER") and environment == "main",
    )
    app = build_serving_app(
        pool,
        AdapterRouter(load_adapters(settings) + _base_model_records()),
        internal_key=settings.internal_key,
        deployment_sha=settings.deployment_sha,
        deployment_id=settings.deployment_id,
        reload_records=lambda: load_adapters(settings) + _base_model_records(),
        lookup_record=lambda org_id, model_id: get_adapter_for_request(org_id, model_id, settings),
        reload_interval_seconds=cfg.RELOAD_INTERVAL_SECONDS,
        usage_store=_build_usage_outbox(settings),
        rate_limiter=SupabaseRateLimiter(settings),
        chat_authorizer=_build_chat_authorizer(settings),
    )

    @app.get("/internal/serving-host", include_in_schema=False)
    async def serving_host(request: Request):
        key = settings.internal_key or ""
        supplied = request.headers.get("authorization", "")
        if not key or not hmac.compare_digest(supplied, f"Bearer {key}"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return pool.status()

    return app


def main():
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # One INFO line per backend call (usage drain every 2 s) drowns the pool logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(
        create_app(),
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8100")),
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1",
        access_log=False,
        timeout_keep_alive=75,
        timeout_graceful_shutdown=120,
    )


if __name__ == "__main__":
    main()
