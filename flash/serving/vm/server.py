"""Public serving router on the Azure serving host (``python -m flash.serving.vm.server``).

Builds the serving application (``src/http/router.build_serving_app``) around ``VmEnginePool``;
Modal hosts only the GPU engines. Environment (``deploy/vm-serving/README.md``):

- the router credentials (internal key, backend and Supabase wiring, usage/auth tuning);
- ``FLASH_SERVING_ENVIRONMENT`` (main|dev), ``FREESOLO_DEPLOYMENT_SHA`` (40 hex, pushed: Lambda
  workers fetch that source), ``FLASH_SERVING_DB`` (SQLite path);
- ``FLASH_VM_LAMBDA_CONTROL`` (1: this host owns the Lambda fleet and shared capacity; 0: route
  every Qwen request to the Modal GPU engines only), with ``LAMBDA_API_KEY`` when 1;
- ``FLASH_VM_DEEPSEEK_SCALER`` (1 in main once Modal's ``scale_pool`` is gone);
- ``FLASH_VM_NEBIUS_SPOT`` (off|serve; Lambda control only), ``FLASH_VM_NEBIUS_SITES``,
  ``FLASH_VM_NEBIUS_SPOT_MODELS``, ``FLASH_VM_NEBIUS_MAX_USD``: Nebius Spot workers ahead of
  on-demand Lambda (``nebius_cloud``, docs/nebius-spot-serving.md);
- ``FLASH_VM_RESERVED_H100`` (off|acquire|serve; main with Lambda control only): reserved
  9B Base H100s (``reserved.py``, docs/reserved-h100-serving.md);
- ``MODAL_TOKEN_ID``/``MODAL_TOKEN_SECRET`` for the GPU engines, ``PORT`` (default 8100).

SIGTERM drains: the port closes (Caddy sends new requests to the other deploy slot), fleet control
passes to the new process at once (``VmEnginePool.begin_drain``) and in-flight requests get
``control_lease.DRAIN_SECONDS`` to finish.
"""

import hmac
import logging
import os
import re
import warnings

from flash.serving.app.router_wiring import (
    _base_model_records,
    _build_chat_authorizer,
    _build_usage_outbox,
)

from . import control_lease, reserved
from .host import VmEnginePool

logger = logging.getLogger(__name__)


def _flag(name):
    value = os.environ.get(name, "0").strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def check_environment_wiring(environment, env):
    """Fail closed before dev serving can reach the production backend or database."""
    if environment not in {"main", "dev"}:
        raise ValueError("FLASH_SERVING_ENVIRONMENT must be main or dev")
    if environment != "dev":
        return
    required = (
        "FREESOLO_INTERNAL_KEY",
        "PLATFORM_BACKEND_URL",
        "SUPABASE_PROJECT_REF",
        "SUPABASE_PROJECT_REF_DEV",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
    )
    missing = [name for name in required if not env.get(name, "").strip()]
    if missing:
        raise ValueError(
            "development serving requires explicit environment wiring: " + ", ".join(missing)
        )
    if env["PLATFORM_BACKEND_URL"].strip().rstrip("/") != "https://api-dev.freesolo.co":
        raise ValueError("development PLATFORM_BACKEND_URL must be https://api-dev.freesolo.co")
    production_ref = env["SUPABASE_PROJECT_REF"].strip()
    dev_ref = env["SUPABASE_PROJECT_REF_DEV"].strip()
    if production_ref == dev_ref:
        raise ValueError("production and development Supabase project refs must differ")
    if env["SUPABASE_URL"].strip().rstrip("/") != f"https://{dev_ref}.supabase.co":
        raise ValueError("development SUPABASE_URL must match SUPABASE_PROJECT_REF_DEV")


def create_app():
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from flash.serving.src.http.rate_limit import SupabaseRateLimiter
    from flash.serving.src.http.router import AdapterRouter, build_serving_app
    from flash.serving.src.routing.services import build_routing_services
    from flash.serving.src.store import settings as cfg
    from flash.serving.src.store.persistence import get_adapter_for_request, load_adapters
    from flash.serving.src.store.settings import Settings

    environment = os.environ["FLASH_SERVING_ENVIRONMENT"].strip()
    check_environment_wiring(environment, os.environ)
    revision = os.environ["FREESOLO_DEPLOYMENT_SHA"].strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("FREESOLO_DEPLOYMENT_SHA must be a full commit id")
    lambda_control = _flag("FLASH_VM_LAMBDA_CONTROL")
    if lambda_control and not os.environ.get("LAMBDA_API_KEY"):
        raise ValueError("FLASH_VM_LAMBDA_CONTROL=1 needs LAMBDA_API_KEY")
    reserved_mode = reserved.parse_mode(
        os.environ.get(reserved.MODE_ENV),
        environment=environment,
        lambda_control=lambda_control,
    )
    from flash.serving.nebius_cloud.config import settings_from_env

    nebius = settings_from_env(os.environ, lambda_control=lambda_control)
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
        reserved_mode=reserved_mode,
        nebius=nebius,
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
        routing=build_routing_services(settings),
    )

    @app.get("/internal/serving-host", include_in_schema=False)
    async def serving_host(request: Request):
        key = settings.internal_key or ""
        supplied = request.headers.get("authorization", "")
        if not key or not hmac.compare_digest(supplied, f"Bearer {key}"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return pool.status()

    app.state.serving_host = pool
    return app


def _draining_server(config, pool):
    """A uvicorn server that hands fleet control over the moment shutdown starts.

    uvicorn runs the app's lifespan shutdown (``VmEnginePool.aclose``) only after the graceful
    wait, so without this the draining process would keep launching and heartbeating workers
    beside the new one for the whole drain.
    """
    import uvicorn

    class DrainingServer(uvicorn.Server):
        async def shutdown(self, sockets=None):
            pool.begin_drain()
            await super().shutdown(sockets=sockets)

    return DrainingServer(config)


def main():
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # One INFO line per backend call (usage drain every 2 s) drowns the pool logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Shared capacity code calls Function.update_autoscaler, which Modal 1.6.4 flags as deprecated
    # on every call (a full traceback-style warning per model per minute).
    warnings.filterwarnings("ignore", message=r".*update_autoscaler\(\)` is deprecated.*")
    app = create_app()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8100")),
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1",
        access_log=False,
        timeout_keep_alive=75,
        timeout_graceful_shutdown=control_lease.DRAIN_SECONDS,
    )
    _draining_server(config, app.state.serving_host).run()


if __name__ == "__main__":
    main()
