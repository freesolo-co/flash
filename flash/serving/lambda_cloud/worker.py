"""Private TLS worker reusing the hosted LoRA engine without changing model arguments."""

import asyncio
import contextlib
import hmac
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from flash.serving.app.timeouts import REQUEST_TIMEOUT_SECONDS
from flash.serving.src.engine.lora_engine import _LoraEngineImpl
from flash.serving.src.engine.model_config import engine_overrides_for
from flash.serving.src.engine.weight_loading import with_platform_load_format

from .config import PORT, WORKER_KEEPALIVE_SECONDS, validate_gpu
from .leases import GenerationLeases
from .profiles import engine_profile


class LambdaWorker(_LoraEngineImpl):
    async def _load(self):
        import torch

        self.pinned_gpu = validate_gpu(
            self.base_model,
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory,
            torch.cuda.device_count(),
        )
        self.engine_overrides = with_platform_load_format(
            engine_profile(self.base_model, self.pinned_gpu), "lambda"
        )
        await super()._load()

    def _self_heal_if_dead(self, reason):
        if self._engine_dead():
            # Docker restarts the same worker; other models and replicas are isolated.
            os._exit(1)


# Set to "1" in the worker env of reserved workers only (bootstrap.user_data(canary_lane=True)).
CANARY_LANE_ENV = "FLASH_LAMBDA_CANARY_LANE"


def _is_canary(body):
    """A liveness canary: an explicit flag on a one-token base-model generation.

    Only the router and the watchdog hold the worker token, and the router never sets this
    top-level flag, so it cannot be used to jump the request queue.
    """
    if body.get("canary") is not True:
        return False
    payload, record = body.get("payload") or {}, body.get("record") or {}
    if payload.get("max_tokens") != 1 or record.get("serve_base_model") is not True:
        raise ValueError("a canary must be a one-token base-model generation")
    return True


def _engine_unfinished(engine):
    """Requests the vLLM engine has not finished (queued or running); None if unavailable."""
    try:
        return int(engine.engine.output_processor.get_num_unfinished_requests())
    except Exception:  # a diagnostic only: never fail /health over it
        return None


def _load(engine, active, waiting, capacity):
    """Admission load for routing observability: admitted to the engine, queued for admission,
    their sum, and the admission capacity, each counting the canary lane's one sequence too;
    plus vLLM's unfinished requests."""
    return {
        "running": len(active),
        "waiting": waiting[0],
        "in_flight": len(active) + waiting[0],
        "capacity": capacity,
        "engine_unfinished": _engine_unfinished(engine),
    }


async def _acquire(lane, waiting):
    """Acquire an admission slot, counted in ``waiting[0]`` until admitted, cancelled or failed."""
    waiting[0] += 1
    try:
        await lane.acquire()
    finally:
        waiting[0] -= 1


def _admission_lanes(max_num_seqs, canary_lane):
    """``(user_capacity, user_slots, canary_slots)`` for a worker's ``max_num_seqs`` sequences.

    A reserved worker holds one engine sequence back for the watchdog's liveness canary, so a
    worker saturated by long, healthy generations still answers it promptly and only a hung
    engine fails the probe. On-demand pool workers are never probed (only the reserved watchdog
    sends canaries), so they admit user traffic on every engine sequence, canaries included.
    """
    user_capacity = max(1, max_num_seqs - 1) if canary_lane else max_num_seqs
    slots = asyncio.Semaphore(user_capacity)
    return user_capacity, slots, asyncio.Semaphore(1) if canary_lane else slots


def create_app(engine, token, *, canary_lane=None):
    if not token:
        raise ValueError("worker bearer token is required")
    if canary_lane is None:
        canary_lane = os.environ.get(CANARY_LANE_ENV) == "1"
    max_num_seqs = int(engine_overrides_for(engine.base_model).get("max_num_seqs", 64))
    user_capacity, slots, canary_slots = _admission_lanes(max_num_seqs, canary_lane)
    active = set()
    waiting = [0]  # generations queued for an admission slot
    leases = GenerationLeases(2 * max_num_seqs)

    @asynccontextmanager
    async def lifespan(app):
        await engine._load()
        try:
            yield
        finally:
            await engine._shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    app.state.generation_leases = leases

    @app.middleware("http")
    async def authenticate(request, call_next):
        if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def validation_error(request, exc):
        return JSONResponse({"kind": "value_error", "message": str(exc)}, status_code=400)

    @app.exception_handler(TimeoutError)
    async def timeout_error(request, exc):
        return JSONResponse({"kind": "timeout"}, status_code=504)

    @app.get("/health")
    async def health():
        return {
            **engine._health(),
            "deployment_sha": os.environ.get("FREESOLO_DEPLOYMENT_SHA", ""),
            # The watchdog judges a canary timeout as a hang only on workers with this lane.
            "canary_lane": canary_lane,
            **_load(engine, active, waiting, user_capacity + int(canary_lane)),
        }

    @app.post("/register")
    async def register(request: Request):
        body = await request.json()
        return await engine._register(body["record"], body.get("deployment_generation"))

    @app.post("/unregister")
    async def unregister(request: Request):
        body = await request.json()
        return await engine._unregister(
            body["org_id"], body["model_id"], body.get("expected_generation")
        )

    @app.post("/lease")
    async def renew_lease(request: Request):
        body = await request.json()
        leases.renew(body.get("generation_id"))
        return {"ok": True}

    @app.post("/abort")
    async def abort(request: Request):
        body = await request.json()
        if body["generation_id"] in active:
            await engine.engine.abort(body["generation_id"])
        return {"ok": True}

    @asynccontextmanager
    async def admission(body):
        generation_id = body.get("generation_id")
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("generation id is required")
        lane = canary_slots if _is_canary(body) else slots
        await _acquire(lane, waiting)
        try:
            if generation_id in active:
                raise ValueError("generation id is already running")
            await leases.check(generation_id)
            active.add(generation_id)
            watcher = asyncio.create_task(
                leases.watch(generation_id, asyncio.current_task(), engine.engine.abort)
            )
            try:
                async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
                    yield (
                        body["payload"],
                        body.get("record"),
                        body.get("expected_checkpoint"),
                        generation_id,
                    )
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
                active.discard(generation_id)
                leases.finish(generation_id)
        finally:
            lane.release()

    @app.post("/generate")
    async def generate(request: Request):
        body = await request.json()
        async with admission(body) as args:
            task = asyncio.create_task(engine._generate(*args))
            try:
                while not task.done():
                    if await request.is_disconnected():
                        raise asyncio.CancelledError
                    await asyncio.wait({task}, timeout=0.25)
                return await task
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

    @app.post("/stream")
    async def stream(request: Request):
        body = await request.json()

        async def events():
            try:
                async with admission(body) as args:

                    async def check_lease():
                        await leases.check(args[-1])

                    generator = engine._stream_generate(*args, pre_generate_check=check_lease)
                    try:
                        async for event in generator:
                            yield json.dumps(event, allow_nan=False) + "\n"
                    finally:
                        await generator.aclose()
            except ValueError as exc:
                yield json.dumps({"lambda_error": "value_error", "message": str(exc)}) + "\n"
            except TimeoutError:
                yield json.dumps({"lambda_error": "timeout"}) + "\n"
            except Exception:
                yield json.dumps({"lambda_error": "engine_error"}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return app


def main():
    import uvicorn

    engine = LambdaWorker()
    engine.base_model = os.environ["FLASH_LAMBDA_MODEL"]
    app = create_app(engine, os.environ["FLASH_LAMBDA_TOKEN"])
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        ssl_keyfile="/run/flash/key.pem",
        ssl_certfile="/run/flash/cert.pem",
        access_log=False,
        timeout_keep_alive=WORKER_KEEPALIVE_SECONDS,
        timeout_graceful_shutdown=REQUEST_TIMEOUT_SECONDS,
    )


if __name__ == "__main__":
    main()
