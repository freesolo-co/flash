"""The vLLM multi-LoRA engine implementation for the Modal serving app, plus its pure helpers.

``_LoraEngineImpl`` is the non-Modal base that ``modal_app._build_engine`` wraps per GPU tier.
This stays import-light: importing it triggers no Modal registration, and vllm/transformers remain
lazy inside engine methods; only pure serving support modules are imported at module scope.
"""

import asyncio
import inspect
import math
import os
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from functools import cached_property
from pathlib import Path
from typing import Any

from flash.content.processor import processor_template_kwargs
from flash.content.structured_options import vllm_structured_kwargs

# Adapter-cache paths and token accounting live in engine_support.py, alongside
# _RESERVED_CHAT_TEMPLATE_KWARGS (the apply_chat_template args a caller must never re-supply) and
# the vllm build probes engine_boot uses.
from flash.content.thinking import messages_for_chat_template
from flash.serve.app.progress import boot_elapsed_seconds
from flash.serve.contract.provenance import engine_adapter_name, record_key
from flash.serve.request.tool_calls import (
    detached_template_messages,
)
from flash.serving.src.engine.lora_entries import _LoraEntry, cached_lora_request, entries_for
from flash.serving.src.engine.model_config import (
    engine_overrides_for,
    gpu_for,
    image_limit_for,
    immutable_serving_revisions,
    supports_image_input,
    tokenizer_model_for,
    tool_parser_for,
)
from flash.serving.src.engine.reasoning_usage import reasoning_token_ids
from flash.serving.src.engine.snapshot import (
    RESTORED,
    UNSNAPSHOTTED,
    WORKER_EXTENSION,
    snapshot_boot_kind,
    watch_restored_replica,
)
from flash.serving.src.engine.support import (
    _adapter_cache_path,
    _adapter_cache_ready,
    _adapter_source_cache_dir,
    _adapter_source_ident,
    _assert_source_cache_containment,
    _engine_is_dead,
    enforce_expected_checkpoint,
)
from flash.serving.src.engine.text_tokenizer import TextPromptTokenizer


class _LoraEngineImpl(TextPromptTokenizer):
    """Implementation of one vLLM multi-LoRA engine for a base model.

    Plain base class: the GPU is chosen per base model (see ``model_config.gpu_for``), and Modal
    fixes a class's GPU at decoration time, so ``_build_engine`` wraps this in one ``@app.cls`` per
    distinct GPU tier and the router dispatches each base model to its tier's class. The Modal
    entrypoints (load/register/generate/stream_generate/unregister/health) live on the thin per-tier
    subclass and forward to the ``_``-prefixed methods here."""

    base_model: str  # set by the per-GPU Modal subclass via modal.parameter()

    @cached_property
    def _reasoning_usage_token_ids(self) -> tuple[int, int]:
        # Two constant-time lookups, once per engine, before its first thinking request.
        return reasoning_token_ids(self.reasoning_parser, self.tokenizer)

    def _replica_identifier(self) -> str:
        replica_id = getattr(self, "_replica_id", None)
        if replica_id is None:
            replica_id = uuid.uuid4().hex
            self._replica_id = replica_id
        return replica_id

    def _init_replica_state(self) -> None:
        """Fresh per-replica identity, settings and adapter state (re-run on every snapshot restore)."""
        from flash.serving.src.store import settings as cfg
        from flash.serving.src.store.registry import AdapterRegistry
        from flash.serving.src.store.settings import ADAPTER_CACHE_DIR, Settings

        self._replica_id = uuid.uuid4().hex
        self._replica_in_flight_requests = 0
        self._replica_inputs_seen = 0
        self._replica_generations_finished = 0
        self._replica_first_request_pending = True
        self._replica_boot_duration_seconds = None
        self.settings = Settings()
        self.registry = AdapterRegistry()
        self._adapter_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._adapter_locks_guard = asyncio.Lock()
        self._source_locks: dict[tuple[str, str, str, str, str | None], asyncio.Lock] = {}
        self._source_locks_guard = asyncio.Lock()
        self._source_paths: dict[tuple[str, str, str, str, str | None], Path] = {}
        self._lora_entries: dict[tuple[str, str], _LoraEntry] = {}
        self._prompt_token_cache: OrderedDict[tuple[str, str], tuple[int, ...]] = OrderedDict()
        self._prompt_cache_size = cfg.PROMPT_TOKEN_CACHE_SIZE
        ADAPTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    async def _load(self, *, snapshot: bool = False) -> None:
        # async so the engine's first use runs on the same event
        # loop that serves requests. A one-off asyncio.run() here would bind vLLM's AsyncLLMEngine
        # to a loop that's then closed, breaking generate() on the real serving loop.
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        from flash.serving.src.engine.boot import load_engine_config
        from flash.serving.src.store import settings as cfg

        self._init_replica_state()
        self.processor, self.tokenizer, _overrides, kwargs = load_engine_config(
            self.base_model,
            self.settings,
            cfg,
            overrides=getattr(self, "engine_overrides", None),
        )
        if snapshot:
            kwargs.update(enable_sleep_mode=True, worker_extension_cls=WORKER_EXTENSION)
        self._loaded_engine_overrides = _overrides
        # Cloning the Rust tokenizer can hold the GIL for seconds, even in a
        # worker thread. Finish it before readiness so the first request cannot
        # starve the stream's control-lease watcher (or other admitted requests).
        self._token_prefix_cache()
        self.reasoning_parser = kwargs.get("reasoning_parser")
        self.__dict__.pop("_reasoning_usage_token_ids", None)
        self.tool_parser = tool_parser_for(self.base_model)
        from flash.serving.src.engine.engine_stats import EngineStats

        # vLLM's own loggers stay off (DISABLE_LOG_STATS); this one only keeps the latest
        # scheduler stats for /health (KV-cache use, queue, prefix cache, preemptions).
        self.engine_stats = EngineStats()
        try:
            self.engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(**kwargs), stat_loggers=[self.engine_stats.factory]
            )
        except Exception as exc:
            # a fast weight loader must never keep the engine down: retry once with vLLM's
            # default. The failed EngineCore has exited by now, so its GPU memory is released.
            if kwargs.get("load_format", "auto") == "auto":
                raise
            print(
                f"serving: load_format={kwargs.pop('load_format')!r} failed ({exc!r}); "
                "retrying with vLLM's default loader",
                flush=True,
            )
            self.engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(**kwargs), stat_loggers=[self.engine_stats.factory]
            )
        from flash.serving.src.engine.warmup import warmup, warmup_images

        await warmup(self.engine, self.tokenizer, int(kwargs.get("max_num_seqs", 8)))
        if supports_image_input(self.base_model) and getattr(self, "processor", None) is not None:
            await warmup_images(self)
        if snapshot:
            # The task that takes the snapshot; a restored container runs under another one.
            self._snapshot_task_id = os.environ.get("MODAL_TASK_ID")
            # Snapshot without KV cache: weights to host memory, KV and prefix cache dropped.
            await self.engine.collective_rpc("flash_hybrid_kv_wake")
            await self.engine.sleep(level=1)
            return
        # No in-engine kernel-patching hook runs here (2026-07-05 35B outage post-mortem): under
        # vLLM V1 the model executes in a SEPARATE EngineCore process, so patching this process's
        # vLLM classes never reaches the running model — and a prior attempt's extra CUDA context +
        # GPU self-tests in this process stole the post-init headroom EngineCore needs for
        # FlashInfer's first-request decode-workspace allocation, OOM-killing the 35B engine on its
        # first request. Any future in-engine kernel work must patch INSIDE EngineCore (a vLLM
        # plugin/worker extension) and be gated behind a real-GPU canary that runs a real generation,
        # not just engine warmup.
        #
        # Self-healing liveness. vLLM V1 runs the model in a SEPARATE EngineCore worker process; if
        # that process dies (e.g. an OOM under load, or a bad build that first-request-OOMs), the
        # AsyncLLM in THIS process is permanently unusable — every later request raises
        # EngineDeadError. Modal has no per-method liveness probe, so a container with a dead engine
        # would otherwise stay in rotation serving fast 500s indefinitely (exactly the 2026-07-06
        # regression: a dead 35B container looped EngineDeadError 500s until a human redeployed). A
        # background monitor detects the death and drains this container. subsequent demand starts a
        # fresh engine instead of leaving a permanently dead container in rotation.
        self._self_heal_triggered = False
        self._liveness_task = asyncio.create_task(self._liveness_monitor())
        try:
            self._replica_boot_duration_seconds = boot_elapsed_seconds()
        except Exception:
            # capacity telemetry is observational and must never make a healthy replica fail.
            self._replica_boot_duration_seconds = None

    async def _restore_from_snapshot(self) -> None:
        """Wake a restored (or just-snapshotted) engine with fresh per-replica state."""
        import time

        from huggingface_hub.utils import close_session

        boot_kind = snapshot_boot_kind(getattr(self, "_snapshot_task_id", None))
        started = time.monotonic()
        close_session()  # keep-alive connections pooled before the snapshot are dead
        self._init_replica_state()
        await self.engine.wake_up()
        await self._prove_generation()
        self._self_heal_triggered = False
        self._liveness_task = asyncio.create_task(self._liveness_monitor())
        woke = time.monotonic() - started
        self._replica_boot_kind = boot_kind
        if boot_kind == RESTORED:
            self._replica_boot_duration_seconds = woke
            message = f"restored from memory snapshot in {woke:.1f}s"
        else:
            # This container paid the full boot; report it, not just the wake.
            try:
                self._replica_boot_duration_seconds = boot_elapsed_seconds()
            except Exception:
                self._replica_boot_duration_seconds = None
            took = self._replica_boot_duration_seconds
            booted = f" in {took:.1f}s" if took is not None else ""
            if boot_kind == UNSNAPSHOTTED:
                message = f"booted without a memory snapshot{booted} (woke in {woke:.1f}s)"
            else:
                message = f"built a memory snapshot{booted} (woke in {woke:.1f}s)"
        self._restore_guard_task = asyncio.create_task(watch_restored_replica(self))
        print(f"serving: {self.base_model} {message}", flush=True)

    def _note_input(self) -> None:
        self._replica_inputs_seen = getattr(self, "_replica_inputs_seen", 0) + 1

    def _note_generation_succeeded(self) -> None:
        """Restore probation passes on a completed generation, not a failed or cancelled one."""
        self._replica_generations_finished = getattr(self, "_replica_generations_finished", 0) + 1

    async def _prove_generation(self) -> None:
        """One greedy token: weights, CUDA graphs and KV cache must all work after wake."""
        from vllm import SamplingParams

        request_id = "restore-" + uuid.uuid4().hex
        prompt = {"prompt_token_ids": [self.tokenizer.eos_token_id or 0] * 8}
        params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
        stream = self.engine.generate(prompt, params, request_id)
        finished = False
        try:
            async for output in stream:
                finished = output.finished
        finally:
            await stream.aclose()
            if not finished:
                await self.engine.abort(request_id)
        if not finished:
            raise RuntimeError("engine restored from snapshot did not finish a generation")

    async def _shutdown(self) -> None:
        """Finish background tasks on their serving loop before Modal closes it."""
        for name in ("_liveness_task", "_restore_guard_task"):
            task = getattr(self, name, None)
            if task is not None:
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5.0)
                setattr(self, name, None)
        engine = getattr(self, "engine", None)
        if engine is None:
            return
        handler = getattr(engine, "output_handler", None)
        try:
            # vLLM 0.23's synchronous shutdown bounds EngineCore teardown and
            # schedules output-handler cancellation; it does not await that task.
            engine.shutdown(timeout=10.0)
        finally:
            if handler is not None:
                handler.cancel()
                await asyncio.wait_for(asyncio.gather(handler, return_exceptions=True), timeout=5.0)
        self.engine = None

    def _admit_generation(self) -> dict[str, Any]:
        """record honest process-local demand at request admission."""

        try:
            if not hasattr(self, "_replica_in_flight_requests"):
                return {}
            requests = max(0, int(self._replica_in_flight_requests)) + 1
            self._replica_in_flight_requests = requests
            freshly_booted = bool(getattr(self, "_replica_first_request_pending", False))
            self._replica_first_request_pending = False
            snapshot: dict[str, Any] = {
                "replica_in_flight_requests_at_admission": requests,
                "replica_freshly_booted": freshly_booted,
            }
            boot_duration = getattr(self, "_replica_boot_duration_seconds", None)
            if isinstance(boot_duration, (int, float)) and not isinstance(boot_duration, bool):
                normalized_boot_duration = float(boot_duration)
                if math.isfinite(normalized_boot_duration) and normalized_boot_duration >= 0:
                    snapshot["replica_boot_duration_seconds"] = normalized_boot_duration
            return snapshot
        except Exception:
            # capacity telemetry is observational and must never reject inference.
            return {}

    def _release_generation(self) -> None:
        """release process-local demand without raising into inference cleanup."""

        try:
            if not hasattr(self, "_replica_in_flight_requests"):
                return
            requests = int(self._replica_in_flight_requests) - 1
            self._replica_in_flight_requests = max(0, requests)
        except Exception:
            # a broken counter must not replace a successful generation with an error.
            self._replica_in_flight_requests = 0

    def _engine_dead(self) -> bool:
        """Instance-bound view of :func:`_engine_is_dead` for the live engine."""
        return _engine_is_dead(getattr(self, "engine", None))

    def _self_heal_if_dead(self, reason: str) -> None:
        """Drain a dead engine container so later demand can start a fresh one.

        The first caller, either a failing request or the liveness monitor, wins. Later calls are
        no-ops.
        """
        if getattr(self, "_self_heal_triggered", False) or not self._engine_dead():
            return
        self._self_heal_triggered = True
        print(
            f"serving: EngineCore dead on {self.base_model} ({reason}); draining container so "
            "subsequent demand starts a healthy engine",
            flush=True,
        )
        try:
            # stop pulling new inputs and let in-flight ones return cleanly before the container exits.
            # subsequent demand starts the replacement without severing active connections.
            from modal.experimental import stop_fetching_inputs

            stop_fetching_inputs()
        except Exception:  # fall back to a hard exit if the graceful API is unavailable
            os._exit(1)

    async def _liveness_monitor(self) -> None:
        """Poll EngineCore liveness so a dead container is recycled even when no request arrives to
        surface the death. Cheap: a boolean property check every few seconds."""
        try:
            while True:
                await asyncio.sleep(5.0)
                if self._engine_dead():
                    self._self_heal_if_dead("liveness monitor")
                    return
        except asyncio.CancelledError:  # container shutting down — let it stop
            raise
        except Exception:  # a monitor bug must never take serving down
            return

    async def _adapter_lock(self, adapter_key: tuple[str, str]) -> asyncio.Lock:
        async with self._adapter_locks_guard:
            lock = self._adapter_locks.get(adapter_key)
            if lock is None:
                lock = asyncio.Lock()
                self._adapter_locks[adapter_key] = lock
            return lock

    async def _source_lock(self, record: Any) -> asyncio.Lock:
        ident = _adapter_source_ident(record)
        async with self._source_locks_guard:
            lock = self._source_locks.get(ident)
            if lock is None:
                lock = asyncio.Lock()
                self._source_locks[ident] = lock
            return lock

    def _entries(self) -> dict[tuple[str, str], _LoraEntry]:
        return entries_for(self)

    async def _evict_loaded_lora(self, adapter_key: tuple[str, str]) -> None:
        entries = self._entries()
        if (entry := entries.get(adapter_key)) is None:
            return
        if entry.state == "reserved":
            entries.pop(adapter_key)
            return
        entries[adapter_key] = _LoraEntry(entry.source_ident, entry.lora_request, "unconfirmed")
        remove = getattr(self.engine, "remove_lora", None)
        if remove is None:
            raise RuntimeError("vLLM cannot confirm LoRA removal")
        result = remove(entry.lora_request.lora_int_id)
        if inspect.isawaitable(result):
            await result
        # vLLM returns False when the adapter is already absent (e.g. CPU LRU eviction).
        # Either boolean confirms absence; only an exception leaves removal uncertain.
        entries.pop(adapter_key)

    async def _add_lora_locked(self, record: Any, path: Path) -> None:
        adapter_key = record_key(record)
        entries = self._entries()
        lora_request = self._cached_lora_request_locked(record, path)
        was_reserved = entries[adapter_key].state == "reserved"
        try:
            added = await self.engine.add_lora(lora_request)
        except Exception:
            if was_reserved:
                entries.pop(adapter_key)
            raise
        if added is False and was_reserved:
            entries.pop(adapter_key)
            raise RuntimeError("vLLM rejected a new LoRA registration")
        entry = entries[adapter_key]
        entries[adapter_key] = _LoraEntry(entry.source_ident, lora_request, "loaded")

    async def _ensure_adapter_local_locked(self, record: Any) -> Path:
        # Download body; caller must already hold self._adapter_lock(record_key(record)).
        import anyio

        from flash.serving.src.engine.hub import download_adapter, download_retry_delay
        from flash.serving.src.store.settings import ADAPTER_CACHE_DIR

        local_dir = _adapter_source_cache_dir(ADAPTER_CACHE_DIR, record)
        subfolder = getattr(record, "subfolder", None)
        cached_path = _adapter_cache_path(local_dir, subfolder)
        # Retry uncertain removal before reusing an ID, including when local files are current.
        # Also evict a changed source before local_path() clears its stale path identity.
        adapter_key = record_key(record)
        entry = self._entries().get(adapter_key)
        if (
            entry is not None and entry.state == "unconfirmed"
        ) or self.registry.local_path_is_stale(record):
            await self._evict_loaded_lora(adapter_key)
        path = self.registry.local_path(record)
        if path is not None:
            _assert_source_cache_containment(local_dir, path)
            # TTFT: this is the STEADY-STATE hit for an already-downloaded adapter, on the path of
            # every generation. _adapter_cache_ready stats + iterdirs the adapter directory, and here
            # that directory lives on a NETWORK-backed Modal Volume, so the syscalls can block far
            # longer than the local-disk floor. Off the event loop it can't stall co-resident requests.
            if await asyncio.to_thread(_adapter_cache_ready, path):
                return path

        source_ident = _adapter_source_ident(record)
        source_lock = await self._source_lock(record)
        async with source_lock:
            path = self.registry.local_path(record)
            if path is not None:
                _assert_source_cache_containment(local_dir, path)
                if _adapter_cache_ready(path):
                    return path
            if cached := self._source_paths.get(source_ident):
                _assert_source_cache_containment(local_dir, cached)
                if _adapter_cache_ready(cached):
                    self.registry.set_local_path(record, cached)
                    return cached
                self._source_paths.pop(source_ident, None)

            local_dir.parent.mkdir(parents=True, exist_ok=True)
            repo_type = getattr(record, "repo_type", "model") or "model"
            if _adapter_cache_ready(cached_path):
                self._source_paths[source_ident] = cached_path
                self.registry.set_local_path(record, cached_path)
                return cached_path
            # Never delete an incomplete source directory: the cache may be shared by several
            # hosts, where a peer is still downloading it or already serves it from a memory map
            # (deleting its file raises SIGBUS in that peer's EngineCore). The download below
            # completes the directory, keeping files that are already correct.

            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    downloaded = await anyio.to_thread.run_sync(
                        lambda: download_adapter(
                            repo_id=record.repo_id,
                            repo_type=repo_type,
                            revision=record.artifact_revision,
                            local_dir=str(local_dir),
                            token=self.settings.hf_api_key,
                            subfolder=subfolder,
                        )
                    )
                    downloaded_root = Path(downloaded)
                    # Cheap local stat guarding a path escape, on a path the download above
                    # already materialized; not worth an extra thread hop.
                    if downloaded_root.resolve() != local_dir.resolve():  # noqa: ASYNC240
                        raise RuntimeError("snapshot download escaped its exact-SHA source cache")
                    path = _adapter_cache_path(local_dir, subfolder)
                    if not _adapter_cache_ready(path):
                        raise RuntimeError(
                            f"downloaded adapter cache is incomplete: {path} has no "
                            "non-empty adapter_model tensor file"
                        )
                    self._source_paths[source_ident] = path
                    self.registry.set_local_path(record, path)
                    return path
                except Exception as exc:  # Artifact-storage/network errors are often transient
                    last_exc = exc
                    if attempt == 2:
                        break
                    await asyncio.sleep(download_retry_delay(exc, attempt))

            assert last_exc is not None
            raise last_exc

    def _cached_lora_request_locked(self, record: Any, path: Path) -> Any:
        return cached_lora_request(self, record, path)

    def _loaded_lora_request_locked(self, record: Any) -> Any | None:
        """Steady-state hit: vLLM already holds exactly this adapter source.

        Every checkpoint request runs under the per-adapter lock, and the full path re-verifies the
        adapter directory with stat/iterdir calls on a network-backed Modal Volume. Repeating that
        scan per request serialized concurrent requests for one checkpoint behind filesystem
        latency (~3.5 s per queued request under load), while base-model requests never take this
        lock. Once the entry is loaded from the same source and the registry's local path is still
        current, the scan cannot change the answer. Any other state, including a changed source,
        an unconfirmed removal, or a stale or missing local path, takes the full path.
        """
        entry = self._entries().get(record_key(record))
        if (
            entry is None
            or entry.state != "loaded"
            or entry.source_ident != _adapter_source_ident(record)
            or self.registry.local_path_is_stale(record)
            or self.registry.local_path(record) is None
        ):
            return None
        return entry.lora_request

    def _loaded_lora_request_unlocked(self, forwarded: Any) -> tuple[Any, Any] | None:
        """Lock-free steady-state hit, taken before the per-adapter lock.

        Only when the forwarded record is exactly the registry's current ready checkpoint (so the
        locked path's upsert would be a no-op) and vLLM already holds that source. The check has
        no await, so it cannot interleave with an unregister or redeploy: those change the
        registry or mark the entry unconfirmed synchronously under the lock before awaiting
        anything, and the locked path never held the lock across generation either.
        """
        current = self.registry.get(*record_key(forwarded))
        if current is None or current.status != "ready" or not current.is_checkpoint:
            return None
        if not forwarded.created_at:  # upsert keeps the existing created_at
            forwarded = forwarded.model_copy(update={"created_at": current.created_at})
        if forwarded != current:
            return None
        loaded = self._loaded_lora_request_locked(current)
        return None if loaded is None else (loaded, current)

    async def _lora_request(
        self, model_id: str, record_dict: dict[str, Any] | None = None
    ) -> tuple[Any, Any]:
        """Resolve (LoRARequest, record) for ``model_id`` under the adapter lock.

        Returns the RESOLVED record alongside the request so the caller can bind the prompt's
        thinking default to the SAME record the weights came from — a later registry re-read could
        observe a different record after a concurrent same-id redeploy (see
        ``_effective_chat_template_kwargs``).
        """
        from flash.serving.src.io.schemas import AdapterRecord

        if record_dict is None:
            raise ValueError("tenant-scoped adapter resolution requires the forwarded record")
        forwarded = AdapterRecord.model_validate(record_dict)
        if forwarded.model_id != model_id:
            raise ValueError("forwarded adapter record does not match the requested checkpoint")
        if forwarded.serve_base_model:
            self.registry.upsert(forwarded)
            return None, forwarded
        if (hit := self._loaded_lora_request_unlocked(forwarded)) is not None:
            return hit
        adapter_key = record_key(forwarded)
        # lock across read + download so a concurrent unregister can't slip in between.
        lock = await self._adapter_lock(adapter_key)
        async with lock:
            self.registry.upsert(forwarded)
            record = self.registry.get(*adapter_key)
            if record is None or record.status != "ready":
                raise ValueError(f"Unknown adapter id on {self.base_model}: {model_id}")
            if not record.serve_base_model and not record.is_checkpoint:
                raise ValueError(f"Unknown adapter id on {self.base_model}: {model_id}")
            loaded = self._loaded_lora_request_locked(record)
            if loaded is not None:
                return loaded, record
            path = await self._ensure_adapter_local_locked(record)
            lora_request = self._cached_lora_request_locked(record, path)
            # first-use loading must enter the same lifecycle as explicit registration so
            # undeploy removes the adapter from vllm as well as our registry.
            if self._entries()[adapter_key].state == "reserved":
                await self._add_lora_locked(record, path)
            return lora_request, record

    def _structured_outputs_state(
        self,
        payload: Any,
        record: Any,
        enable_thinking: bool,
        *,
        spec: dict[str, Any] | None = None,
    ) -> tuple[Any, bool | None, dict[str, Any] | None]:
        """Resolve fresh request-local grammar params and reasoning state.

        ``spec`` is a forced tool_choice's grammar, used in place of caller or adapter outputs.
        """
        subject = "a required or named tool_choice with thinking enabled requires"
        if spec is None:
            subject = "structured outputs with thinking enabled require"
            request_spec = getattr(payload, "structured_outputs", None)
            spec = request_spec if request_spec is not None else record.structured_outputs
        if not spec:
            return None, None, None

        if enable_thinking:
            if self.reasoning_parser is None:
                raise ValueError(f"{subject} a parser-enabled base model")
            if not getattr(payload, "messages", None):
                raise ValueError(f"{subject} messages; raw prompt reasoning state is ambiguous")

        from vllm.sampling_params import StructuredOutputsParams

        try:
            params = StructuredOutputsParams(**vllm_structured_kwargs(spec))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid structured outputs spec {spec!r}: {exc}") from exc

        parser_kwargs = None
        if self.reasoning_parser is not None:
            parser_kwargs = {
                "chat_template_kwargs": self._effective_chat_template_kwargs(
                    payload, enable_thinking
                )
            }
        return params, not enable_thinking, parser_kwargs

    async def _prepare_prompt_input(
        self, payload: Any, thinking_default: bool | None = None
    ) -> dict[str, Any]:
        # imported lazily so `modal deploy` (which imports this module on a pillow-free
        # runner) does not require pillow; the remote image installs pillow from pyproject.
        from flash.serving.src.io.multimodal import (
            MultimodalRequestError,
            has_image_blocks,
            prepare_multimodal_request,
        )

        if not has_image_blocks(getattr(payload, "messages", None)):
            return await self._prompt_input(payload, thinking_default)
        processor = getattr(self, "processor", None)
        if not supports_image_input(self.base_model) or processor is None:
            raise MultimodalRequestError(
                "image input requires an initialized processor on an image-capable engine"
            )
        template_messages, images = await asyncio.to_thread(
            prepare_multimodal_request,
            payload.messages,
            image_limit=image_limit_for(self.base_model),
        )
        try:
            # Stays INSIDE the try: _effective_chat_template_kwargs raises on a missing thinking
            # default, and the decoded images above must still be closed on that path.
            ctk = self._effective_chat_template_kwargs(payload, thinking_default)
            # Same head-of-line reason as the text path: rendering an image chat template is jinja
            # over the message list, and its sibling image decode above already runs off-loop.
            rendered = await asyncio.to_thread(
                lambda: processor.apply_chat_template(
                    messages_for_chat_template(detached_template_messages(template_messages)),
                    tokenize=False,
                    add_generation_prompt=True,
                    **processor_template_kwargs(processor, ctk),
                )
            )
        except BaseException:
            for image in images:
                image.close()
            raise
        if not isinstance(rendered, str):
            for image in images:
                image.close()
            raise MultimodalRequestError("image processor chat template did not return text")
        image_data: Any = images[0] if len(images) == 1 else images
        return {"prompt": rendered, "multi_modal_data": {"image": image_data}}

    @staticmethod
    def _close_prompt_images(prompt_input: dict[str, Any]) -> None:
        image_data = (prompt_input.get("multi_modal_data") or {}).get("image")
        images = image_data if isinstance(image_data, list) else [image_data]
        for image in images:
            close = getattr(image, "close", None)
            if close is not None:
                close()

    async def _register(
        self,
        record_dict: dict[str, Any],
        deployment_generation: str | None = None,
    ) -> dict[str, Any]:
        """Download + register an adapter into this engine's cache."""
        from flash.serving.src.io.schemas import AdapterRecord

        record = AdapterRecord.model_validate(record_dict).model_copy(
            update={"deployment_generation": deployment_generation}
        )
        if record.serve_base_model:
            self.registry.upsert(record, revive=True)
            return {"ok": True, "model_id": record.model_id, "base_model": self.base_model}
        if not record.is_checkpoint:
            raise ValueError("only immutable checkpoints can be registered")
        lock = await self._adapter_lock(record_key(record))
        async with lock:  # _locked variant: we hold the lock (the public one would deadlock)
            path = await self._ensure_adapter_local_locked(record)
            await self._add_lora_locked(record, path)
            self.registry.upsert(record, revive=True)
        return {"ok": True, "model_id": record.model_id, "base_model": self.base_model}

    @staticmethod
    def _lora_request_attestation(record: Any, lora_request: Any) -> str | None:
        """attest the exact tenant-scoped permanent checkpoint loaded by the engine.

        The opaque engine name binds the owning organization and checkpoint id. Returning the
        checkpoint lets the router verify that generation used the authorized binding rather than
        trusting only the request payload.
        """
        if not record.is_checkpoint:
            return None
        if lora_request is None:
            raise RuntimeError("immutable adapter resolved without a LoRARequest")
        if lora_request.lora_name != engine_adapter_name(*record_key(record)):
            raise RuntimeError("immutable adapter resolved to a mismatched LoRARequest")
        return record.model_id

    def _enforce_expected_checkpoint(self, record: Any, expected_checkpoint: str | None) -> str:
        return enforce_expected_checkpoint(record, expected_checkpoint)

    async def _generate(
        self,
        payload_dict: dict[str, Any],
        record_dict: dict[str, Any] | None = None,
        expected_checkpoint: str | None = None,
        generation_id: str | None = None,
    ) -> dict[str, Any]:
        from flash.serving.src.engine.generation import generate

        capacity = self._admit_generation()
        try:
            result = await generate(
                self,
                payload_dict,
                record_dict,
                expected_checkpoint,
                generation_id,
                capacity,
            )
            self._note_generation_succeeded()
            return result
        finally:
            self._release_generation()

    async def _stream_generate(
        self,
        payload_dict: dict[str, Any],
        record_dict: dict[str, Any] | None = None,
        expected_checkpoint: str | None = None,
        generation_id: str | None = None,
        *,
        pre_generate_check: Callable[[], Awaitable[None]] | None = None,
        resume: dict[str, Any] | None = None,
        migrate_check: Callable[[], bool] | None = None,
    ):
        from flash.serving.src.engine.generation import stream_generate

        capacity = self._admit_generation()
        stream = stream_generate(
            self,
            payload_dict,
            record_dict,
            expected_checkpoint,
            generation_id,
            capacity,
            pre_generate_check=pre_generate_check,
            resume=resume,
            migrate_check=migrate_check,
        )
        try:
            async for event in stream:
                # The stream consumer closes this generator once it has the final event.
                if isinstance(event, dict) and event.get("type") == "final":
                    self._note_generation_succeeded()
                yield event
        finally:
            try:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
            finally:
                self._release_generation()

    async def _unregister(
        self,
        org_id: str,
        model_id: str,
        expected_generation: str | None = None,
    ) -> dict[str, Any]:
        # undeploy under the tenant-scoped lock so sibling organizations cannot interfere.
        adapter_key = (org_id, model_id)
        lock = await self._adapter_lock(adapter_key)
        async with lock:
            current = self.registry.get(org_id, model_id)
            if current is None:
                from flash.serving.src.store.undeploy import get_authoritative

                current = await get_authoritative(org_id, model_id)
                if current is None:
                    return {"ok": True, "removed": None, "base_model": self.base_model}
                # durable disable clears the generation. a ready or loading row means this
                # cleanup lost to a redeploy, even if this replica has never seen the adapter.
                stale = current.status == "ready" or current.deployment_generation is not None
            else:
                stale = (
                    current.deployment_generation is not None
                    if expected_generation is None
                    else current.deployment_generation != expected_generation
                )
            if stale:
                return {
                    "ok": True,
                    "removed": None,
                    "skipped_stale_generation": True,
                    "base_model": self.base_model,
                }
            # use the disabled row's timestamp, not wall-clock cleanup time: a concurrent
            # redeploy after the lookup must be able to supersede this tombstone.
            self.registry.upsert(current)
            self.registry.remove(org_id, model_id)
            await self._evict_loaded_lora(adapter_key)
        return {"ok": True, "removed": model_id, "base_model": self.base_model}

    def _health(self) -> dict[str, Any]:
        cuda_available: bool | None = None
        device_name: str | None = None
        try:
            import torch

            cuda_available = torch.cuda.is_available()
            if cuda_available:
                device_name = torch.cuda.get_device_name(0)
        except Exception:  # health should still return if torch probing fails
            pass

        from flash.serve.runtime.gdn_prefill import DEFAULT_GDN_PREFILL_BACKEND
        from flash.serving.src.store import settings as cfg

        _ov = getattr(self, "_loaded_engine_overrides", None) or engine_overrides_for(
            self.base_model
        )
        _served_model = _ov.get("serve_model_id") or self.base_model
        _revisions = {
            **immutable_serving_revisions(self.base_model),
            **{
                key: _ov[key]
                for key in ("model_revision", "tokenizer_revision", "processor_revision")
                if _ov.get(key)
            },
        }
        _tokenizer_model = tokenizer_model_for(self.base_model)
        _processor_model = _tokenizer_model if supports_image_input(self.base_model) else None
        _immutable_identity = (
            {
                "model": {
                    "repo": _served_model,
                    "revision": _revisions.get("model_revision"),
                },
                "tokenizer": {
                    "repo": _tokenizer_model,
                    "revision": _revisions.get("tokenizer_revision"),
                },
                "processor": (
                    {
                        "repo": _processor_model,
                        "revision": _revisions.get("processor_revision"),
                    }
                    if _processor_model is not None
                    else None
                ),
            }
            if _revisions
            else None
        )
        # Report real EngineCore liveness, not a static True: a V1 engine whose worker process died
        # still runs this container, so an unconditional ok:True masked the dead 35B tier during the
        # 2026-07-06 outage. ``start_all``/monitoring can now see the death, and the liveness monitor
        # recycles the container regardless. Read the engine directly (not via ``self._engine_dead``)
        # so ``_health`` stays callable on a degraded/partial ``self``.
        engine_dead = _engine_is_dead(getattr(self, "engine", None))
        return {
            "ok": not engine_dead,
            "engine_dead": engine_dead,
            "base_model": self.base_model,
            # The checkpoint this engine actually loaded, including any serving-specific repo.
            "served_model": _served_model,
            "immutable_identity": _immutable_identity,
            # Explicit overrides include None for BF16. Other serving repos hold FP8 weights,
            # which vLLM auto-detects even though the engine argument is None.
            "quantization": _ov.get(
                "quantization", "fp8" if _ov.get("serve_model_id") else cfg.QUANTIZATION
            ),
            # KV-cache dtype this engine was built with (FP8 for every base; a model may override).
            "kv_cache_dtype": _ov.get("kv_cache_dtype", cfg.KV_CACHE_DTYPE),
            "adapters": len(self.registry.list_ready()),
            # The GPU tier this engine class was ACTUALLY pinned to in _build_engine (a class
            # attribute on the per-tier subclass), preferred over re-deriving it from the base model
            # name so misrouting onto the wrong tier's class shows up here. Falls back to the
            # expected tier for the bare _LoraEngineImpl (no pinned class), which has no fixed GPU.
            "configured_gpu": getattr(self, "pinned_gpu", None) or gpu_for(self.base_model),
            "cuda_available": cuda_available,
            "device_name": device_name,
            "enable_prefix_caching": cfg.ENABLE_PREFIX_CACHING,
            "prompt_token_cache_size": getattr(
                self, "_prompt_cache_size", cfg.PROMPT_TOKEN_CACHE_SIZE
            ),
            "prompt_token_cache_entries": len(getattr(self, "_prompt_token_cache", {})),
            # Report the EFFECTIVE context limit this engine was built with, not the global default:
            # a per-model override (including the native Qwen 256k window) must be reflected here, or
            # health/monitoring misreports the limit vLLM actually serves.
            "max_model_len": _ov.get("max_model_len", cfg.MAX_MODEL_LEN),
            # The LoRA caps this engine was built with, so a re-bootstrap can be verified.
            "max_loras": _ov.get("max_loras", cfg.MAX_LORAS),
            "max_cpu_loras": _ov.get("max_cpu_loras", cfg.MAX_CPU_LORAS),
            "max_lora_rank": _ov.get("max_lora_rank", cfg.MAX_LORA_RANK),
            # The GDN prefill kernel requested from vLLM (boot.py pins Triton unless overridden).
            "gdn_prefill_backend": _ov.get("gdn_prefill_backend") or DEFAULT_GDN_PREFILL_BACKEND,
            # Latest vLLM scheduler stats (engine_stats.py); None before the engine is built.
            "engine_stats": (
                stats.snapshot() if (stats := getattr(self, "engine_stats", None)) else None
            ),
        }
