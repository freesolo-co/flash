"""The pool's asyncio side: sessions, seq-ordered request queues, futures and the clock loop.

All bookkeeping here runs on the event loop thread; all GPU work runs on one compute thread
(``run_compute``), so engine and tenant state are never touched concurrently. Each clock cycle
plans one segment per ready session (see :mod:`flash.pool.cycle`), runs it on the compute
thread, completes the finished requests, and hands sample requests to the sampler, which runs
them concurrently with later cycles. A session with samples in flight waits for them (and for
the trainer-side logprobs of the sampled tokens) before its next request runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from flash.pool.cycle import FINALIZE, Outcome, run_cycle
from flash.pool.usage import empty_usage

MAX_AHEAD = 1024
RETENTION_SECONDS = 3600


class PoolError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def request_id_for(session_id, seq_id):
    return hashlib.sha256(json.dumps([session_id, seq_id]).encode()).hexdigest()[:32]


def fingerprint(operation, arguments):
    raw = json.dumps({"operation": operation, "arguments": arguments}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Request:
    request_id: str
    session_id: str
    seq_id: int
    operation: str
    arguments: dict
    status: str = "pending"
    queue_state: str = "active"
    result: dict | None = None
    error: str | None = None
    usage: dict = field(default_factory=empty_usage)
    done_at: float | None = None
    event: asyncio.Event = field(default_factory=asyncio.Event)
    # sample finalization (internal FINALIZE requests only)
    prompt: list | None = None
    sequences: list | None = None
    original: Request | None = None

    def view(self):
        body = {"status": self.status, "queue_state": self.queue_state}
        if self.status == "done":
            body["result"] = self.result
        if self.status == "error":
            body["error"] = self.error
        if self.status != "pending":
            body["usage"] = self.usage
        return body


@dataclass
class PoolSession:
    session_id: str
    org_id: str
    spec: dict
    tenant: object
    next_seq: int = 1
    queue: dict = field(default_factory=dict)  # seq_id -> Request
    used: dict = field(default_factory=dict)  # seq_id -> (fingerprint, request_id)
    inflight: int = 0
    finalize: list = field(default_factory=list)
    state: str = "open"  # open | closing | deleted


class PoolScheduler:
    def __init__(self, engine, pager, ledger, *, worker_id, max_sessions=64):
        self.engine = engine
        self.pager = pager
        self.ledger = ledger
        self.worker_id = worker_id
        self.max_sessions = max_sessions
        self.sampler = None
        self.sessions = {}
        self.deleted = {}  # session_id -> org_id, so finished futures stay readable
        self.requests = {}
        self.cycle_ms = deque(maxlen=512)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flash-pool-gpu")
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self._loop_task = None
        self._lora_ids = 0
        self._tasks = set()
        self.cycles = 0

    # ---- lifecycle ------------------------------------------------------------------------

    async def run_compute(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self._executor, function, *args)

    async def start(self, sampler):
        self.sampler = sampler
        self._loop_task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._loop_task is not None:
            self._loop_task.cancel()
        if self.sampler is not None:
            await self.sampler.close()
        self._executor.shutdown(wait=False)

    def next_lora_id(self):
        self._lora_ids += 1
        return self._lora_ids

    def all_tenants(self):
        return [s.tenant for s in self.sessions.values()]

    # ---- sessions -------------------------------------------------------------------------

    async def create_session(self, spec):
        from flash.pool.sessions import build_tenant, validate_spec

        spec = validate_spec(spec, self.engine)
        session_id = spec["session_id"]
        if session_id in self.deleted:
            raise PoolError(409, "session was deleted; create a new session id")
        existing = self.sessions.get(session_id)
        if existing is not None:
            if existing.spec != spec:
                raise PoolError(409, "session id already exists with a different spec")
            return self.session_state(existing)
        async with self._lock:
            # rechecked under the lock: concurrent creations must not overfill the worker.
            if session_id in self.deleted:
                raise PoolError(409, "session was deleted; create a new session id")
            existing = self.sessions.get(session_id)
            if existing is not None:
                if existing.spec != spec:
                    raise PoolError(409, "session id already exists with a different spec")
                return self.session_state(existing)
            if len(self.sessions) >= self.max_sessions:
                raise PoolError(429, "worker is at its session capacity")
            tenant = await build_tenant(self, spec)
            session = PoolSession(session_id, spec["org_id"], spec, tenant)
            self.sessions[session_id] = session
        return self.session_state(session)

    def session_state(self, session):
        tenant = session.tenant
        return {
            "session_id": session.session_id,
            "state": "active" if tenant.location == "gpu" else f"paged_{tenant.location}",
            "step": tenant.step,
            "model_version": tenant.version,
            "next_seq_id": session.next_seq,
        }

    def session(self, session_id):
        session = self.sessions.get(session_id)
        if session is None:
            raise PoolError(410 if session_id in self.deleted else 404, "unknown session")
        return session

    async def delete_session(self, session_id, *, save=False):
        session = self.session(session_id)
        session.state = "closing"
        deadline = time.monotonic() + 600
        while True:
            # a cycle may launch samples right up to settling, so check under the lock and
            # wait for sampling and its finalization outside it.
            await self._lock.acquire()
            if not (session.inflight or session.finalize) or time.monotonic() >= deadline:
                break
            self._lock.release()
            self._wake.set()
            await asyncio.sleep(0.05)
        try:
            if session_id not in self.sessions:
                raise PoolError(410, "session deleted")
            checkpoint = None
            if save:
                checkpoint = await self._final_checkpoint(session)
            for request in list(session.queue.values()) + session.finalize:
                self._complete(Outcome(request, error="session deleted"), session)
            session.queue.clear()
            session.finalize.clear()
            tenant = session.tenant
            if tenant.sampler_lora_id is not None:
                await self.sampler.retire(tenant.sampler_lora_id, self.engine.sampler_dir(tenant))
            del self.sessions[session_id]
            self.deleted[session_id] = session.org_id
            await self.run_compute(_release, tenant)
        finally:
            self._lock.release()
        return {"session_id": session_id, "state": "deleted", "checkpoint": checkpoint}

    async def _final_checkpoint(self, session):
        from flash.pool import checkpoints

        tenant, engine = session.tenant, self.engine
        name = f"final-step-{tenant.step}-{int(time.time())}"
        directory = engine.checkpoint_dir(tenant) / name

        def save():
            self.pager.admit([tenant], self.all_tenants())
            if tenant.pending_backward:
                engine.zero_grad(tenant)
            metadata = {
                "session_id": tenant.session_id,
                "org_id": tenant.org_id,
                "step": tenant.step,
                "model_version": tenant.version,
                "name": name,
            }
            return checkpoints.save(engine, tenant, directory, metadata=metadata)

        metadata = await self.run_compute(save)
        uri = await asyncio.to_thread(
            checkpoints.publish,
            directory,
            org_id=tenant.org_id,
            session_id=tenant.session_id,
            name=name,
        )
        return {**metadata, "uri": uri}

    # ---- requests -------------------------------------------------------------------------

    def submit(self, session_id, seq_id, operation, arguments):
        session = self.session(session_id)
        if isinstance(seq_id, bool) or not isinstance(seq_id, int) or seq_id < 1:
            raise PoolError(400, "seq_id must be a positive integer")
        if not isinstance(operation, str) or not isinstance(arguments, dict):
            raise PoolError(400, "operation must be a string and arguments an object")
        digest = fingerprint(operation, arguments)
        used = session.used.get(seq_id)
        if used is not None:
            if used[0] != digest:
                raise PoolError(409, "seq_id already used for a different request")
            return used[1]
        if seq_id < session.next_seq:
            raise PoolError(409, "seq_id is behind the session's executed sequence")
        if seq_id >= session.next_seq + MAX_AHEAD:
            raise PoolError(429, f"seq_id is more than {MAX_AHEAD} ahead of the session")
        if session.state != "open":
            raise PoolError(409, "session is closing")
        if operation == FINALIZE:
            raise PoolError(400, "unknown operation")
        request = Request(
            request_id_for(session_id, seq_id), session_id, seq_id, operation, arguments
        )
        session.used[seq_id] = (digest, request.request_id)
        session.queue[seq_id] = request
        self.requests[request.request_id] = request
        self._wake.set()
        return request.request_id

    async def wait(self, request_id, seconds):
        request = self.requests.get(request_id)
        if request is None:
            raise PoolError(404, "unknown or expired request")
        if request.status == "pending" and seconds > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(request.event.wait(), seconds)
        return request

    def _complete(self, outcome, session):
        request = outcome.request
        if request.operation == FINALIZE:
            request = request.original  # the client-visible sample request
        request.usage = outcome.usage
        if outcome.error is not None:
            request.status, request.error = "error", outcome.error
        else:
            request.status, request.result = "done", outcome.result
        request.queue_state = "active"
        request.done_at = time.monotonic()
        # sampling that ran bills even if scoring it failed; nothing else bills on error.
        if request.status == "done" or request.operation == "sample":
            self.ledger.record(
                request.request_id, session.session_id, session.org_id, request.usage
            )
        request.event.set()

    # ---- the clock ------------------------------------------------------------------------

    def _plan(self):
        plan = []
        for session in sorted(self.sessions.values(), key=lambda s: s.tenant.last_used):
            if session.finalize:
                plan.append((session, list(session.finalize)))
                continue
            if session.inflight:
                continue
            requests, seq = [], session.next_seq
            while seq in session.queue:
                requests.append(session.queue[seq])
                seq += 1
            if requests:
                plan.append((session, requests))
        return plan

    async def _loop(self):
        while True:
            await self._wake.wait()
            self._wake.clear()
            try:
                busy = await self._cycle()
            except Exception as error:  # the clock never dies; the cycle's requests stay queued
                print(json.dumps({"flash_pool_cycle_error": type(error).__name__}), flush=True)
                await asyncio.sleep(1)
                busy = True
            if busy:
                self._wake.set()
            self._prune()

    async def _cycle(self):
        async with self._lock:
            plan = self._plan()
            if not plan:
                return False
            start = time.monotonic()
            result = await self.run_compute(run_cycle, self, plan)
            self.cycle_ms.append((time.monotonic() - start) * 1000)
            self.cycles += 1
            # bookkeeping stays under the lock: a deletion must not interleave with it.
            return await self._settle(plan, result)

    async def _settle(self, plan, result):
        for session in result.deferred:
            if not self.pager.fits(session.tenant):
                for request in self._head(session, plan):
                    self._complete(
                        Outcome(request, error="session exceeds the GPU adapter budget"), session
                    )
                    session.queue.pop(request.seq_id, None)
                continue
            for request in self._head(session, plan):
                request.queue_state = "paused_capacity"
        for session_id, requests in result.executed.items():
            session = self.sessions[session_id]
            for request in requests:
                if request.operation == FINALIZE:
                    session.finalize.remove(request)
                else:
                    session.queue.pop(request.seq_id, None)
                    session.next_seq = max(session.next_seq, request.seq_id + 1)
        for outcome in result.outcomes:
            session = self.sessions[outcome.request.session_id]
            if outcome.publish is not None:
                self._spawn(self._publish(outcome, session))
            else:
                self._complete(outcome, session)
        for lora_id, path in result.retired:
            await self.sampler.retire(lora_id, path)
        for job in result.samples:
            session = self.sessions[job.request.session_id]
            session.inflight += 1
            self._spawn(self._sample(job, session))
        if result.deferred:
            await asyncio.sleep(0.05)
        return bool(result.executed) or bool(result.deferred)

    @staticmethod
    def _head(session, plan):
        for planned, requests in plan:
            if planned is session:
                return requests
        return []

    def _spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _publish(self, outcome, session):
        from flash.pool import checkpoints

        directory, name = outcome.publish
        try:
            uri = await asyncio.to_thread(
                checkpoints.publish,
                directory,
                org_id=session.org_id,
                session_id=session.session_id,
                name=name,
            )
            outcome.result["checkpoint"]["uri"] = uri
        except Exception as error:
            outcome.result, outcome.error = (
                None,
                f"checkpoint upload failed: {type(error).__name__}",
            )
        self._complete(outcome, session)

    async def _sample(self, job, session):
        request = job.request
        try:
            sequences, cached = await self.sampler.sample(job)
        except Exception as error:
            session.inflight -= 1
            self._complete(
                Outcome(request, error=f"sampling failed: {type(error).__name__}: {error}"[:2000]),
                session,
            )
            self._wake.set()
            return
        usage = empty_usage()
        prompt = len(job.prompt)
        usage["cached_prefill_tokens"] = min(cached, prompt)
        usage["prefill_tokens"] = prompt - usage["cached_prefill_tokens"]
        usage["sample_tokens"] = sum(len(seq["tokens"]) for seq in sequences)
        request.usage = usage
        # the trainer scores the sampled tokens next cycle, before the session moves on.
        finalize = Request(
            request.request_id,
            request.session_id,
            request.seq_id,
            FINALIZE,
            {},
            usage=usage,
            prompt=list(job.prompt),
            sequences=sequences,
        )
        finalize.original = request
        if self.sessions.get(session.session_id) is not session:
            # deleted after its deadline passed with this sample still running.
            self._complete(Outcome(request, error="session deleted"), session)
            session.inflight -= 1
            return
        session.finalize.append(finalize)
        session.inflight -= 1
        self._wake.set()

    def _prune(self):
        cutoff = time.monotonic() - RETENTION_SECONDS
        stale = [
            rid for rid, r in self.requests.items() if r.done_at is not None and r.done_at < cutoff
        ]
        for rid in stale:
            del self.requests[rid]

    # ---- observability --------------------------------------------------------------------

    def health(self):
        tenants = self.all_tenants()
        queued = sum(len(s.queue) + len(s.finalize) + s.inflight for s in self.sessions.values())
        return {
            "worker_id": self.worker_id,
            "base_model": self.engine.model_id,
            "gpu": _gpu_name(),
            "sampler": getattr(self.sampler, "kind", None),
            "sessions_active": sum(t.location == "gpu" for t in tenants),
            "sessions_paged": sum(t.location != "gpu" for t in tenants),
            "queue_depth": queued,
            "cycles": self.cycles,
            "passes": self.engine.passes,
            "multi_tenant_passes": self.engine.multi_tenant_passes,
            "cycle_ms_p50": round(statistics.median(self.cycle_ms), 1) if self.cycle_ms else None,
            "page_ms_p50": round(statistics.median(self.pager.page_seconds) * 1000, 1)
            if self.pager.page_seconds
            else None,
            "mem": _memory(tenants, self.pager),
        }


def _release(tenant):
    import torch

    for parameter in tenant.parameters():
        parameter.grad = None
        parameter.data = torch.empty(0, dtype=parameter.dtype)
    tenant.optimizer.state.clear()
    if tenant.disk_path is not None:
        tenant.disk_path.unlink(missing_ok=True)


def _gpu_name():
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return None


def _memory(tenants, pager):
    gib = 1024**3
    memory = {
        "adapter_budget_gib": round(pager.gpu_bytes / gib, 2),
        "adapters_gpu_gib": round(sum(t.nbytes() for t in tenants if t.location == "gpu") / gib, 3),
        "adapters_cpu_gib": round(sum(t.nbytes() for t in tenants if t.location == "cpu") / gib, 3),
        "adapters_disk": sum(t.location == "disk" for t in tenants),
    }
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            memory.update(
                {
                    "allocated_gib": round(torch.cuda.memory_allocated() / gib, 2),
                    "reserved_gib": round(torch.cuda.memory_reserved() / gib, 2),
                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
                    "device_free_gib": round(free / gib, 2),
                    "device_total_gib": round(total / gib, 2),
                }
            )
    except Exception:
        pass
    return memory
