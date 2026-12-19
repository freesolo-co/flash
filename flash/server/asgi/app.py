"""FastAPI control plane for the managed Flash service.

It owns provider credentials, run recovery, and route wiring. Imports stay light: FastAPI and route
modules load only inside ``create_app`` and ``run_server`` for the optional server extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import threading
from typing import TYPE_CHECKING

import flash.runner.lifecycle.status as run_status
import flash.server.platform.deployment_jobs as deployment_jobs
import flash.server.platform.runtime as server_runtime
from flash import __version__
from flash._internal.background import Supervisor
from flash.server.platform import db, plane_lease

if TYPE_CHECKING:
    from flash.server.domain.ops.routing_rounds import RoutingRoundRunner

_SERVER_EXTRAS_HINT = "the control plane needs the server extras: pip install 'flash[server]'"

_log = logging.getLogger("flash.server")


# states that may still own billed training instances and must be protected from orphan sweeps.
# alias server_runtime._RECOVERABLE; deployed and terminal runs own no worker and must not shield leaks.
_INSTANCE_OWNING_STATES = server_runtime._RECOVERABLE


def _active_run_ids() -> set[str]:
    """Return run ids that may still own a live training instance.

    Status enters an owning state before launch and leaves only after teardown. Pass this callable
    so
    providers read the set after listing instances, closing the concurrent-launch race.
    """
    ids: set[str] = set()
    for row in db.all_runs():
        try:
            status = run_status.get_status(row["run_id"])
        except FileNotFoundError:
            continue
        if status.state in _INSTANCE_OWNING_STATES:
            ids.add(status.run_id)
    return ids


def _known_run_ids() -> set[str]:
    """Return every run id recorded by this control plane, in any state.

    ``known_labels`` prevents planes sharing a provider account from reaping each other's instances.
    Lost registry rows are deliberately spared because they are indistinguishable from another
    plane.
    """
    return {row["run_id"] for row in db.all_runs()}


def _sweep_orphan_instances_once() -> int:
    """Run one sweep of orphaned instance-provider workers and return the teardown count.

    Pass active ids as a callable so providers list first and read protection state afterward;
    instance APIs expose no creation timestamp for a reliable age grace.
    """
    from flash.providers.core.registry import configured_providers

    torn = 0
    for prov in configured_providers():
        try:
            deleted = prov.sweep_orphans(active_labels=_active_run_ids, known_labels=_known_run_ids)
        except Exception:
            # One provider's API blip / outage must not skip the others — and must NOT be silent
            # (the loop docstring promises failures are logged + retried next cycle), so a
            # persistent failure (bad creds, signature mismatch) is visible instead of looking
            # like a healthy sweep reaping nothing.
            _log.warning(
                "instance orphan sweep failed for provider %r; retrying next cycle",
                getattr(prov, "name", prov),
                exc_info=True,
            )
            continue
        torn += len(deleted)
    return torn


async def _sweep_orphan_instances_loop() -> None:
    """Periodically remove orphaned Modal workers left by finished or crashed runs."""
    interval = 600.0
    while True:
        await asyncio.sleep(interval)
        try:
            torn = await asyncio.to_thread(_sweep_orphan_instances_once)
            if torn:
                _log.info("swept %d orphaned instance-provider worker(s)", torn)
        except asyncio.CancelledError:
            raise  # shutdown: let the lifespan's task.cancel() propagate, don't swallow it
        except Exception:
            _log.debug("instance orphan sweep failed; retrying next cycle", exc_info=True)


def _instance_providers_configured() -> bool:
    """True when an instance-based provider is configured on this plane, so the"""
    from flash.providers.core.registry import INSTANCE_PROVIDERS, available_providers

    return any(name in INSTANCE_PROVIDERS for name in available_providers())


class _LeaderWork:
    """Recovery and background loops. Only the control-plane lease holder runs them."""

    def __init__(self, app) -> None:
        self.app = app
        self.deployment_cleanup_stop = threading.Event()
        self.startup_report_stop = threading.Event()
        # (task, tolerate_errors): the status replay may fail at shutdown, the loops may not.
        self.tasks: list[tuple[asyncio.Task, bool]] = []
        # A takeover's recovery thread; shutdown waits for it, since a thread cannot be cancelled.
        self.recovery: asyncio.Future | None = None
        self.score_batches = None
        self.routing_rounds: RoutingRoundRunner | None = None

    def recover(self) -> None:
        from flash.server.routes import serving_completion

        # Reserve the durable-backlog scanner before recovery can fill its bounded lane.
        with self.app.state.training_jobs.reserve(
            ("scan", "runs"), "recovery", delay=30.0
        ) as dispatch:
            server_runtime.recover_runs()
            dispatch(server_runtime.recover_pending_runs)
        serving_completion.recover_deployments()

    def start(self) -> None:
        """Start the background loops; call on the event loop after recover()."""
        from flash.server.billing.retry import charge_retry_enabled
        from flash.server.domain.ops.repo_cleanup import repo_cleanup_enabled
        from flash.server.routes import serving_completion

        deployment_jobs.start_deployment_job(
            serving_completion.run_deployment_cleanup_worker,
            self.deployment_cleanup_stop,
            background=True,
        )
        # replay one persisted status at a time in the background. synchronous per-item delivery
        # prevents a historical backlog from filling the shared reporter ahead of live updates.
        self._spawn(
            asyncio.to_thread(serving_completion.replay_status_reports, self.startup_report_stop),
            tolerate_errors=True,
        )
        if charge_retry_enabled():
            # retry completion charges missed by transient failure or a crash after done, then keep
            # re-charging any run left pending/failed by a transient blip so it can't leak revenue.
            # run in background so billing timeouts cannot delay startup; backend runId makes it
            # idempotent. Same internal-key gate as the charge itself.
            self._spawn(server_runtime._charge_retry_startup())
            self._spawn(server_runtime._charge_retry_loop())
        if _instance_providers_configured():
            self._spawn(_sweep_orphan_instances_loop())
        # Lambda-only score batches persist in the plane store; only the lease holder runs them.
        from flash.server.domain.ops.score_batches import ScoreBatchRunner

        self.score_batches = ScoreBatchRunner()
        self.score_batches.start()
        # Routing training rounds persist in the plane store too; only the lease holder runs them.
        from flash.server.domain.ops.routing_rounds import RoutingRoundRunner

        self.routing_rounds = RoutingRoundRunner(supervisor=self.app.state.training_jobs)
        self.routing_rounds.start()
        # periodic artifact gc: delete aged (>7d), undeployed run prefixes inside the per-environment
        # Azure artifact namespaces (<artifact namespace>/flashrun-*) so old runs' checkpoints/adapters don't pile up
        # against the org's storage quota. only on a plane with an operator `hf_token` (it deletes
        # operator-owned repos); fails closed on any live-set uncertainty. see
        # flash.server.domain.ops.repo_cleanup.
        if repo_cleanup_enabled():
            self._spawn(server_runtime._repo_cleanup_loop())

    def _spawn(self, coroutine, *, tolerate_errors: bool = False) -> None:
        self.tasks.append((asyncio.create_task(coroutine), tolerate_errors))

    def signal_stop(self) -> None:
        self.deployment_cleanup_stop.set()
        self.startup_report_stop.set()
        if self.score_batches is not None:
            self.score_batches.signal_stop()
        if self.routing_rounds is not None:
            self.routing_rounds.signal_stop()

    async def cancel(self) -> None:
        if self.score_batches is not None:
            # Hand this plane's batches to the next lease holder at once instead of after the
            # stale-heartbeat window; requests already recorded are not sent again.
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.score_batches.release)
        if self.routing_rounds is not None:
            # A round handed over mid-phase resumes from its recorded results on the next holder.
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.routing_rounds.release)
        for task, tolerate_errors in self.tasks:
            task.cancel()
            ignored = (
                (asyncio.CancelledError, Exception)
                if tolerate_errors
                else (asyncio.CancelledError,)
            )
            with contextlib.suppress(*ignored):
                await task


def _stop_plane() -> None:
    """Shut this server down gracefully; the container's restart policy brings it back."""
    signal.raise_signal(signal.SIGTERM)


async def _lead_when_free(work: _LeaderWork) -> None:
    """Take the lease once it is free (at once for a lone plane), then recover and start the loops.

    The plane serves HTTP meanwhile. Recovery can take minutes against provider APIs, and a plane
    that recovered before serving failed its deploy health check while holding the lease.
    """
    try:
        await plane_lease.acquire()
        _log.info("control-plane lease acquired; starting recovery and background work")
        # Submissions stay queued until recovery and its orphan sweep finish: a launch racing the
        # sweep has no persisted handle yet, so the sweep would reap its instance. The recovery
        # scanner that recover() dispatches launches the runs queued meanwhile.
        work.recovery = asyncio.ensure_future(asyncio.to_thread(work.recover))
        await asyncio.shield(work.recovery)
        # Starting the loops can fail too, e.g. the deployment-job pool is full of jobs the plane
        # accepted in standby. Leave standby only once the holder's work is actually running.
        work.start()
    except asyncio.CancelledError:
        raise
    except Exception:
        # A plane that can neither lead nor wait to lead must not keep serving as if it would.
        # Stop, and let the restart recover from a clean start.
        _log.critical("control-plane takeover failed; stopping", exc_info=True)
        _stop_plane()
        return
    work.app.state.plane_standby = False


async def _step_down(app, work: _LeaderWork, waiter: asyncio.Task) -> None:
    """Stop leading and release the lease as soon as no work it guards is still running.

    Runs when shutdown begins, not after the HTTP drain: a retired plane may drain requests for
    minutes, and the next plane cannot lead until the lease is released.
    """
    app.state.plane_draining = True
    # Submissions still arriving here persist as queued for the next holder's recovery scan.
    app.state.plane_standby = True
    waiter.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await waiter
    if work.recovery is not None:
        # Never hand the lease over mid-recovery.
        with contextlib.suppress(Exception):
            await work.recovery
    work.signal_stop()
    owner = app.state.training_jobs
    owner.close()
    await work.cancel()
    deployments_drained = False
    with contextlib.suppress(Exception):
        deployments_drained = await asyncio.to_thread(
            deployment_jobs._wait_for_deployment_jobs, 10.0
        )
    if not deployments_drained:
        _log.warning("deployment jobs still running at shutdown deadline")
    # A deployment still holding its run lock would be skipped by a successor's one-time
    # deployment recovery and then stranded in `deploying`, so the lease stays with this plane.
    app.state.deployments_drained = deployments_drained
    tasks_stopped = await asyncio.to_thread(owner.close, 5.0)
    if tasks_stopped and deployments_drained:
        plane_lease.release()
        _log.info("control-plane lease released for the next plane")


def create_app():
    try:
        from fastapi import FastAPI

        from flash.server.routes import (
            adapter_download,
            custom,
            env_files,
            envs,
            judge,
            meta,
            routing,
            runs,
            score_batches,
            serving,
            submissions,
        )
    except ImportError as exc:
        raise RuntimeError(_SERVER_EXTRAS_HINT) from exc
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def managed_lifespan(app):
        from flash.providers.core.preflight import check_run_preflight
        from flash.runner.lifecycle.reporting import _open_status_reporter

        check_run_preflight()  # operator credentials: fail fast, before serving anyone
        deployment_jobs._open_deployment_jobs()
        _open_status_reporter()
        work = _LeaderWork(app)
        # Serve at once, leader or not; submissions stay queued until this plane has recovered.
        app.state.plane_standby = True
        app.state.plane_draining = False
        if not plane_lease.try_acquire():
            # A deploy started this plane while the previous one drains. New runs stay queued for
            # the holder's recovery scan until its step-down hands the lease over.
            _log.warning(
                "another control plane holds %s; serving without recovery until it exits",
                plane_lease.lease_path(),
            )
        waiter = asyncio.create_task(_lead_when_free(work))
        loop = asyncio.get_running_loop()
        step_down: asyncio.Task | None = None

        def begin_step_down() -> None:
            nonlocal step_down
            if step_down is None:
                step_down = asyncio.ensure_future(_step_down(app, work, waiter))

        # Called from the server's signal handler when shutdown begins (see run_server).
        app.state.begin_drain = lambda: loop.call_soon_threadsafe(begin_step_down)
        try:
            yield
        finally:
            begin_step_down()
            with contextlib.suppress(Exception):
                await step_down
            with contextlib.suppress(Exception):
                from flash.runner.lifecycle.reporting import _shutdown_status_reporter

                await asyncio.to_thread(_shutdown_status_reporter, 15.0, close=True)

    @asynccontextmanager
    async def lifespan(app):
        owner = Supervisor()
        app.state.training_jobs = owner
        try:
            with owner.bind():
                async with managed_lifespan(app):
                    yield
        finally:
            tasks_stopped = await asyncio.to_thread(owner.close, 5.0)
            if tasks_stopped and getattr(app.state, "deployments_drained", True):
                plane_lease.release()
            else:
                # A task still in a provider call may be launching or supervising a run, and a
                # deployment job may still hold its run lock. Keep the lease so no other plane
                # recovers either; the kernel drops it when this process exits.
                _log.warning(
                    "work still running at shutdown deadline; "
                    "keeping the control-plane lease until this process exits"
                )

    app = FastAPI(title="Flash Control Plane", version=__version__, lifespan=lifespan)
    app.include_router(meta.router)
    app.include_router(envs.router)
    app.include_router(env_files.router)
    app.include_router(runs.router)
    app.include_router(submissions.router)
    app.include_router(custom.router)
    app.include_router(serving.router)
    app.include_router(score_batches.router)
    app.include_router(routing.router)
    app.include_router(adapter_download.router)
    app.include_router(judge.router)
    return app


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(_SERVER_EXTRAS_HINT) from exc
    from flash.providers.core.preflight import require_operator_config

    # Before uvicorn, not just in the lifespan. The lifespan copy stays -- it is what covers a plane
    # built through create_app() by another ASGI server -- but a PreflightError raised there is an
    # unhandled ASGI startup exception, so the operator's actual problem arrives under ~20 lines of
    # starlette/contextlib frames. Running it here lets __main__ print the message on its own.
    #
    # The refusing half only: this is the call that repeats, and the lifespan is where the advisory
    # summary belongs, so a booted plane logs it once.
    require_operator_config()
    app = create_app()

    class _Server(uvicorn.Server):
        def handle_exit(self, sig, frame) -> None:
            super().handle_exit(sig, frame)
            # Shutdown has begun: hand the lease over now rather than after the HTTP drain.
            begin_drain = getattr(app.state, "begin_drain", None)
            if begin_drain is not None:
                with contextlib.suppress(RuntimeError):  # the loop already closed
                    begin_drain()

    server = _Server(uvicorn.Config(app, host=host, port=port))
    server.run()
    if not server.started:
        raise SystemExit(3)  # uvicorn.run's exit code for a failed startup
