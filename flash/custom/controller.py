"""Run a user's local Python entry point against a normal managed Flash run."""

import asyncio
import importlib.util
import inspect
import json
import runpy
import sys
import time
import uuid
from pathlib import Path

from flash._internal.diagnostics import sanitize_diagnostic
from flash.client import client_from_config
from flash.client.http import ApiError, ClientError, RequestTimeoutError, ServiceUnreachableError
from flash.client.specs import spec_payload
from flash.custom.async_client import AsyncTrainingClient
from flash.custom.client import TrainingClient
from flash.custom.types import CUSTOM_TRAINING_CAPABILITY


def require_custom_support(api):
    health = api.health()
    capabilities = health.get("capabilities") if isinstance(health, dict) else None
    if not isinstance(capabilities, list) or CUSTOM_TRAINING_CAPABILITY not in capabilities:
        raise ClientError(
            "This Flash server does not support managed custom training. Deploy a server release "
            "with custom_training_v1 support, then use flash train with algorithm = custom."
        )


def _older_plane(error):
    """A control plane from before custom-run environments rejects [environment]; say so."""
    if isinstance(error, ApiError) and "omit environment" in str(error):
        return ClientError(
            "this Flash control plane predates custom-run environments and rejects "
            "[environment]; it has not been upgraded yet. Retry after it is, or use the "
            "previous Flash CLI release without [environment]."
        )
    return None


def _warn_without_torch():
    """Say before a GPU is rented that a torch loss will fail on this controller.

    A torch-free loss (forward_backward_custom(..., gradients=True)) still works, so this warns
    rather than refusing; without it the run fails only after the model is loaded.
    """
    if importlib.util.find_spec("torch") is not None:
        return
    print(
        "warning: torch is not installed in this controller's environment. A torch loss "
        "(forward_backward_custom without gradients=True, or flash.custom.starter's losses) "
        "will fail after the GPU is rented and the model is loaded; install it first with "
        "pip install 'freesolo-flash[custom]'.",
        file=sys.stderr,
    )


def submit_custom(api, payload, *, client_train_schema=None):
    """Reconcile a lost creation response without ever repeating GPU submission."""
    identity = uuid.uuid4().hex
    payload = {**payload, "custom": {**payload["custom"], "controller_id": identity}}
    # source publication and pinned-checkpoint validation can exceed the general HTTP timeout.
    api.timeout = max(api.timeout, 300)
    try:
        return api.create_run(payload, client_train_schema=client_train_schema)
    except ClientError as error:
        if isinstance(error, ApiError) and error.submission_outcome == "not-created":
            older = _older_plane(error)
            if older is not None:
                raise older from error
            raise
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            try:
                runs = api._request("GET", "/v1/runs", timeout=10)["runs"]
                matches = [
                    run
                    for run in runs
                    if run.get("spec", {}).get("custom", {}).get("controller_id") == identity
                ]
                if len(matches) == 1:
                    return matches[0]
            except ClientError:
                pass
            time.sleep(2)
        raise ClientError(
            "Custom submission outcome is unknown; no second run was submitted. "
            f"Inspect `flash runs list` for controller_id {identity} before launching again."
        ) from error


_ATTACH_RETRY_MAX_SECONDS = 30.0


def _transient_attach_error(exc):
    """Whether a failed attach lookup can be retried rather than ending the run.

    425 is the documented "GPU still provisioning" answer. A 5xx or a typed transport failure
    means the control plane could not answer this time -- for example a slow Modal
    tunnel lookup or an overloaded plane -- not that the run is gone. Treating those as fatal made
    run_custom cancel healthy runs. Every other 4xx (ended run, auth, ownership) and untyped
    ClientError (such as a malformed successful response) stays fatal.
    """
    if isinstance(exc, ApiError):
        status = exc.status or 0
        return status == 425 or status >= 500
    return isinstance(exc, (RequestTimeoutError, ServiceUnreachableError))


def connect(api, run_id, *, timeout=1200, sleep=time.sleep, clock=time.monotonic):
    deadline = clock() + timeout
    failures = 0
    last = None
    while clock() < deadline:
        try:
            connection = api._request("GET", f"/v1/runs/{run_id}/custom")
            try:
                # A Spot worker is reached directly and pins its per-attempt certificate; a Modal
                # tunnel terminates public TLS, so its connection carries none.
                pinned = {"tls_cert": connection["tls_cert"]} if connection.get("tls_cert") else {}
                client = TrainingClient(
                    connection["url"], api_key=connection["api_key"], timeout=10, **pinned
                )
                client._http.timeout = 300
                client.run_id = run_id
                client.control_plane = api
                client.environment_ref = connection.get("environment")
                return client
            except ClientError as exc:
                last = exc  # tunnel can exist before model loading finishes.
            delay = 2.0
        except ClientError as exc:
            if not _transient_attach_error(exc):
                raise
            last = exc
            if isinstance(exc, ApiError) and exc.status == 425:
                delay = 2.0
            else:
                failures += 1
                delay = min(_ATTACH_RETRY_MAX_SECONDS, 2.0 * 2 ** min(failures, 4))
                if failures == 1:
                    print(
                        f"control plane could not attach {run_id} yet ({exc}); retrying",
                        file=sys.stderr,
                        flush=True,
                    )
        sleep(max(0.0, min(delay, deadline - clock())))
    raise TimeoutError(f"custom run {run_id} did not become ready ({last})")


# Spot attempts are replaced after preemption; each replacement is a new worker session.
MAX_SPOT_RECONNECTS = 50


def first_connect_timeout(spec):
    """How long to wait for the first session before cancelling the run.

    Modal provisions promptly, so a stuck launch is cut off after 20 minutes. A Spot run can
    legitimately wait longer: it queues while prices exceed the cap and may be preempted and
    replaced before its first session starts; queue time is unlimited, so it waits for the
    run's backstop deadline (gpu.max_wall_seconds).
    """
    if spec.gpu.spot:
        return spec.gpu.max_wall_seconds
    return min(1200, spec.custom["max_wall_seconds"])


def replacement_session(api, run_id, previous, *, timeout, connect=connect):
    """A newer attempt's session after the current one failed, or None if it is still the same.

    The same session answering means the worker is healthy and the failure came from the
    algorithm itself, which must not be retried. A different session id means Flash replaced
    the attempt (Spot preemption) and restored the run's newest durable checkpoint.
    """
    try:
        client = connect(api, run_id, timeout=timeout)
    except ClientError:
        return None  # the run ended (409) or never came back within its remaining time
    if client.session_id == previous.session_id:
        return None
    return client


def _may_be_session_loss(error):
    """Whether a failure of ``main(client)`` could be the Spot session going away.

    Only a failed call to the session can be: a transport error or a non-rejection API error. An
    exception from the script's own code (a KeyError, an assertion, a rejected argument) cannot,
    so it must not print "session lost" or wait for a replacement attempt that will never come.
    """
    if isinstance(error, ApiError):
        return error.code != "custom_rejected"
    return isinstance(error, ClientError)


def _end_run_after_error(api, run_id, client, error):
    """End the run after the controller gave up: FAILED with the script's error when it can.

    A script error aborts the session, so the worker fails the run with that error ($0, like
    every failed run). Only when there is no session to tell -- interrupted before one attached,
    Ctrl-C, or a worker that predates aborts -- is the run cancelled instead.
    """
    abort = getattr(client, "abort", None)
    if (
        isinstance(error, Exception)
        and callable(abort)
        and abort(sanitize_diagnostic(error, limit=2000)) is True
    ):
        print(
            f"custom algorithm raised; run {run_id} ends as failed with its error",
            file=sys.stderr,
            flush=True,
        )
        return
    api.cancel_run(run_id)


def _run_entry(entry, client):
    if inspect.iscoroutinefunction(entry):
        asyncio.run(_run_async(entry, client))
    else:
        entry(client)
        client.close()


def run_custom(args, spec, authored_train_keys):
    from flash.cli.commands.ops.train import (
        _client_train_schema,
        _print_server_cost,
        _print_train_schema_compatibility,
    )

    if getattr(args, "background", False):
        raise ValueError(
            "custom algorithms run locally; keep this process running (for example in tmux)"
        )
    path = (Path(args.config).resolve().parent / spec.custom["file"]).resolve()
    source = path.read_text()
    compile(source, str(path), "exec")
    api = client_from_config()
    require_custom_support(api)
    schema = _client_train_schema(authored_train_keys)
    preview = bool(args.dry_run or getattr(args, "cost", False))
    if preview:
        try:
            result = api.create_run(
                spec_payload(spec, authored_train_keys),
                dry_run=True,
                client_train_schema=schema,
            )
        except ClientError as error:
            older = _older_plane(error)
            if older is None:
                raise
            raise older from error
        if getattr(args, "cost", False):
            _print_server_cost(result, spec)
            print(
                f"Session cap: {spec.custom['max_wall_seconds']} seconds; the GPU stays reserved "
                "while your script prepares data or waits for rewards.",
                file=sys.stderr,
            )
        else:
            _print_train_schema_compatibility(result.pop("train_schema_compatibility", None))
            print(json.dumps(result, indent=2))
        return 0
    # import before renting a GPU, with sibling modules available to the user's file.
    sys.path.insert(0, str(path.parent))
    try:
        namespace = runpy.run_path(str(path), run_name="__flash_algorithm__")
        entry = namespace.get("main")
        if not callable(entry):
            raise ValueError("custom.file must define main(client) or async def main(client)")
        inspect.signature(entry).bind(None)
        _warn_without_torch()
        status = submit_custom(
            api, spec_payload(spec, authored_train_keys), client_train_schema=schema
        )
        run_id = status["run_id"]
        print(f"Custom run: {run_id}", flush=True)
        print(
            f"Run {run_id} is managed by Flash. Keep this local controller running; "
            "Ctrl-C cancels the run and preserves completed checkpoints.",
            file=sys.stderr,
        )
        client = None
        try:
            client = connect(api, run_id, timeout=first_connect_timeout(spec))
            client.config = spec.to_dict()
            started = time.monotonic()
            reconnects = 0
            while True:
                try:
                    _run_entry(entry, client)
                    break
                except Exception as error:
                    remaining = spec.gpu.max_wall_seconds - (time.monotonic() - started)
                    if (
                        not spec.gpu.spot
                        or not _may_be_session_loss(error)
                        or reconnects >= MAX_SPOT_RECONNECTS
                        or remaining <= 0
                    ):
                        raise
                    print(
                        f"custom session call failed ({error}); checking for a replacement "
                        "Spot attempt",
                        file=sys.stderr,
                        flush=True,
                    )
                    replacement = replacement_session(api, run_id, client, timeout=remaining)
                    if replacement is None:
                        raise
                    reconnects += 1
                    replacement.config = spec.to_dict()
                    print(
                        f"reconnected to {run_id} at step {replacement.step}; "
                        "running main(client) again from its restored state",
                        file=sys.stderr,
                        flush=True,
                    )
                    client = replacement
        except BaseException as error:
            # never a falsely successful worker close: a script error fails the run, an interrupt
            # (or a session nobody can reach) cancels it.
            _end_run_after_error(api, run_id, client, error)
            raise
        from flash.cli.commands.ops.runs import _follow_run

        return _follow_run(api, run_id)
    finally:
        sys.path.remove(str(path.parent))


async def _run_async(entry, client):
    async_client = AsyncTrainingClient(client)
    try:
        await entry(async_client)
        await async_client.close()
    finally:
        async_client._closing = True
        async_client._executor.shutdown(wait=False)
