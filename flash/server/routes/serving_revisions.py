"""explicit checkpoint resolution for managed serving routes."""

from __future__ import annotations

from fastapi import HTTPException

import flash.runner.results.checkpoints as run_checkpoints
from flash.content.multimodal import messages_with_image_data_uris, normalize_prompt_images
from flash.core.spec import JobSpec
from flash.runner.lifecycle.state import adapter_prefix
from flash.runner.results.checkpoints import checkpoint_adapter_prefix
from flash.runner.results.deployments import is_ready
from flash.schema import format_checkpoint_ref, parse_checkpoint_ref

# run states that have produced a downloadable adapter artifact.
_DEPLOYABLE_STATES = {"done", "deployed"}

_DEPLOYMENT_BUSY_STATES = {"deploying"}
_DEPLOYMENT_READY_STATES = {"ready"}


def _authorized_chat_checkpoint(
    run_id: str,
    deployment: dict,
    checkpoint_id: object,
) -> str:
    if not isinstance(checkpoint_id, str) or parse_checkpoint_ref(checkpoint_id) is None:
        raise HTTPException(
            status_code=400,
            detail="checkpoint_id must be `<run_id>/final` or `<run_id>/step-N`",
        )
    parsed = parse_checkpoint_ref(checkpoint_id)
    assert parsed is not None
    if parsed[0] != run_id:
        raise HTTPException(
            status_code=400,
            detail=f"checkpoint_id belongs to run {parsed[0]}, not {run_id}",
        )
    if deployment.get("checkpoint_id") != checkpoint_id or not is_ready(run_id, deployment):
        raise HTTPException(status_code=409, detail=_not_servable_detail(checkpoint_id, deployment))
    return checkpoint_id


# deployment states that mean "nothing is (or will be) serving this checkpoint".
_NOT_DEPLOYED_STATES = frozenset({"undeployed", "dry_run"})


def _not_servable_detail(checkpoint_id: str, deployment: dict) -> str:
    """Why chat refuses a checkpoint, phrased for what the caller should do next.

    A checkpoint that was never deployed (or has been undeployed) used to get the same "has not
    passed a successful deployment smoke" as one whose smoke failed, which reads as a broken
    deployment when the fix is simply to deploy it.
    """
    state = deployment.get("state") if deployment.get("checkpoint_id") == checkpoint_id else None
    if not isinstance(state, str) or state in _NOT_DEPLOYED_STATES:
        return (
            f"checkpoint {checkpoint_id} is not deployed; deploy it first with "
            f"`flash models deploy {checkpoint_id} --wait`"
        )
    if state in _DEPLOYMENT_BUSY_STATES:
        return (
            f"checkpoint {checkpoint_id} is still deploying; wait for it with "
            f"`flash models deploy {checkpoint_id} --wait`"
        )
    return f"checkpoint {checkpoint_id} has not passed a successful deployment smoke"


def _spec_is_unservable(status) -> bool:
    try:
        JobSpec.from_dict(status.spec)
    except Exception:
        return True
    return False


def _managed_chat_messages(messages: list[dict]) -> list[dict]:
    try:
        normalized = normalize_prompt_images({}, messages, None)
        if not normalized.descriptors:
            return messages
        return messages_with_image_data_uris(normalized.messages, normalized.descriptors, None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid image request: {exc}") from exc


def _resolve_deploy_step(run_id: str, spec, checkpoint_id: object) -> int | None:
    if not isinstance(checkpoint_id, str):
        raise HTTPException(status_code=400, detail="checkpoint_id is required")
    parsed = parse_checkpoint_ref(checkpoint_id)
    if parsed is None:
        raise HTTPException(
            status_code=400,
            detail="checkpoint_id must be `<run_id>/final` or `<run_id>/step-N`",
        )
    if parsed[0] != run_id:
        raise HTTPException(
            status_code=400,
            detail=f"checkpoint_id belongs to run {parsed[0]}, not {run_id}",
        )
    step = parsed[1]
    if step is None:
        return None
    try:
        checkpoints = run_checkpoints.list_checkpoints(spec, strict=True)
    except run_checkpoints.CheckpointListingError:
        # do not turn a transient listing failure into "no deployable checkpoint (available: none)"
        raise HTTPException(
            status_code=503,
            detail=f"could not list checkpoints for run {run_id} right now; retry shortly",
        ) from None
    if any(candidate["step"] == step for candidate in checkpoints):
        return step
    available = ", ".join(str(candidate["step"]) for candidate in checkpoints) or "none"
    raise HTTPException(
        status_code=404,
        detail=f"run {run_id} has no deployable checkpoint at step {step} (available: {available})",
    )


def _resolve_deployable_target(
    run_id: str,
    spec,
    status,
    checkpoint_id: object,
    *,
    action: str,
    enforce_state: bool,
) -> tuple[int | None, bool, str]:
    checkpoint_step = _resolve_deploy_step(run_id, spec, checkpoint_id)
    is_checkpoint = checkpoint_step is not None
    if enforce_state and is_checkpoint and status.state == "dry_run":
        raise HTTPException(
            status_code=409,
            detail=f"run {run_id} is 'dry_run'; dry-run runs cannot be {action}ed",
        )
    if enforce_state and not is_checkpoint and status.state not in _DEPLOYABLE_STATES:
        detail = (
            f"run {run_id} is {status.state!r}; only finished runs with trained adapter "
            f"artifacts can be {'deployed' if action == 'deploy' else 'exported'}"
        )
        raise HTTPException(status_code=409, detail=detail)
    prefix = (
        checkpoint_adapter_prefix(spec, checkpoint_step) if is_checkpoint else adapter_prefix(spec)
    )
    if format_checkpoint_ref(run_id, checkpoint_step) != checkpoint_id:
        raise HTTPException(status_code=400, detail="checkpoint_id is not canonical")
    return checkpoint_step, is_checkpoint, prefix
