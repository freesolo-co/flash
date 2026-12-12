"""Gym runs (Freesolo Agent Training jobs) through the Freesolo backend's bearer-key API.

A gym run is one autonomous training job: a researcher agent trains a model for a task prompt
within a fixed GPU-hour budget and delivers the checkpoint it chose. It is the same job the
gym.freesolo.co "Agent Training" page starts; these helpers are the API-key path to it, so a
user's own agent can start and watch one with the CLI.

The backend scopes every call to the key's organization. A job is filed under a project's
training task, which these calls learn from the job itself (``GET /api/training/jobs/{id}``)
rather than asking the caller for it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from flash.client.freesolo_api import _freesolo_request
from flash.client.http import (
    FREESOLO_CREDITS_PATH,
    FREESOLO_TRAINING_JOBS_PATH,
    FREESOLO_TRAINING_SECRETS_PATH,
    FREESOLO_TRAINING_UPLOAD_URL_PATH,
    ApiError,
    ClientError,
)


def _readable(detail: object) -> str:
    """The backend's refusal as a sentence: its ``{"error": ...}`` billing refusals and FastAPI's
    validation lists would otherwise print as a Python repr."""
    if isinstance(detail, dict):
        for key in ("error", "message", "detail"):
            if isinstance(detail.get(key), str):
                return detail[key]
    if isinstance(detail, list):
        parts = [
            f"{'.'.join(str(p) for p in item.get('loc', [])[1:])}: {item.get('msg')}".lstrip(": ")
            for item in detail
            if isinstance(item, dict)
        ]
        if parts:
            return "; ".join(parts)
    return str(detail)


def _request(method: str, path: str, api_key: str, base_url: str | None, **kwargs: Any) -> Any:
    try:
        return _freesolo_request(method, path, api_key, base_url, **kwargs)
    except ApiError as exc:
        raise ApiError(exc.status, _readable(exc.detail), detail=exc.detail) from exc


def _job_path(job_id: str, suffix: str = "") -> str:
    """The route for one job; the id must be a uuid so nothing else lands in the path."""
    try:
        canonical = str(uuid.UUID(str(job_id).strip()))
    except ValueError as exc:
        raise ClientError(f"gym run id must be a UUID, got {job_id!r}") from exc
    return f"{FREESOLO_TRAINING_JOBS_PATH}/{canonical}{suffix}"


def _job_from(payload: Any, what: str) -> dict[str, Any]:
    job = payload.get("job") if isinstance(payload, dict) else None
    if not isinstance(job, dict) or not job.get("jobId"):
        raise ClientError(f"freesolo returned an invalid response to {what}")
    return job


def _job_scope(job: dict[str, Any]) -> dict[str, Any]:
    """The project and task a job belongs to, as the follow-up routes require them."""
    project_id = job.get("projectId")
    task_id = job.get("trainingTaskId")
    if not project_id or not task_id:
        raise ClientError(f"gym run {job.get('jobId')} has no project; it cannot be changed here")
    return {"projectId": project_id, "trainingTaskId": task_id}


def start_gym_run(
    request: dict[str, Any], api_key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Queue a gym run. ``request`` is the backend's TrainingRunRequest body (camelCase)."""
    body = {"action": "training", **request}
    payload = _request("POST", FREESOLO_TRAINING_JOBS_PATH, api_key, base_url, body=body)
    return _job_from(payload, "starting a gym run")


def quote_gym_run(
    request: dict[str, Any], api_key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Run every check ``start_gym_run`` would and price the run, without queueing it.

    Returns the backend's ``{trainingTaskId, environment, quote}``. A backend from before
    ``dryRun`` refuses the unknown field (422) rather than queueing, and anything but a quote
    back is refused here too, so a dry run can never start a paid run.
    """
    body = {"action": "training", **request, "dryRun": True}
    try:
        payload = _request("POST", FREESOLO_TRAINING_JOBS_PATH, api_key, base_url, body=body)
    except ApiError as exc:
        if exc.status == 422 and "dryRun" in json.dumps(exc.detail, default=str):
            raise ClientError(
                "this Freesolo backend cannot price a run without starting it yet (--dry-run)"
            ) from exc
        raise
    if not isinstance(payload, dict) or payload.get("dryRun") is not True:
        raise ClientError("freesolo did not return a price quote for --dry-run")
    if not isinstance(payload.get("quote"), dict):
        raise ClientError("freesolo returned an invalid price quote")
    return payload


def gym_credits(api_key: str, base_url: str | None = None) -> dict[str, Any]:
    """The org's credits, whether the next gym run is the free one, and each model's price."""
    payload = _request("GET", FREESOLO_CREDITS_PATH, api_key, base_url)
    if not isinstance(payload, dict) or not isinstance(payload.get("balanceCents"), int):
        raise ClientError("freesolo returned an invalid credits response")
    return payload


def deploy_gym_run(
    job_id: str, api_key: str, *, dry_run: bool = False, base_url: str | None = None
) -> dict[str, Any]:
    """Deploy the checkpoint a gym run delivered; returns {checkpointId, deployment}.

    Through the backend, not Flash directly: the agent's runs are the platform's on Flash, so a
    user key cannot deploy them there (Flash answers "unknown run_id").
    """
    body = {"dryRun": True} if dry_run else {}
    payload = _request("POST", _job_path(job_id, "/deploy"), api_key, base_url, body=body)
    return _deployment_from(payload)


def gym_deployment(
    job_id: str, api_key: str, base_url: str | None = None, *, timeout: float = 60.0
) -> dict[str, Any]:
    """The deployment state of the checkpoint a gym run delivered."""
    path = _job_path(job_id, "/deploy")
    return _deployment_from(_request("GET", path, api_key, base_url, timeout=timeout))


def _deployment_from(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("checkpointId"), str):
        raise ClientError("freesolo returned an invalid deployment response")
    if not isinstance(payload.get("deployment"), dict):
        payload = {**payload, "deployment": {}}
    return payload


def list_gym_runs(
    api_key: str,
    *,
    project_id: str | None = None,
    limit: int = 50,
    base_url: str | None = None,
) -> list[dict[str, Any]]:
    """The org's gym runs, newest first; narrowed to one project when given."""
    query: dict[str, str] = {"limit": str(int(limit))}
    if project_id:
        query["projectId"] = project_id
    path = f"{FREESOLO_TRAINING_JOBS_PATH}?{urllib.parse.urlencode(query)}"
    payload = _request("GET", path, api_key, base_url)
    jobs = payload.get("jobs") if isinstance(payload, dict) else None
    if not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs):
        raise ClientError("freesolo returned an invalid gym run list")
    return jobs


# how far back the fallback below looks: the list route's own cap.
_LIST_LIMIT = 200


def get_gym_run(job_id: str, api_key: str, base_url: str | None = None) -> dict[str, Any]:
    """One gym run by id.

    A backend from before the id-only read answers 422 (it still requires the run's project
    and task); the run is then found in the org's newest runs instead, so this CLI works
    whichever side is deployed first.
    """
    path = _job_path(job_id)
    try:
        payload = _request("GET", path, api_key, base_url)
    except ApiError as exc:
        if exc.status != 422:
            raise
        canonical = path.rsplit("/", 1)[-1]
        for job in list_gym_runs(api_key, limit=_LIST_LIMIT, base_url=base_url):
            if job.get("jobId") == canonical:
                return job
        raise ClientError(f"gym run {canonical} was not found in this organization") from exc
    return _job_from(payload, "reading a gym run")


def stop_gym_run(job_id: str, api_key: str, base_url: str | None = None) -> dict[str, Any]:
    """Stop a queued or running gym run."""
    job = get_gym_run(job_id, api_key, base_url)
    payload = _request("POST", _job_path(job_id, "/stop"), api_key, base_url, body=_job_scope(job))
    return _job_from(payload, "stopping a gym run")


def resume_gym_run(
    job_id: str,
    api_key: str,
    message: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Continue a stopped, failed or blocked gym run, optionally telling the agent what next."""
    job = get_gym_run(job_id, api_key, base_url)
    body: dict[str, Any] = _job_scope(job)
    if message:
        body["message"] = message
    payload = _request("POST", _job_path(job_id, "/resume"), api_key, base_url, body=body)
    return _job_from(payload, "resuming a gym run")


def message_gym_run(
    job_id: str, content: str, api_key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Steer a queued or running gym run: the agent reads the message within seconds."""
    job = get_gym_run(job_id, api_key, base_url)
    payload = _request(
        "POST",
        _job_path(job_id, "/messages"),
        api_key,
        base_url,
        body={**_job_scope(job), "content": content},
    )
    message = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(message, dict):
        raise ClientError("freesolo returned an invalid response to messaging a gym run")
    return message


def list_gym_messages(
    job: dict[str, Any], api_key: str, base_url: str | None = None
) -> list[dict[str, Any]]:
    """The run's chat thread, oldest first: the user's messages and the agent's replies.

    The agent answers every message here (`bench-flash reply`), and asks the user here when it
    needs something only they can decide, such as a budget for LLMs paid with their keys.
    """
    query = urllib.parse.urlencode(_job_scope(job))
    payload = _request("GET", f"{_job_path(job['jobId'], '/messages')}?{query}", api_key, base_url)
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ClientError("freesolo returned an invalid gym run thread")
    return messages


def gym_activity(
    job: dict[str, Any], api_key: str, limit: int = 200, base_url: str | None = None
) -> list[dict[str, Any]]:
    """The run's newest activity log rows (what the agent did), oldest first."""
    scope = _job_scope(job)
    query = urllib.parse.urlencode(
        {
            "projectId": scope["projectId"],
            "trainingTaskId": scope["trainingTaskId"],
            "limit": "1",
            "activityLimit": str(int(limit)),
        }
    )
    payload = _request("GET", f"{_job_path(job['jobId'], '/page')}?{query}", api_key, base_url)
    activity = payload.get("activity") if isinstance(payload, dict) else None
    if activity is None:
        raise ClientError("freesolo could not read this gym run's activity; try again shortly")
    if not isinstance(activity, list):
        raise ClientError("freesolo returned an invalid gym run activity log")
    # the route returns newest first (the page's first screen); a log reads oldest first.
    return list(reversed(activity))


def set_project_secrets(
    project_id: str, secrets: dict[str, str], api_key: str, base_url: str | None = None
) -> list[str]:
    """Store secrets on an Agent Training project: every later run there gets them as
    environment variables. Returns the names saved (values are never sent back)."""
    payload = _request(
        "POST",
        FREESOLO_TRAINING_SECRETS_PATH,
        api_key,
        base_url,
        body={"projectId": project_id, "secrets": secrets},
    )
    saved = payload.get("saved") if isinstance(payload, dict) else None
    if not isinstance(saved, list):
        raise ClientError("freesolo returned an invalid response to saving secrets")
    return [str(name) for name in saved]


# the training-uploads bucket's cap and the job's file count cap (TrainingRunRequest).
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_UPLOAD_FILES = 20


def check_gym_file(file_path: str) -> tuple[Path, int]:
    """A data file a run can take: it exists and is 1 byte to 500 MB. Returns (path, size)."""
    path = Path(file_path)
    if not path.is_file():
        raise ClientError(f"--file {file_path}: no such file")
    size = path.stat().st_size
    if size <= 0 or size > MAX_UPLOAD_BYTES:
        raise ClientError(f"--file {file_path}: files must be 1 byte to 500 MB (got {size})")
    return path, size


def upload_gym_file(
    project_id: str, file_path: str, api_key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Upload one data file for a gym run; returns its {name, path, size} for datasetUploads.

    The backend mints a signed url under the project; the bytes go straight to storage, streamed
    from disk, never through the backend.
    """
    path, size = check_gym_file(file_path)
    minted = _request(
        "POST",
        FREESOLO_TRAINING_UPLOAD_URL_PATH,
        api_key,
        base_url,
        body={"projectId": project_id, "fileName": path.name, "size": size},
    )
    upload_url = minted.get("uploadUrl") if isinstance(minted, dict) else None
    object_path = minted.get("path") if isinstance(minted, dict) else None
    if not isinstance(upload_url, str) or not isinstance(object_path, str):
        raise ClientError("freesolo returned an invalid upload url")
    with path.open("rb") as handle:
        request = urllib.request.Request(
            upload_url,
            data=handle,
            method="PUT",
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(size)},
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            raise ClientError(f"uploading {path.name} failed (HTTP {exc.code})") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ClientError(f"uploading {path.name} failed: {exc}") from exc
    return {"name": path.name, "path": object_path, "size": size}
