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

import urllib.parse
import uuid
from typing import Any

from flash.client.freesolo_api import _freesolo_request
from flash.client.http import FREESOLO_TRAINING_JOBS_PATH, ApiError, ClientError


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
    payload = _freesolo_request("POST", FREESOLO_TRAINING_JOBS_PATH, api_key, base_url, body=body)
    return _job_from(payload, "starting a gym run")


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
    payload = _freesolo_request("GET", path, api_key, base_url)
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
        payload = _freesolo_request("GET", path, api_key, base_url)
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
    payload = _freesolo_request(
        "POST", _job_path(job_id, "/stop"), api_key, base_url, body=_job_scope(job)
    )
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
    payload = _freesolo_request("POST", _job_path(job_id, "/resume"), api_key, base_url, body=body)
    return _job_from(payload, "resuming a gym run")


def message_gym_run(
    job_id: str, content: str, api_key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Steer a queued or running gym run: the agent reads the message within seconds."""
    job = get_gym_run(job_id, api_key, base_url)
    payload = _freesolo_request(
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
