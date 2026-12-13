"""`flash gym`: start and manage gym runs (Agent Training jobs) with an API key.

Every command renders a styled card on a terminal, a bare machine line when piped (`start`
prints only the run id), and the backend's full object with `--json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flash._internal.channel import CLI_NAME
from flash.cli.commands.ops.gym_billing import check_files, dollars, dry_run, gym_api_key
from flash.cli.commands.ops.log_follow import _FollowRetry, _warn_follow_retry
from flash.cli.ui import render
from flash.cli.ui.render import _format_key_value_pairs, _format_table, header
from flash.client import ClientError
from flash.client.gym import (
    get_gym_run,
    gym_activity,
    list_gym_messages,
    list_gym_runs,
    message_gym_run,
    resume_gym_run,
    set_project_secrets,
    start_gym_run,
    stop_gym_run,
    upload_gym_file,
)
from flash.core.spec import require_project_id

# the backend's prompt bounds (TrainingRunRequest.prompt): checked here so a typo fails before
# a round trip, with the backend still the authority.
PROMPT_MIN_LENGTH = 20
PROMPT_MAX_LENGTH = 8_000

# the models a gym run can post-train (the backend's TRAINABLE_BASE_MODELS); the backend
# picks Qwen/Qwen3.5-9B when none is named, and stays the authority on the list.
GYM_BASE_MODELS = (
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-9B-Base",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-0.8B-Base",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-35B-A3B",
)


def project_id_arg(value: str) -> str:
    try:
        return require_project_id(value)
    except (TypeError, ValueError) as exc:
        raise ClientError(f"--project must be a project UUID: {exc}") from exc


def _read_prompt(args) -> str:
    prompt = getattr(args, "prompt", None)
    prompt_file = getattr(args, "prompt_file", None)
    if prompt_file:
        if prompt_file == "-":
            prompt = sys.stdin.read()
        else:
            try:
                prompt = Path(prompt_file).read_text(encoding="utf-8")
            except OSError as exc:
                raise ClientError(f"cannot read --prompt-file {prompt_file}: {exc}") from exc
    prompt = (prompt or "").strip()
    if not PROMPT_MIN_LENGTH <= len(prompt) <= PROMPT_MAX_LENGTH:
        raise ClientError(
            f"the task prompt must be {PROMPT_MIN_LENGTH}-{PROMPT_MAX_LENGTH} characters "
            f"(got {len(prompt)}); describe what the model should learn to do"
        )
    return prompt


def _environment_variables(pairs: list[str] | None, label: str = "--env-var") -> dict[str, str]:
    """`KEY=VALUE`, or a bare `KEY` read from this shell so secrets stay off argv.

    `label` names the argument in errors: `--env-var` for `gym start`, "secret" for the
    positional `KEY[=VALUE]` of `gym secrets set`, so the message names what was typed."""
    variables: dict[str, str] = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not key:
            raise ClientError(f"{label} needs KEY=VALUE or KEY, got {pair!r}")
        if not sep:
            if key not in os.environ:
                raise ClientError(
                    f"{label} {key}: no {key} in this shell's environment "
                    f"(export it first, or pass {key}=VALUE)"
                )
            value = os.environ[key]
        variables[key] = value
    return variables


def build_start_request(args) -> dict[str, Any]:
    """The backend's TrainingRunRequest body from `flash gym start` arguments."""
    request: dict[str, Any] = {
        "projectId": project_id_arg(args.project),
        "prompt": _read_prompt(args),
    }
    optional = {
        "name": getattr(args, "name", None),
        "environmentSlug": getattr(args, "env", None),
        "sourceRepoUrl": getattr(args, "repo", None),
        "baseModel": getattr(args, "base_model", None),
    }
    request.update({key: value for key, value in optional.items() if value})
    if getattr(args, "thinking", False):
        request["thinking"] = True
    if getattr(args, "include_traces", False):
        request["includeTraces"] = True
    variables = _environment_variables(getattr(args, "env_var", None))
    if variables:
        request["environmentVariables"] = variables
    return request


def _upload_files(project_id: str, files: list[str] | None, api_key: str) -> list[dict]:
    """Upload every --file before the run is queued, after checking them all, so a bad file
    neither leaves a paid run without its data nor strands the files uploaded before it."""
    check_files(files)
    uploads = []
    for file_path in files or []:
        if render.styled():
            print(render.note(f"uploading {file_path}"), file=sys.stderr)
        uploads.append(upload_gym_file(project_id, file_path, api_key))
    return uploads


def _price(job: dict[str, Any]) -> str | None:
    if job.get("freeRun"):
        return "free run"
    cents = job.get("priceCents")
    return dollars(cents) if isinstance(cents, (int, float)) else None


def delivered_checkpoint(job: dict[str, Any]) -> str | None:
    """The checkpoint a finished run delivered (its result's ``checkpoint_id``), if any."""
    result = job.get("result")
    checkpoint = result.get("checkpoint_id") if isinstance(result, dict) else None
    return checkpoint if isinstance(checkpoint, str) and checkpoint else None


def _job_card(cmd: str, job: dict[str, Any]) -> str:
    status = str(job.get("status") or "")
    result = job.get("result")
    pairs: list[tuple[str, str | None]] = [
        ("status", render.badge(status) if status else None),
        ("message", job.get("message")),
        ("name", job.get("name")),
        ("project", job.get("projectId")),
        ("environment", job.get("environmentSlug")),
        ("repo", job.get("repoUrl")),
        ("base model", job.get("baseModel")),
        ("price", _price(job)),
        ("created", job.get("createdAt")),
        ("started", job.get("startedAt")),
        ("finished", job.get("finishedAt")),
        ("error", job.get("error")),
        ("checkpoint", delivered_checkpoint(job)),
        ("summary", result.get("summary") if isinstance(result, dict) else None),
    ]
    return f"{header(cmd)}\n  {job.get('jobId')}\n{_format_key_value_pairs(pairs)}"


def _print_job(cmd: str, job: dict[str, Any], args) -> None:
    if getattr(args, "json", False):
        print(json.dumps(job, indent=2))
    elif render.styled():
        print(_job_card(cmd, job))
        if delivered_checkpoint(job):
            print(render.arrow(f"serve it: {CLI_NAME} gym deploy {job.get('jobId')}"))
    else:
        # the delivered checkpoint last, empty until the run delivers one.
        print(
            f"{job.get('jobId')}\t{job.get('status')}\t{job.get('message') or ''}\t"
            f"{delivered_checkpoint(job) or ''}"
        )


def cmd_gym_start(args) -> int:
    request = build_start_request(args)
    api_key = gym_api_key()
    if getattr(args, "dry_run", False):
        return dry_run(request, getattr(args, "file", None), api_key, args)
    uploads = _upload_files(request["projectId"], getattr(args, "file", None), api_key)
    if uploads:
        request["datasetUploads"] = uploads
    job = start_gym_run(request, api_key)
    if getattr(args, "follow", False):
        show: Callable[[dict[str, Any]], None]
        if getattr(args, "json", False):
            # JSON lines throughout: the queued job, then each full message object.
            print(json.dumps(job), flush=True)
            show = _print_json_line
        else:
            # the id first, so a caller holding stdout still learns it, then the thread.
            print(job["jobId"], flush=True)
            show = _print_message
        return _follow(job["jobId"], api_key, list_gym_messages, show, follow=True)
    if getattr(args, "json", False):
        print(json.dumps(job, indent=2))
    elif render.styled():
        print(render.ok(f"gym run queued: {job['jobId']}"))
        print(_job_card("gym start", job))
        print(render.arrow(f"follow it: {CLI_NAME} gym status {job['jobId']}"))
    else:
        # only the id: `JOB=$(flash gym start ...)` is how an agent keeps hold of it.
        print(job["jobId"])
    return 0


def _short(text: Any, width: int = 60) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def cmd_gym_list(args) -> int:
    project = getattr(args, "project", None)
    if project:
        project = project_id_arg(project)
    jobs = list_gym_runs(gym_api_key(), project_id=project, limit=args.limit)
    if getattr(args, "json", False):
        print(json.dumps(jobs, indent=2))
        return 0
    if not render.styled():
        for job in jobs:
            print(
                f"{job.get('jobId')}\t{job.get('status')}\t{job.get('createdAt') or ''}\t"
                f"{_short(job.get('name') or job.get('prompt'))}"
            )
        return 0
    if not jobs:
        hint = f"no gym runs yet; start one with `{CLI_NAME} gym start`"
        print(render.empty("gym list", "gym runs", hint))
        return 0
    rows = [
        [
            str(job.get("jobId") or ""),
            str(job.get("status") or ""),
            str(job.get("createdAt") or ""),
            _short(job.get("name") or job.get("prompt"), 48),
        ]
        for job in jobs
    ]
    print(header("gym list", "gym runs"))
    print(_format_table(["RUN ID", "STATUS", "CREATED", "TASK"], rows))
    return 0


def cmd_gym_status(args) -> int:
    _print_job("gym status", get_gym_run(args.job_id, gym_api_key()), args)
    return 0


def cmd_gym_stop(args) -> int:
    job = stop_gym_run(args.job_id, gym_api_key())
    if render.styled() and not getattr(args, "json", False):
        print(render.ok(f"stop requested for gym run {job['jobId']}"))
    _print_job("gym stop", job, args)
    return 0


def cmd_gym_resume(args) -> int:
    message = (getattr(args, "message", None) or "").strip() or None
    job = resume_gym_run(args.job_id, gym_api_key(), message=message)
    if render.styled() and not getattr(args, "json", False):
        print(render.ok(f"gym run {job['jobId']} continues"))
    _print_job("gym resume", job, args)
    return 0


def cmd_gym_message(args) -> int:
    content = " ".join(args.text).strip()
    if not content:
        raise ClientError("the message is empty")
    message = message_gym_run(args.job_id, content, gym_api_key())
    if getattr(args, "json", False):
        print(json.dumps(message, indent=2))
    elif render.styled():
        print(render.ok("message sent; the agent reads it within seconds"))
    else:
        print(message.get("id") or "sent")
    return 0


# statuses a run can still change from; anything else is final for `messages --follow`.
_LIVE_STATUSES = frozenset({"queued", "running"})
FOLLOW_INTERVAL_SECONDS = 5.0


def _print_message(message: dict[str, Any]) -> None:
    author = str(message.get("author") or "user")
    when = str(message.get("createdAt") or "")
    content = str(message.get("content") or "")
    if render.styled():
        print(f"{render._dim(when)} {render._bold(author)}\n{content}\n")
    else:
        print(json.dumps(message))


def _print_json_line(row: dict[str, Any]) -> None:
    print(json.dumps(row))


def _print_activity(row: dict[str, Any]) -> None:
    when = str(row.get("created_at") or "")
    prefix = render._dim(when) if render.styled() else when
    print(f"{prefix} {row.get('content') or ''}")


def _follow(job_id: str, api_key: str, read, show, *, follow: bool) -> int:
    """Print each row ``read`` returns once; with ``follow``, keep polling until the run ends.

    A follow can last hours, so a transient read failure is retried (as `flash train`'s follow
    does) instead of ending it: the run is unaffected and still billing.
    """
    seen: set[str] = set()
    retry = _FollowRetry(job_id)
    while True:
        try:
            job = get_gym_run(job_id, api_key)
            rows = read(job, api_key)
        except ClientError as exc:
            if not follow:
                raise
            delay, reason = retry.note_failure(exc)
            _warn_follow_retry(None, job_id, reason, retry)
            time.sleep(delay)
            continue
        retry.reset()
        for row in rows:
            key = str(row.get("id") or json.dumps(row, sort_keys=True))
            if key not in seen:
                seen.add(key)
                show(row)
        sys.stdout.flush()
        if not follow or job.get("status") not in _LIVE_STATUSES:
            return 0
        time.sleep(FOLLOW_INTERVAL_SECONDS)


def cmd_gym_messages(args) -> int:
    """The run's chat thread: the agent's replies and questions, and what was sent to it."""
    api_key = gym_api_key()
    follow = bool(getattr(args, "follow", False))
    as_json = bool(getattr(args, "json", False))
    if as_json and not follow:
        print(json.dumps(list_gym_messages(get_gym_run(args.job_id, api_key), api_key), indent=2))
        return 0
    # --json --follow: each full message object as one JSON line, styled terminal or not.
    show = _print_json_line if as_json else _print_message
    return _follow(args.job_id, api_key, list_gym_messages, show, follow=follow)


def cmd_gym_logs(args) -> int:
    """The run's newest activity: what the agent ran, read and decided."""
    api_key = gym_api_key()
    follow = bool(getattr(args, "follow", False))

    def read(job: dict[str, Any], key: str) -> list[dict[str, Any]]:
        return gym_activity(job, key, limit=args.limit)

    if getattr(args, "json", False) and not follow:
        print(json.dumps(read(get_gym_run(args.job_id, api_key), api_key), indent=2))
        return 0
    show = _print_json_line if getattr(args, "json", False) else _print_activity
    return _follow(args.job_id, api_key, read, show, follow=follow)


def cmd_gym_secrets_set(args) -> int:
    """Store secrets on a project; every later gym run there gets them as env variables."""
    secrets = _environment_variables(args.pairs, label="secret")
    saved = set_project_secrets(project_id_arg(args.project), secrets, gym_api_key())
    if render.styled():
        print(render.ok(f"saved on the project: {', '.join(saved)}"))
    else:
        print("\n".join(saved))
    return 0
