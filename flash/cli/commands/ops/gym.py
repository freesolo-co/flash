"""`flash gym`: start and manage gym runs (Freesolo Agent Training jobs) with an API key.

A gym run is the job gym.freesolo.co's Agent Training page starts: a researcher agent trains a
model for the task prompt within a fixed GPU-hour budget and time limit, then delivers the
checkpoint it chose. These commands let a person's own agent do the same from a shell.

Every command has three renderings: a styled card on a terminal, a bare machine line when piped
(`start` prints only the job id, so `JOB=$(flash gym start ...)` works), and `--json` for the
backend's full job object.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from flash._internal.channel import CLI_NAME
from flash.cli.commands.ops.gym_billing import delivered_checkpoint, deploy_hint, dry_run
from flash.cli.ui import render
from flash.cli.ui.render import _format_key_value_pairs, _format_table, header
from flash.client import ClientError
from flash.client.config import load_credentials
from flash.client.gym import (
    MAX_UPLOAD_FILES,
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
from flash.client.http import has_freesolo_backend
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


def _api_key(feature: str = "gym runs") -> str:
    """The stored key, refusing on a self-hosted plane: gym runs and credits live only on
    hosted Freesolo."""
    from flash.cli.commands.ops.account import unavailable_without_a_freesolo_backend

    api_url, api_key = load_credentials()
    if not has_freesolo_backend(api_url):
        if feature == "credits":
            raise unavailable_without_a_freesolo_backend(
                "credits",
                because="credits are billed by the hosted Freesolo platform, not by the plane",
                instead="a self-hosted plane has no credit balance",
            )
        raise unavailable_without_a_freesolo_backend(
            "gym runs",
            because="Agent Training runs on the hosted Freesolo platform, not on the plane",
            instead=f"train directly with `{CLI_NAME} train configs/sft.toml`",
        )
    if not api_key:
        raise ClientError(
            f"not logged in. Run `{CLI_NAME} login` with your freesolo API key "
            "(or set FREESOLO_API_KEY)"
        )
    return api_key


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


def _environment_variables(pairs: list[str] | None) -> dict[str, str]:
    """`--env-var KEY=VALUE`, or a bare `KEY` read from this shell so secrets stay off argv."""
    variables: dict[str, str] = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not key:
            raise ClientError(f"--env-var needs KEY=VALUE or KEY, got {pair!r}")
        if not sep:
            if key not in os.environ:
                raise ClientError(f"--env-var {key}: no {key} in this shell's environment")
            value = os.environ[key]
        variables[key] = value
    return variables


def build_start_request(args) -> dict[str, Any]:
    """The backend's TrainingRunRequest body from `flash gym start` arguments."""
    try:
        project_id = require_project_id(args.project)
    except (TypeError, ValueError) as exc:
        raise ClientError(f"--project must be a project UUID: {exc}") from exc
    request: dict[str, Any] = {"projectId": project_id, "prompt": _read_prompt(args)}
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
    """Upload every --file before the run is queued, so a bad file never leaves a paid run
    without its data."""
    files = files or []
    if len(files) > MAX_UPLOAD_FILES:
        raise ClientError(f"at most {MAX_UPLOAD_FILES} --file uploads per run")
    uploads = []
    for file_path in files:
        if render.styled():
            print(render.note(f"uploading {file_path}"), file=sys.stderr)
        uploads.append(upload_gym_file(project_id, file_path, api_key))
    return uploads


def _price(job: dict[str, Any]) -> str | None:
    if job.get("freeRun"):
        return "free run"
    cents = job.get("priceCents")
    return f"${int(cents) / 100:.2f}" if isinstance(cents, (int, float)) else None


def _job_card(cmd: str, job: dict[str, Any], desc: str | None = None) -> str:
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
    return f"{header(cmd, desc)}\n  {job.get('jobId')}\n{_format_key_value_pairs(pairs)}"


def _print_job(cmd: str, job: dict[str, Any], args, desc: str | None = None) -> None:
    if getattr(args, "json", False):
        print(json.dumps(job, indent=2))
    elif render.styled():
        print(_job_card(cmd, job, desc))
        hint = deploy_hint(job)
        if hint:
            print(render.arrow(hint))
    else:
        # the delivered checkpoint last, empty until the run delivers one.
        print(
            f"{job.get('jobId')}\t{job.get('status')}\t{job.get('message') or ''}\t"
            f"{delivered_checkpoint(job) or ''}"
        )


def cmd_gym_start(args) -> int:
    request = build_start_request(args)
    api_key = _api_key()
    if getattr(args, "dry_run", False):
        return dry_run(request, getattr(args, "file", None), api_key, args)
    uploads = _upload_files(request["projectId"], getattr(args, "file", None), api_key)
    if uploads:
        request["datasetUploads"] = uploads
    job = start_gym_run(request, api_key)
    if getattr(args, "follow", False):
        if getattr(args, "json", False):
            # JSON lines throughout: the queued job, then each full message object.
            print(json.dumps(job), flush=True)
            show = _print_json_line
        else:
            # the id first, so a caller holding stdout still learns it, then the thread.
            print(job["jobId"], flush=True)
            show = _print_message
        return _follow(job["jobId"], api_key, _read_messages, show, follow=True)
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
        try:
            project = require_project_id(project)
        except (TypeError, ValueError) as exc:
            raise ClientError(f"--project must be a project UUID: {exc}") from exc
    jobs = list_gym_runs(_api_key(), project_id=project, limit=args.limit)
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
    _print_job("gym status", get_gym_run(args.job_id, _api_key()), args)
    return 0


def cmd_gym_stop(args) -> int:
    job = stop_gym_run(args.job_id, _api_key())
    if render.styled() and not getattr(args, "json", False):
        print(render.ok(f"stop requested for gym run {job['jobId']}"))
    _print_job("gym stop", job, args)
    return 0


def cmd_gym_resume(args) -> int:
    message = (getattr(args, "message", None) or "").strip() or None
    job = resume_gym_run(args.job_id, _api_key(), message=message)
    if render.styled() and not getattr(args, "json", False):
        print(render.ok(f"gym run {job['jobId']} continues"))
    _print_job("gym resume", job, args)
    return 0


def cmd_gym_message(args) -> int:
    content = " ".join(args.text).strip()
    if not content:
        raise ClientError("the message is empty")
    message = message_gym_run(args.job_id, content, _api_key())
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
        print(json.dumps({"author": author, "createdAt": when, "content": content}))


def _print_json_line(row: dict[str, Any]) -> None:
    print(json.dumps(row))


def _read_messages(job: dict[str, Any], api_key: str) -> list[dict[str, Any]]:
    return list_gym_messages(job, api_key)


def _print_activity(row: dict[str, Any]) -> None:
    when = str(row.get("created_at") or "")
    prefix = render._dim(when) if render.styled() else when
    print(f"{prefix} {row.get('content') or ''}")


def _follow(job_id: str, api_key: str, read, show, *, follow: bool) -> int:
    """Print each row ``read`` returns once; with ``follow``, keep polling until the run ends."""
    seen: set[str] = set()
    while True:
        job = get_gym_run(job_id, api_key)
        for row in read(job, api_key):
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
    api_key = _api_key()
    follow = bool(getattr(args, "follow", False))
    as_json = bool(getattr(args, "json", False))
    if as_json and not follow:
        print(json.dumps(list_gym_messages(get_gym_run(args.job_id, api_key), api_key), indent=2))
        return 0
    # --json --follow: each full message object as one JSON line, styled terminal or not.
    show = _print_json_line if as_json else _print_message
    return _follow(args.job_id, api_key, _read_messages, show, follow=follow)


def cmd_gym_logs(args) -> int:
    """The run's newest activity: what the agent ran, read and decided."""
    api_key = _api_key()
    follow = bool(getattr(args, "follow", False))

    def read(job: dict[str, Any], key: str) -> list[dict[str, Any]]:
        return gym_activity(job, key, limit=args.limit)

    if getattr(args, "json", False) and not follow:
        print(json.dumps(read(get_gym_run(args.job_id, api_key), api_key), indent=2))
        return 0
    show = (lambda row: print(json.dumps(row))) if getattr(args, "json", False) else _print_activity
    return _follow(args.job_id, api_key, read, show, follow=follow)


def cmd_gym_secrets_set(args) -> int:
    """Store secrets on a project; every later gym run there gets them as env variables."""
    try:
        project_id = require_project_id(args.project)
    except (TypeError, ValueError) as exc:
        raise ClientError(f"--project must be a project UUID: {exc}") from exc
    secrets = _environment_variables(args.pairs)
    saved = set_project_secrets(project_id, secrets, _api_key())
    if render.styled():
        print(render.ok(f"saved on the project: {', '.join(saved)}"))
    else:
        print("\n".join(saved))
    return 0
