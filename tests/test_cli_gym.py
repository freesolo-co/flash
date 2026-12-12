"""`flash gym`: gym runs (Freesolo Agent Training jobs) driven by an API key.

Drives ``main()`` against a fake HTTP transport, so the request each command sends (route, method,
bearer key, body) and what it prints are asserted together, without a backend.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import flash.cli.parsing.main as cli
from flash.cli.commands.ops import account as account_commands
from flash.cli.commands.ops import gym as gym_commands
from tests._helpers.wire_headers import sent_headers

PROJECT = "11111111-1111-4111-8111-111111111111"
TASK = "22222222-2222-4222-8222-222222222222"
JOB = "33333333-3333-4333-8333-333333333333"
PROMPT = "Train a model that answers support questions about our product."
BASE = "https://freesolo.test"


def _job(**overrides: Any) -> dict[str, Any]:
    return {
        "jobId": JOB,
        "projectId": PROJECT,
        "trainingTaskId": TASK,
        "status": "queued",
        "message": "Training job queued.",
        "priceCents": 7_500,
        "freeRun": False,
        **overrides,
    }


class _Response:
    status = 200

    def __init__(self, payload: Any):
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._body


@pytest.fixture
def backend(monkeypatch):
    """Hosted credentials plus a fake backend; returns the requests it received."""
    seen: list[dict[str, Any]] = []
    replies: dict[tuple[str, str], Any] = {}

    def urlopen(req, timeout=None):
        path = req.full_url.removeprefix(BASE)
        seen.append(
            {
                "method": req.method,
                "path": path,
                "auth": sent_headers(req).get("Authorization"),
                "body": json.loads(req.data) if req.data else None,
            }
        )
        route = path.split("?", 1)[0]
        return _Response(replies[(req.method, route)])

    monkeypatch.setenv("FREESOLO_BASE_URL", BASE)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(
        gym_commands, "load_credentials", lambda: ("https://flash.freesolo.co", "fslo-key")
    )
    return (seen, replies)


def _run(argv: list[str]) -> int:
    return cli.main(argv)


def test_start_sends_the_run_request_and_prints_only_the_id(backend, monkeypatch, capsys) -> None:
    seen, replies = backend
    replies[("POST", "/api/training/jobs")] = {"ok": True, "job": _job()}
    monkeypatch.setenv("HF_TOKEN", "hf-secret")

    code = _run(
        [
            "gym",
            "start",
            "--project",
            PROJECT.upper(),
            "--prompt",
            f"  {PROMPT}  ",
            "--name",
            "support bot",
            "--env",
            "acme/support/support-env",
            "--base-model",
            "Qwen/Qwen3.5-9B-Base",
            "--thinking",
            "--include-traces",
            "--env-var",
            "MODE=fast",
            "--env-var",
            "HF_TOKEN",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out == f"{JOB}\n"
    assert seen == [
        {
            "method": "POST",
            "path": "/api/training/jobs",
            "auth": "Bearer fslo-key",
            "body": {
                "action": "training",
                "projectId": PROJECT,
                "prompt": PROMPT,
                "name": "support bot",
                "environmentSlug": "acme/support/support-env",
                "baseModel": "Qwen/Qwen3.5-9B-Base",
                "thinking": True,
                "includeTraces": True,
                # a bare KEY is copied from the shell, so the secret never sat on argv.
                "environmentVariables": {"MODE": "fast", "HF_TOKEN": "hf-secret"},
            },
        }
    ]


def test_start_reads_the_prompt_from_a_file(backend, tmp_path, capsys) -> None:
    seen, replies = backend
    replies[("POST", "/api/training/jobs")] = {"ok": True, "job": _job()}
    prompt_file = tmp_path / "task.md"
    prompt_file.write_text(PROMPT + "\n", encoding="utf-8")

    code = _run(["gym", "start", "--project", PROJECT, "--prompt-file", str(prompt_file), "--json"])

    assert code == 0
    assert json.loads(capsys.readouterr().out)["jobId"] == JOB
    assert seen[0]["body"] == {"action": "training", "projectId": PROJECT, "prompt": PROMPT}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--project", PROJECT, "--prompt", "too short"], "20-8000 characters"),
        (["--project", "not-a-uuid", "--prompt", PROMPT], "--project must be a project UUID"),
        (
            ["--project", PROJECT, "--prompt", PROMPT, "--env-var", "FLASH_GYM_UNSET_VAR"],
            "no FLASH_GYM_UNSET_VAR",
        ),
    ],
)
def test_start_refuses_bad_input_before_any_request(
    backend, monkeypatch, capsys, argv, message
) -> None:
    seen, _replies = backend
    monkeypatch.delenv("FLASH_GYM_UNSET_VAR", raising=False)

    assert _run(["gym", "start", *argv]) == 1
    assert message in capsys.readouterr().err
    assert seen == []


def test_start_surfaces_the_backends_refusal(backend, monkeypatch, capsys) -> None:
    import io
    import urllib.error

    detail = "This project trains hands-on with the Flash CLI, so Agent Training is not available"

    def refuse(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 409, "Conflict", {}, io.BytesIO(json.dumps({"detail": detail}).encode())
        )

    monkeypatch.setattr("urllib.request.urlopen", refuse)

    assert _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT]) == 1
    assert detail in capsys.readouterr().err


def test_list_narrows_to_a_project_and_prints_rows(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", "/api/training/jobs")] = {
        "ok": True,
        "jobs": [_job(status="running", createdAt="2026-12-11T00:00:00Z", prompt=PROMPT)],
    }

    assert _run(["gym", "list", "--project", PROJECT, "--limit", "5"]) == 0

    assert seen[0]["path"] == f"/api/training/jobs?limit=5&projectId={PROJECT}"
    assert capsys.readouterr().out.split("\t")[:3] == [JOB, "running", "2026-12-11T00:00:00Z"]


def test_status_reads_the_run_by_id_alone(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {
        "ok": True,
        "job": _job(status="succeeded", result={"checkpoint": "run-1/final"}),
    }

    assert _run(["gym", "status", JOB, "--json"]) == 0

    assert seen == [
        {
            "method": "GET",
            "path": f"/api/training/jobs/{JOB}",
            "auth": "Bearer fslo-key",
            "body": None,
        }
    ]
    assert json.loads(capsys.readouterr().out)["result"] == {"checkpoint": "run-1/final"}


def test_status_refuses_a_run_id_that_is_not_a_uuid(backend, capsys) -> None:
    seen, _replies = backend

    assert _run(["gym", "status", "../projects"]) == 1
    assert "must be a UUID" in capsys.readouterr().err
    assert seen == []


def test_stop_reads_the_run_then_stops_it_in_its_own_project(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {"ok": True, "job": _job(status="running")}
    replies[("POST", f"/api/training/jobs/{JOB}/stop")] = {
        "ok": True,
        "job": _job(status="user_stopped"),
    }

    assert _run(["gym", "stop", JOB]) == 0

    assert [(r["method"], r["path"]) for r in seen] == [
        ("GET", f"/api/training/jobs/{JOB}"),
        ("POST", f"/api/training/jobs/{JOB}/stop"),
    ]
    assert seen[1]["body"] == {"projectId": PROJECT, "trainingTaskId": TASK}
    assert capsys.readouterr().out.startswith(f"{JOB}\tuser_stopped")


def test_resume_passes_the_next_step_message(backend) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {"ok": True, "job": _job(status="failed")}
    replies[("POST", f"/api/training/jobs/{JOB}/resume")] = {"ok": True, "job": _job()}

    assert _run(["gym", "resume", JOB, "--message", "try a smaller lr"]) == 0

    assert seen[1]["body"] == {
        "projectId": PROJECT,
        "trainingTaskId": TASK,
        "message": "try a smaller lr",
    }


def test_message_steers_the_running_agent(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {"ok": True, "job": _job(status="running")}
    replies[("POST", f"/api/training/jobs/{JOB}/messages")] = {
        "ok": True,
        "message": {"id": "m-1"},
    }

    assert _run(["gym", "message", JOB, "focus", "on", "recall"]) == 0

    assert seen[1]["body"] == {
        "projectId": PROJECT,
        "trainingTaskId": TASK,
        "content": "focus on recall",
    }
    assert capsys.readouterr().out == "m-1\n"


def test_gym_refuses_on_a_self_hosted_plane(monkeypatch, capsys) -> None:
    monkeypatch.delenv("FREESOLO_BASE_URL", raising=False)
    monkeypatch.setattr(gym_commands, "load_credentials", lambda: ("http://plane:8080", "op"))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("hosted call"))

    assert _run(["gym", "list"]) == 1
    assert "not available on a self-hosted plane" in capsys.readouterr().err


def test_projects_create_agent_asks_for_an_agent_training_project(monkeypatch, capsys) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        account_commands, "load_credentials", lambda: ("https://flash.freesolo.co", "fslo-key")
    )

    def create(name, description, api_key, **kwargs):
        seen.update(name=name, kwargs=kwargs)
        return {"id": PROJECT}

    monkeypatch.setattr("flash.client.create_project", create)

    assert _run(["projects", "create", "Gym", "--agent"]) == 0
    assert capsys.readouterr().out == f"{PROJECT}\n"
    assert seen == {"name": "Gym", "kwargs": {"train_mode": "agent"}}


def test_create_project_sends_train_mode_only_when_asked(monkeypatch) -> None:
    from flash.client import create_project

    bodies: list[dict[str, Any]] = []

    def urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        return _Response({"id": PROJECT})

    monkeypatch.setenv("FREESOLO_BASE_URL", BASE)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    create_project("Plain", None, "fslo-key")
    create_project("Gym", None, "fslo-key", train_mode="agent")

    # a plain create keeps its old body, so it still works against a backend without the field.
    assert bodies == [
        {"name": "Plain", "description": None},
        {"name": "Gym", "description": None, "trainMode": "agent"},
    ]


def test_status_falls_back_to_the_run_list_on_an_older_backend(monkeypatch, capsys) -> None:
    import io
    import urllib.error

    seen: list[str] = []

    def urlopen(req, timeout=None):
        path = req.full_url.removeprefix(BASE)
        seen.append(path)
        if path == f"/api/training/jobs/{JOB}":
            # an older backend still requires projectId/trainingTaskId on this read.
            body = json.dumps({"detail": [{"loc": ["query", "projectId"]}]}).encode()
            raise urllib.error.HTTPError(req.full_url, 422, "Unprocessable", {}, io.BytesIO(body))
        return _Response({"ok": True, "jobs": [_job(jobId="other"), _job(status="running")]})

    monkeypatch.setenv("FREESOLO_BASE_URL", BASE)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(
        gym_commands, "load_credentials", lambda: ("https://flash.freesolo.co", "fslo-key")
    )

    assert _run(["gym", "status", JOB, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "running"
    assert seen == [f"/api/training/jobs/{JOB}", "/api/training/jobs?limit=200"]


def test_messages_reads_the_thread_in_the_runs_own_project(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {"ok": True, "job": _job(status="running")}
    replies[("GET", f"/api/training/jobs/{JOB}/messages")] = {
        "ok": True,
        "messages": [
            {"id": "m-1", "author": "agent", "content": "Budget for the judge?", "createdAt": "t1"},
            {"id": "m-2", "author": "user", "content": "$20", "createdAt": "t2"},
        ],
    }

    assert _run(["gym", "messages", JOB]) == 0

    assert seen[1]["path"] == (
        f"/api/training/jobs/{JOB}/messages?projectId={PROJECT}&trainingTaskId={TASK}"
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(m["author"], m["content"]) for m in lines] == [
        ("agent", "Budget for the judge?"),
        ("user", "$20"),
    ]


def test_messages_follow_prints_new_messages_until_the_run_ends(
    backend, monkeypatch, capsys
) -> None:
    del backend  # credentials only: this test answers every request itself.
    monkeypatch.setattr(gym_commands, "FOLLOW_INTERVAL_SECONDS", 0)
    statuses = iter(["running", "succeeded"])
    threads = iter(
        [
            [{"id": "m-1", "content": "a"}],
            [{"id": "m-1", "content": "a"}, {"id": "m-2", "content": "b"}],
        ]
    )

    def urlopen(req, timeout=None):
        path = req.full_url.removeprefix(BASE).split("?", 1)[0]
        if path.endswith("/messages"):
            return _Response({"ok": True, "messages": next(threads)})
        return _Response({"ok": True, "job": _job(status=next(statuses))})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert _run(["gym", "messages", JOB, "--follow"]) == 0
    printed = [json.loads(line)["content"] for line in capsys.readouterr().out.splitlines()]
    # each message once, and the follow ends with the run.
    assert printed == ["a", "b"]


def test_logs_prints_the_activity_oldest_first(backend, capsys) -> None:
    seen, replies = backend
    replies[("GET", f"/api/training/jobs/{JOB}")] = {"ok": True, "job": _job()}
    replies[("GET", f"/api/training/jobs/{JOB}/page")] = {
        "ok": True,
        "job": _job(),
        "activity": [
            {"created_at": "t2", "content": "second"},
            {"created_at": "t1", "content": "first"},
        ],
    }

    assert _run(["gym", "logs", JOB, "--limit", "2"]) == 0

    assert seen[1]["path"] == (
        f"/api/training/jobs/{JOB}/page?projectId={PROJECT}&trainingTaskId={TASK}"
        "&limit=1&activityLimit=2"
    )
    assert capsys.readouterr().out == "t1 first\nt2 second\n"


def test_secrets_set_stores_project_secrets_from_the_shell(backend, monkeypatch, capsys) -> None:
    seen, replies = backend
    replies[("POST", "/api/training/secrets")] = {"ok": True, "saved": ["JUDGE_KEY", "MODE"]}
    monkeypatch.setenv("JUDGE_KEY", "sk-judge")

    assert _run(["gym", "secrets", "set", "--project", PROJECT, "JUDGE_KEY", "MODE=fast"]) == 0

    assert seen[0]["body"] == {
        "projectId": PROJECT,
        "secrets": {"JUDGE_KEY": "sk-judge", "MODE": "fast"},
    }
    assert capsys.readouterr().out == "JUDGE_KEY\nMODE\n"


def test_start_does_not_offer_a_researcher_choice(backend, capsys) -> None:
    # the platform picks the researcher; the CLI must not let a run choose one.
    seen, _replies = backend

    with pytest.raises(SystemExit) as exc_info:
        _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT, "--researcher", "x"])

    assert exc_info.value.code == 2
    assert seen == []


def test_start_uploads_files_then_queues_the_run_with_them(
    backend, monkeypatch, tmp_path, capsys
) -> None:
    seen, replies = backend
    data = tmp_path / "train.jsonl"
    data.write_bytes(b'{"input": "hi"}\n')
    puts: list[tuple[str, bytes, str]] = []
    object_path = f"org/{PROJECT}/u-train.jsonl"
    replies[("POST", "/api/training/datasets/upload-url")] = {
        "name": "train.jsonl",
        "size": data.stat().st_size,
        "path": object_path,
        "uploadUrl": "https://storage.test/sign/train.jsonl?token=t",
    }
    replies[("POST", "/api/training/jobs")] = {"ok": True, "job": _job()}
    fake = __import__("urllib.request").request.urlopen

    def urlopen(req, timeout=None):
        if req.full_url.startswith("https://storage.test/"):
            body = req.data.read()
            puts.append((req.get_method(), body, req.get_header("Content-type")))
            return _Response({})
        return fake(req, timeout)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert (
        _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT, "--file", str(data)]) == 0
    )

    assert seen[0]["body"] == {
        "projectId": PROJECT,
        "fileName": "train.jsonl",
        "size": data.stat().st_size,
    }
    assert puts == [("PUT", b'{"input": "hi"}\n', "application/octet-stream")]
    assert seen[-1]["body"]["datasetUploads"] == [
        {"name": "train.jsonl", "path": object_path, "size": data.stat().st_size}
    ]
    assert capsys.readouterr().out == f"{JOB}\n"


def test_start_with_a_missing_file_queues_nothing(backend, capsys) -> None:
    seen, _replies = backend

    code = _run(
        ["gym", "start", "--project", PROJECT, "--prompt", PROMPT, "--file", "/no/such.jsonl"]
    )

    assert code == 1
    assert "no such file" in capsys.readouterr().err
    assert seen == []


def test_start_follow_prints_the_id_then_the_thread(backend, monkeypatch, capsys) -> None:
    del backend
    monkeypatch.setattr(gym_commands, "FOLLOW_INTERVAL_SECONDS", 0)
    statuses = iter(["running", "succeeded"])

    def urlopen(req, timeout=None):
        path = req.full_url.removeprefix(BASE).split("?", 1)[0]
        if req.get_method() == "POST":
            return _Response({"ok": True, "job": _job()})
        if path.endswith("/messages"):
            return _Response(
                {"ok": True, "messages": [{"id": "m-1", "author": "agent", "content": "hi"}]}
            )
        return _Response({"ok": True, "job": _job(status=next(statuses))})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT, "-f"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == JOB
    assert [json.loads(line)["content"] for line in lines[1:]] == ["hi"]


def test_logs_follow_prints_each_new_row_once(backend, monkeypatch, capsys) -> None:
    del backend
    monkeypatch.setattr(gym_commands, "FOLLOW_INTERVAL_SECONDS", 0)
    statuses = iter(["running", "failed"])
    pages = iter(
        [
            [{"id": "a", "created_at": "t1", "content": "one"}],
            [
                {"id": "b", "created_at": "t2", "content": "two"},
                {"id": "a", "created_at": "t1", "content": "one"},
            ],
        ]
    )

    def urlopen(req, timeout=None):
        if "/page" in req.full_url:
            return _Response({"ok": True, "job": _job(), "activity": next(pages)})
        return _Response({"ok": True, "job": _job(status=next(statuses))})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert _run(["gym", "logs", JOB, "-f"]) == 0
    assert capsys.readouterr().out == "t1 one\nt2 two\n"


def test_start_offers_only_trainable_base_models(backend, capsys) -> None:
    seen, _replies = backend

    with pytest.raises(SystemExit) as exc_info:
        _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT, "--base-model", "gpt-4"])

    assert exc_info.value.code == 2
    assert seen == []


def test_projects_list_shows_which_projects_take_gym_runs(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        account_commands, "load_credentials", lambda: ("https://flash.freesolo.co", "fslo-key")
    )
    monkeypatch.setattr(
        "flash.client.list_projects",
        lambda api_key: [
            {"id": PROJECT, "name": "Gym", "train_mode": "agent"},
            {"id": TASK, "name": "Bare", "train_mode": None},
        ],
    )

    assert _run(["projects", "list"]) == 0
    assert capsys.readouterr().out == f"{PROJECT}\tGym\tagent\n{TASK}\tBare\t-\n"


def test_a_billing_refusal_reads_as_a_sentence(backend, monkeypatch, capsys) -> None:
    import io
    import urllib.error

    detail = {"error": "This custom model costs $75. Add credits.", "code": "insufficient_balance"}

    def refuse(req, timeout=None):
        body = json.dumps({"detail": detail}).encode()
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(body))

    monkeypatch.setattr("urllib.request.urlopen", refuse)

    assert _run(["gym", "start", "--project", PROJECT, "--prompt", PROMPT]) == 1
    assert capsys.readouterr().err == "error: This custom model costs $75. Add credits.\n"
