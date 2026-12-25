"""The control plane's routing-round I/O: scorer package, spec, serving, backend, River, deploy."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from flash.routing.prompt import SYSTEM_PROMPT
from flash.server.domain.ops import judge, routing_io
from flash.server.domain.ops.routing_pipeline import RoundAborted, RoundStopped
from flash.server.routes import runs as runs_route

BACKEND = "https://api.freesolo.test"
PROJECT = "4f2c1f5e-8c1a-4b55-9a3c-2d7e8f9a0b1c"
KEY = {"id": 7, "auth_kind": "internal"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "internal-secret")
    monkeypatch.setenv("FREESOLO_BASE_URL", BACKEND)
    monkeypatch.delenv("FLASH_STANDALONE", raising=False)
    monkeypatch.setattr(routing_io, "internal_key_row", lambda: KEY)
    from flash.server.domain.registry import environment_registry, projects

    monkeypatch.setattr(
        projects,
        "require_internal_publish_scope",
        lambda *, project_id, org_id: (project_id, "routers", "org-1"),
    )
    monkeypatch.setattr(environment_registry, "record_published_environment", lambda **kw: True)
    monkeypatch.setattr(environment_registry, "record_environment_use", lambda **kw: True)


def _io(handler=None):
    client = httpx.Client(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(200))))
    return routing_io.PlaneRoundIO(supervisor="sup", client=client)


# ---------------------------------------------------------------------------------------------
# scorer package and spec


def test_scorer_package_loads_as_an_sft_environment(tmp_path):
    from flash.engine.profiling.dataset_profile import _contract_text, _RawRecordEnvironment
    from flash.envs.loading.loader import _load_resolved_freesolo_environment

    records = [
        {"input": "Candidate model: a\nReference model: b\n\nRequest:\nuser: hi", "output": "Y"},
        {"input": "Candidate model: a\nReference model: b\n\nRequest:\nuser: yo", "output": "N"},
    ]
    routing_io.write_scorer_package(tmp_path, records)
    env = _load_resolved_freesolo_environment(
        "org-1/routers/routing-test", str(tmp_path / "environment.py"), {}
    )
    rows = env.dataset()
    assert len(rows) == 2
    assert env.prompt_messages(rows[0]) == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": records[0]["input"]},
    ]
    profile = _RawRecordEnvironment(records, tmp_path, _contract_text(tmp_path, {}))
    assert profile.prompt_messages(records[0]) == env.prompt_messages(rows[0])
    assert env.sft_completion(rows[1]) == [{"role": "assistant", "content": "N"}]
    assert env.reward("Y", rows[0]) == 1.0
    assert env.reward("N", rows[0]) == 0.0


def test_scorer_spec_is_a_rank_32_spot_one_gpu_sft_of_qwen_0_8b():
    from flash.schema import spec_from_dict
    from flash.server.domain.registry import envs

    slug = routing_io.env_slug("org-1", PROJECT, "Round-2")
    assert slug.startswith("org-1/routers/routing-")
    assert slug != routing_io.env_slug("org-1", PROJECT, "round-2")
    assert envs.canonical_env_id(slug) == slug
    spec = spec_from_dict(
        routing_io.scorer_spec(slug, PROJECT), run_id="flash-1-abc", project_required=True
    )
    assert spec.model == "Qwen/Qwen3.5-0.8B"
    assert spec.algorithm == "sft"
    assert spec.project == PROJECT
    assert spec.thinking is False
    assert spec.environment.id == slug
    assert spec.train.lora_rank == 32
    assert spec.gpu.spot is True
    assert spec.gpu.max_count == 1


def test_routing_scorer_package_is_private_even_with_known_digest(monkeypatch):
    from flash.server.domain.registry import blob_envs, envs

    slug = routing_io.env_slug("org-1", PROJECT, "round-1")
    monkeypatch.setattr(blob_envs, "download", lambda *a: pytest.fail("foreign download"))
    with pytest.raises(envs.EnvPublishError) as exc:
        envs.download_package(slug=slug, key={"org_slug": "other"}, revision="a" * 40)
    assert exc.value.status == 403


def test_project_must_belong_to_org_before_publishing_or_submitting(monkeypatch):
    from fastapi import HTTPException

    from flash.envs.registry import packages
    from flash.server.domain.registry import projects
    from flash.server.platform import db

    def refuse(*, project_id, org_id):
        assert (project_id, org_id) == (PROJECT, "other")
        raise HTTPException(404, "project not found")

    monkeypatch.setattr(db, "run_owner", lambda run_id: None)
    monkeypatch.setattr(projects, "require_internal_publish_scope", refuse)
    monkeypatch.setattr(packages, "publish_directory", lambda *a: pytest.fail("published"))
    with pytest.raises(HTTPException) as exc:
        _io().submit_scorer("round-1", "other", PROJECT, [], "run-1")
    assert exc.value.status_code == 404


@pytest.mark.parametrize("owner", [None, 7])
def test_submit_scorer_publishes_the_package_and_submits_a_billed_run(monkeypatch, owner):
    import flash.runner.lifecycle.submit as run_submission
    from flash.envs.registry import packages
    from flash.runner.lifecycle import status
    from flash.server.domain.registry import environment_registry
    from flash.server.platform import db

    published, recorded, submitted = {}, [], {}

    def publish(slug, root):
        published["slug"] = slug
        published["files"] = sorted(
            str(path.relative_to(root)) for path in Path(root).rglob("*") if path.is_file()
        )
        published["rows"] = (Path(root) / "dataset" / "train.jsonl").read_text().splitlines()
        return SimpleNamespace(revision="b" * 40)

    def missing(run_id):
        raise FileNotFoundError(run_id)

    def prepare_job(spec, **kwargs):
        submitted["prepare"] = (spec, kwargs)
        return SimpleNamespace(public_spec=spec, estimated_cost_usd=1.25)

    def submit_job(spec, **kwargs):
        submitted["submit"] = (spec, kwargs)

    monkeypatch.setattr(packages, "publish_directory", publish)
    monkeypatch.setattr(status, "get_status", missing)
    monkeypatch.setattr(
        environment_registry,
        "record_published_environment",
        lambda **kw: published.update(mirror=kw) or True,
    )
    monkeypatch.setattr(run_submission, "prepare_job", prepare_job)
    monkeypatch.setattr(run_submission, "submit_job", submit_job)
    monkeypatch.setattr(db, "record_run", lambda *a, **k: recorded.append((a, k)))
    monkeypatch.setattr(db, "run_owner", lambda run_id: owner)
    prechecks = []
    monkeypatch.setattr(
        runs_route, "_precheck_budget_or_block", lambda **kwargs: prechecks.append(kwargs)
    )
    records = [{"input": "x", "output": "Y"}]
    run_id = "flash-1-abcdef12"
    assert _io().submit_scorer("round-1", "org-1", PROJECT, records, run_id) is None

    assert published["slug"] == routing_io.env_slug("org-1", PROJECT, "round-1")
    assert published["mirror"] == {
        "slug": published["slug"],
        "project_id": PROJECT,
        "key": {**KEY, "org_id": "org-1"},
    }
    assert published["files"] == [
        "TRAINING_CONTRACT.md",
        "dataset/train.jsonl",
        "environment.py",
        "pyproject.toml",
    ]
    assert [json.loads(line) for line in published["rows"]] == records
    spec, prepare_kwargs = submitted["prepare"]
    assert spec.run_id == run_id
    assert spec.environment.id == published["slug"]
    assert prepare_kwargs == {
        "billing_context": {"org_id": "org-1"},
        "platform_context": {"org_id": "org-1", "project_id": PROJECT},
        "owner_key_id": 7,
    }
    _, submit_kwargs = submitted["submit"]
    assert submit_kwargs["background"] is True
    assert submit_kwargs["supervisor"] == "sup"
    assert submit_kwargs["billing_context"] == {"org_id": "org-1"}
    assert spec.environment.resolved_sha == "b" * 40
    assert recorded == ([((run_id, 7), {"org_id": "org-1"})] if owner is None else [])
    assert prechecks == [{"run_id": run_id, "estimate_usd": 1.25, "org_id": "org-1"}]


def test_submit_scorer_is_a_no_op_for_a_run_already_recorded(monkeypatch):
    from flash.envs.registry import packages
    from flash.server.platform import db

    def unexpected(*args, **kwargs):
        raise AssertionError("a recorded scorer run must not be published or submitted again")

    monkeypatch.setattr(db, "run_owner", lambda run_id: 7)
    from flash.runner.lifecycle import status

    persisted = SimpleNamespace(spec={"project": PROJECT}, billing_context={"org_id": "org-1"})
    monkeypatch.setattr(status, "get_status", lambda run_id: persisted)
    monkeypatch.setattr(packages, "publish_directory", unexpected)
    monkeypatch.setattr(db, "record_run", unexpected)
    _io().submit_scorer("round-1", "org-1", PROJECT, [{"input": "x", "output": "Y"}], "run-1")


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (402, "cannot cover the scorer training run"),
        (502, "billing check failed"),
    ],
)
def test_submit_scorer_aborts_when_the_org_cannot_pay(monkeypatch, status, message):
    from fastapi import HTTPException

    import flash.runner.lifecycle.submit as run_submission
    from flash.envs.registry import packages
    from flash.server.platform import db

    def refuse(**kwargs):
        raise HTTPException(status_code=status, detail="nope")

    def unexpected(*args, **kwargs):
        raise AssertionError("an unaffordable scorer run must not be recorded or submitted")

    monkeypatch.setattr(db, "run_owner", lambda run_id: None)
    monkeypatch.setattr(
        packages, "publish_directory", lambda *a: SimpleNamespace(revision="b" * 40)
    )
    monkeypatch.setattr(
        run_submission,
        "prepare_job",
        lambda spec, **kwargs: SimpleNamespace(public_spec=spec, estimated_cost_usd=3.0),
    )
    monkeypatch.setattr(runs_route, "_precheck_budget_or_block", refuse)
    monkeypatch.setattr(db, "record_run", unexpected)
    monkeypatch.setattr(run_submission, "submit_job", unexpected)
    with pytest.raises(RoundAborted, match=message):
        _io().submit_scorer(
            "round-1", "org-1", PROJECT, [{"input": "x", "output": "Y"}], "flash-1-abcdef12"
        )


# ---------------------------------------------------------------------------------------------
# waiting for and deploying the scorer


def _statuses(monkeypatch, states):
    from flash.runner.lifecycle import status as run_status

    sequence = list(states)

    def get_status(run_id):
        state, deployments = sequence.pop(0) if len(sequence) > 1 else sequence[0]
        return SimpleNamespace(state=state, error="boom", deployments=deployments, spec={})

    monkeypatch.setattr(run_status, "get_status", get_status)


def test_wait_scorer_deploys_the_final_checkpoint_and_waits_until_ready(monkeypatch):
    from flash.server.routes import serving

    monkeypatch.setattr(routing_io, "TRAIN_POLL_S", 0)
    deploys = []
    monkeypatch.setattr(serving, "deploy", lambda *args: deploys.append(args))
    ready = {
        "run-1/final": {
            "state": "ready",
            "checkpoint_id": "run-1/final",
            "checkpoint_step": None,
            "verified_at": 10,
            "deployment_generation": "abc",
        }
    }
    _statuses(
        monkeypatch,
        [("queued", {}), ("running", {}), ("done", {}), ("done", {}), ("deployed", ready)],
    )
    checkpoint = _io().wait_scorer("run-1", "org-1", PROJECT, lambda: False)
    assert checkpoint == "run-1/final"
    assert deploys == [("run-1", KEY, {"checkpoint_id": "run-1/final"}, "org-1", PROJECT)]


def test_wait_scorer_does_not_redeploy_an_in_progress_deployment(monkeypatch):
    from flash.server.routes import serving

    monkeypatch.setattr(routing_io, "TRAIN_POLL_S", 0)
    monkeypatch.setattr(serving, "deploy", lambda *args: pytest.fail("deployed twice"))
    deploying = {"run-1/final": {"state": "deploying"}}
    _statuses(
        monkeypatch,
        [
            ("done", deploying),
            ("done", deploying),
            (
                "deployed",
                {
                    "run-1/final": {
                        "state": "ready",
                        "checkpoint_id": "run-1/final",
                        "checkpoint_step": None,
                        "verified_at": 10,
                        "deployment_generation": "abc",
                    }
                },
            ),
        ],
    )
    assert _io().wait_scorer("run-1", "org-1", PROJECT, lambda: False) == "run-1/final"


@pytest.mark.parametrize(
    ("states", "message"),
    [
        ([("failed", {})], "scorer training run run-1 failed: boom"),
        ([("done", {"run-1/final": {"state": "failed", "error": "no gpu"}})], "no gpu"),
    ],
)
def test_wait_scorer_aborts_on_failed_training_or_deployment(monkeypatch, states, message):
    _statuses(monkeypatch, states)
    with pytest.raises(RoundAborted, match=message):
        _io().wait_scorer("run-1", "org-1", PROJECT, lambda: False)


def test_wait_scorer_reports_a_refused_deploy(monkeypatch):
    from fastapi import HTTPException

    from flash.server.routes import serving

    def refuse(*args):
        raise HTTPException(409, "no hf_repo")

    monkeypatch.setattr(serving, "deploy", refuse)
    _statuses(monkeypatch, [("done", {})])
    with pytest.raises(RoundAborted, match="refused: no hf_repo"):
        _io().wait_scorer("run-1", "org-1", PROJECT, lambda: False)


def test_wait_scorer_stops_with_the_runner(monkeypatch):
    _statuses(monkeypatch, [("running", {})])
    with pytest.raises(RoundStopped):
        _io().wait_scorer("run-1", "org-1", PROJECT, lambda: True)


# ---------------------------------------------------------------------------------------------
# generation


@pytest.fixture
def sent(monkeypatch):
    from flash.server.domain.ops import score_batches

    calls = []

    def send(row, key, request, **kwargs):
        calls.append((row, key, request, kwargs))
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(score_batches, "_send_request", send)
    return calls


def test_freesolo_replays_go_through_serving_as_zero_dollar_traffic(sent, monkeypatch):
    from flash.runner.lifecycle import status as run_status

    body = {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}
    io = _io()
    io.chat("org-1", {"provider": "freesolo", "model": "Qwen/Qwen3.5-9B"}, body)
    monkeypatch.setattr(
        run_status, "get_status", lambda run_id: SimpleNamespace(spec={"project": PROJECT})
    )
    io.chat("org-1", {"provider": "freesolo", "model": "run-7/step-3"}, body)
    (base_row, key, request, kwargs), (ckpt_row, _, _, _) = sent
    assert base_row == {
        "run_id": None,
        "target": "Qwen/Qwen3.5-9B",
        "org_id": "org-1",
        "project_id": None,
        "thinking": None,
        "api_key_id": None,
    }
    assert key == KEY
    assert request == {"messages": body["messages"], "max_tokens": 9}
    assert kwargs == {"traffic_source": "training_agent", "timeout_s": routing_io.REPLAY_TIMEOUT_S}
    assert ckpt_row["run_id"] == "run-7"
    assert ckpt_row["target"] == "run-7/step-3"
    assert ckpt_row["project_id"] == PROJECT


@pytest.mark.parametrize(
    ("settings", "thinking"),
    [
        ({"reasoning_effort": "high"}, True),
        ({"reasoning_effort": "none"}, False),
        ({"chat_template_kwargs": {"enable_thinking": True}}, True),
    ],
)
def test_base_model_replays_think_when_the_logged_request_did(sent, settings, thinking):
    body = {"model": "x", "messages": [{"role": "user", "content": "hi"}], **settings}
    _io().chat("org-1", {"provider": "freesolo", "model": "Qwen/Qwen3.5-9B"}, body)
    [(row, _, request, _)] = sent
    assert row["thinking"] is thinking
    assert request == {"messages": body["messages"], **settings}


@pytest.mark.parametrize(
    "answer", ["42", "The closing tag is </think>.", "<think>example</think>", ""]
)
def test_thinking_replays_are_judged_on_the_answer_alone(monkeypatch, answer):
    import flash.serve.deployment.deploy as serving_deploy
    from flash.serve.request.thinking import _balance_thinking_payload

    def base_chat(model, messages, *, thinking, **kwargs):
        assert thinking is True
        assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}
        message = {"content": answer, "reasoning_content": "six times seven"}
        response = {"choices": [{"message": message}]}
        _balance_thinking_payload(response, thinking=thinking)
        return response

    monkeypatch.setattr(serving_deploy, "base_chat", base_chat)
    body = {"messages": [{"role": "user", "content": "6*7?"}], "reasoning_effort": "high"}
    response = _io().chat("org-1", {"provider": "freesolo", "model": "Qwen/Qwen3.5-9B"}, body)
    assert response["choices"][0]["message"]["content"] == answer


def test_scorer_calls_ask_for_one_token_with_top_20_logprobs(sent):
    messages = [{"role": "user", "content": "x"}]
    _io().score("org-1", PROJECT, "run-1/final", messages)
    [(row, _, request, kwargs)] = sent
    assert row["target"] == "run-1/final"
    assert row["project_id"] == PROJECT
    assert request == {
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 20,
    }
    assert kwargs["traffic_source"] == "training_agent"


def test_external_replays_go_through_the_backend_upstream_with_the_internal_key():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hey"}}]})

    body = {"model": "router/acme", "messages": [{"role": "user", "content": "hi"}]}
    response = _io(handler).chat("org-1", {"provider": "openai", "model": "gpt-mini"}, body)
    assert response["choices"][0]["message"]["content"] == "hey"
    [request] = seen
    assert str(request.url) == f"{BACKEND}/api/routing/internal/upstream"
    assert request.headers["authorization"] == "Bearer internal-secret"
    assert json.loads(request.content) == {
        "org_id": "org-1",
        "provider": "openai",
        "body": {"messages": body["messages"], "model": "gpt-mini"},
        "stream": False,
    }


def test_external_replay_errors_raise():
    io = _io(lambda request: httpx.Response(502))
    with pytest.raises(httpx.HTTPStatusError):
        io.chat("org-1", {"provider": "openai", "model": "m"}, {"messages": []})


def test_base_chat_marks_internal_traffic(monkeypatch):
    import flash.serve.deployment.deploy as serving_deploy
    from flash.serve.request import transport

    seen = {}

    def request_chat_json(_client, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(transport, "request_chat_json", request_chat_json)
    serving_deploy.base_chat(
        "Qwen/Qwen3.5-9B", [], org_id="org-1", timeout_s=5, traffic_source="training_agent"
    )
    assert seen["headers"][transport.TRAFFIC_SOURCE_HEADER] == "training_agent"
    serving_deploy.base_chat("Qwen/Qwen3.5-9B", [], org_id="org-1", timeout_s=5)
    assert transport.TRAFFIC_SOURCE_HEADER not in seen["headers"]


# ---------------------------------------------------------------------------------------------
# backend, prices and the judge


def test_dataset_fetch_and_callbacks_carry_the_key_only_to_the_backend():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text='{"a": 1}\n{"b": 2}\n')

    io = _io(handler)
    assert list(io.fetch_dataset(f"{BACKEND}/api/routing/internal/rounds/r/dataset")) == [
        '{"a": 1}',
        '{"b": 2}',
    ]
    list(io.fetch_dataset("https://elsewhere.test/dataset"))
    assert seen[0].headers["authorization"] == "Bearer internal-secret"
    assert "authorization" not in seen[1].headers

    status = routing_io.post_callback(
        f"{BACKEND}/api/routing/internal/rounds/r/status", {"status": "running"}, client=io.client
    )
    assert status == 200
    assert seen[2].headers["authorization"] == "Bearer internal-secret"
    assert json.loads(seen[2].content) == {"status": "running"}


def test_callback_transport_errors_return_none():
    def handler(request):
        raise httpx.ConnectError("down")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert routing_io.post_callback(f"{BACKEND}/x", {}, client=client) is None


def test_dataset_fetch_errors_raise():
    with pytest.raises(httpx.HTTPStatusError):
        list(_io(lambda request: httpx.Response(404)).fetch_dataset(f"{BACKEND}/x"))


def test_prices_default_from_serving_prices(monkeypatch):
    from flash.runner.lifecycle import status as run_status

    io = _io()
    given = {"provider": "openai", "model": "m", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2}
    assert io.prices("org", given) == (1.0, 2.0)
    base = {"provider": "freesolo", "model": "Qwen/Qwen3.5-9B", "input_usd_per_mtok": None}
    assert io.prices("org", base) == pytest.approx((0.095, 0.1425))
    partial = {**base, "input_usd_per_mtok": 0.5}
    assert io.prices("org", partial) == pytest.approx((0.5, 0.1425))
    monkeypatch.setattr(
        run_status, "get_status", lambda run_id: SimpleNamespace(spec={"model": "Qwen/Qwen3.5-4B"})
    )
    assert io.prices("org", {"provider": "freesolo", "model": "run-1/final"}) == pytest.approx(
        (0.036, 0.18)
    )
    assert io.prices("org", {"provider": "openai", "model": "unknown"}) == (0.0, 0.0)
    assert io.prices("org", {"provider": "freesolo", "model": "nope"}) == (0.0, 0.0)


def test_judge_calls_river_in_json_mode_with_the_configured_model(monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"B"}'}}]})

    monkeypatch.setenv("RIVER_API_KEY", "river")
    monkeypatch.setenv(routing_io.JUDGE_MODEL_ENV, "river/judge")
    monkeypatch.setattr(
        judge, "_river_client", lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )
    io = _io()
    assert io.judge_model == "river/judge"
    assert io.judge([{"role": "user", "content": "x"}]) == '{"verdict":"B"}'
    assert seen[0]["model"] == "river/judge"
    assert seen[0]["response_format"] == {"type": "json_object"}


def test_judge_without_a_river_key_fails(monkeypatch):
    monkeypatch.delenv("RIVER_API_KEY", raising=False)
    monkeypatch.delenv(routing_io.JUDGE_MODEL_ENV, raising=False)
    io = _io()
    assert io.judge_model == routing_io.DEFAULT_JUDGE_MODEL
    with pytest.raises(judge.JudgeError):
        io.judge([{"role": "user", "content": "x"}])


def test_internal_key_row_requires_the_plane_key(monkeypatch):
    monkeypatch.undo()
    monkeypatch.delenv("FREESOLO_INTERNAL_KEY", raising=False)
    with pytest.raises(RoundAborted, match="FREESOLO_INTERNAL_KEY"):
        routing_io.internal_key_row()


def test_score_batch_sender_forwards_the_traffic_source_to_checkpoint_chat(monkeypatch):
    from flash.server.domain.ops import score_batches
    from flash.server.routes import serving_chat

    seen = []
    monkeypatch.setattr(
        serving_chat,
        "managed_chat",
        lambda *args, **kwargs: seen.append((args, kwargs)) or {"ok": True},
    )
    row = {"run_id": "run-1", "target": "run-1/final", "org_id": "o", "project_id": PROJECT}
    score_batches._send_request(
        row, KEY, {"messages": []}, traffic_source="training_agent", timeout_s=5
    )
    score_batches._send_request(row, KEY, {"messages": []})
    (args, kwargs), (plain_args, plain_kwargs) = seen
    assert args == ("run-1", {"messages": [], "checkpoint_id": "run-1/final"}, KEY, "o", PROJECT)
    assert kwargs == {"timeout_s": 5, "traffic_source": "training_agent"}
    assert plain_args == args
    assert plain_kwargs == {"timeout_s": score_batches.REQUEST_TIMEOUT_SECONDS}
