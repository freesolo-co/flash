"""APRIL (active partial rollouts): segmented contract evidence across weight updates."""

import asyncio
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child.rollout_contract import (
    REQUEST_FIELD,
    RESULT_FIELD,
    SEGMENT_FIELD,
    RolloutContractServer,
)
from flash.engine.worker.train.core.rollout.contract import digest, validate_result
from flash.engine.worker.train.core.rollout.episode import validate_episode
from flash.engine.worker.train.rl.rollout.identity import PartialRolloutIdentityLedger
from tests.test_versioned_rollout_contract import Backend, Server, load, model_config, request


class ScriptedEngine(Backend):
    """Two tokens per call; while ``abort_next`` > 0 a call is aborted after one token."""

    async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
        aborted = self.abort_next > 0
        self.abort_next -= int(aborted)
        count = 1 if aborted else min(2, sampling_params.get("max_tokens", 2))
        tokens = list(range(self.next_token, self.next_token + count))
        self.next_token += count
        finished = (
            {}
            if aborted
            else {
                "finish_reason": "stop",
                "_flash_engine_prompt_digest": digest(prompt_ids),
            }
        )
        return SimpleNamespace(
            token_ids=tokens,
            log_probs=[-0.1 * token for token in tokens],
            stop_reason="aborted" if aborted else "completed",
            num_preempted=0,
            extra_fields={
                "global_steps": self.global_steps,
                "_flash_effective_sampling": {
                    "temperature": 0.8,
                    "max_tokens": sampling_params.get("max_tokens", 4),
                },
                **finished,
            },
        )


class PartialServer(RolloutContractServer, ScriptedEngine):
    def __init__(self):
        self.model_config = model_config()
        self.model_config.runtime_options["rollout_mode"] = "april"
        self.config = SimpleNamespace(logprobs_mode="processed_logprobs")
        self.fail_load = False
        self.abort_next = 0
        self.next_token = 2


@pytest.fixture
def partial():
    return PartialServer()


def _call(server, req, prompt, index, max_tokens=4):
    return server.generate(
        prompt_ids=prompt,
        sampling_params={
            "logprobs": True,
            "max_tokens": max_tokens,
            REQUEST_FIELD: req.encode(),
            SEGMENT_FIELD: {"index": index},
        },
        request_id=req.request_id,
    )


def test_partial_server_stamps_the_policy_that_generated_each_segment(partial):
    async def scenario():
        await load(partial, 0)
        req = request()
        partial.abort_next = 1
        first = await _call(partial, req, [1], 0)
        assert first.extra_fields[RESULT_FIELD]["termination"] == "cancelled"
        assert first.extra_fields[RESULT_FIELD]["segment"]["policy"]["policy_version"] == 0
        # the weight update lands between the abort and the resume
        await load(partial, 1)
        second = await _call(partial, req, [1, *first.token_ids], 1, max_tokens=3)
        assert second.extra_fields[RESULT_FIELD]["segment"]["policy"]["policy_version"] == 1
        with pytest.raises(ValueError, match="duplicate rollout segment"):
            await _call(partial, req, [1, *first.token_ids], 1, max_tokens=3)

    asyncio.run(scenario())


def test_partial_server_requires_segment_envelopes_and_sync_server_rejects_them(partial):
    async def scenario():
        await load(partial, 0)
        with pytest.raises(ValueError, match="segment envelope"):
            await partial.generate(
                prompt_ids=[1],
                sampling_params={"logprobs": True, REQUEST_FIELD: request().encode()},
                request_id=request().request_id,
            )
        sync = Server()
        await load(sync, 0)
        with pytest.raises(ValueError, match="segment envelope"):
            await _call(sync, request(), [1], 0)

    asyncio.run(scenario())


def test_segment_resubmitted_during_a_weight_sync_waits_for_the_new_policy(partial):
    """Regression: the transport resumes an aborted segment ~1 s after the abort, before the
    weight sync acknowledges the new policy; it must wait and run under that policy, not fail."""

    async def scenario():
        await load(partial, 0)
        req = request()
        partial.abort_next = 1
        first = await _call(partial, req, [1], 0)
        assert first.extra_fields[RESULT_FIELD]["termination"] == "cancelled"
        await partial.collective_rpc("update_weights_from_ipc")  # sync started: no ack yet
        resumed = asyncio.create_task(_call(partial, req, [1, *first.token_ids], 1, max_tokens=3))
        await asyncio.sleep(0.05)
        assert not resumed.done()  # waiting for the acknowledgement, not failed
        await partial.set_global_steps(1)
        second = await asyncio.wait_for(resumed, 5)
        assert second.extra_fields[RESULT_FIELD]["segment"]["policy"]["policy_version"] == 1

    asyncio.run(scenario())


def test_segment_still_fails_when_a_weight_sync_never_acknowledges(partial, monkeypatch):
    from flash.engine.worker.train.core.child import rollout_contract

    monkeypatch.setattr(rollout_contract, "POLICY_LOAD_WAIT_SECONDS", 0.05)

    async def scenario():
        await load(partial, 0)
        partial.fail_load = True
        with pytest.raises(RuntimeError, match="load failed"):
            await partial.collective_rpc("update_weights_from_ipc")
        with pytest.raises(ValueError, match="has not been acknowledged as loaded"):
            await _call(partial, request(), [1], 0)

    asyncio.run(scenario())


def test_sync_server_still_rejects_requests_during_a_weight_sync():
    async def scenario():
        sync = Server()
        await load(sync, 0)
        await sync.collective_rpc("update_weights_from_ipc")
        with pytest.raises(ValueError, match="has not been acknowledged as loaded"):
            await sync.generate(
                prompt_ids=[1],
                sampling_params={"logprobs": True, REQUEST_FIELD: request().encode()},
                request_id=request().request_id,
            )

    asyncio.run(scenario())


def test_resumed_segment_cannot_run_under_an_older_or_foreign_policy(partial):
    async def scenario():
        await load(partial, 0)
        newer = request(
            policy=replace(request().policy, policy_version=1, adapter_revision="run-a/policy/1")
        )
        with pytest.raises(ValueError, match="cannot run under the loaded policy"):
            await _call(partial, newer, [1], 0)

    asyncio.run(scenario())


def _transport(server):
    from flash.engine.worker.train.rl.child.transport import PartialRolloutContractTransport

    async def remote(**kwargs):
        return await server.generate(
            prompt_ids=kwargs["prompt_ids"],
            sampling_params=kwargs["sampling_params"],
            request_id=kwargs["request_id"],
        )

    class Transport(PartialRolloutContractTransport):
        async def _acquire_server(self, request_id, **extra):
            return "server", SimpleNamespace(generate=SimpleNamespace(remote=remote))

        def _release_server(self, server_id, request_id=None):
            pass

    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            model=server.model_config,
            rollout=SimpleNamespace(
                name="flash_vllm", response_length=4, logprobs_mode="processed_logprobs"
            ),
        )
    )
    return Transport(config)


def _resumed_turn(server, monkeypatch, **extra_params):
    pytest.importorskip("verl")
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    transport = _transport(server)
    req = request()

    async def scenario():
        await load(server, 0)
        server.abort_next = 1

        async def update_then_resume():
            return await transport.generate(
                req.request_id,
                prompt_ids=[1],
                sampling_params={
                    "logprobs": True,
                    "max_tokens": 4,
                    REQUEST_FIELD: req.encode(),
                    **extra_params,
                },
            )

        # load policy 1 after the first (aborted) segment returns
        original = server.generate

        async def generate(**kwargs):
            output = await original(**kwargs)
            if output.stop_reason == "aborted":
                await load(server, 1)
            return output

        server.generate = generate
        return await update_then_resume()

    return req, asyncio.run(scenario())


async def _no_sleep(_seconds):
    return None


def test_transport_folds_resumed_segments_into_one_verified_turn(partial, monkeypatch):
    req, output = _resumed_turn(partial, monkeypatch)
    result = output.extra_fields[RESULT_FIELD]
    assert [segment["termination"] for segment in result["segments"]] == ["cancelled", "stop"]
    assert [segment["policy"]["policy_version"] for segment in result["segments"]] == [0, 1]
    assert (output.extra_fields["min_global_steps"], output.extra_fields["max_global_steps"]) == (
        0,
        1,
    )
    validate_result(req, result, output.token_ids, output.log_probs, prompt_ids=[1], partial=True)
    # a synchronous consumer refuses segmented evidence rather than ignoring it
    with pytest.raises(ValueError, match="field set"):
        validate_result(req, result, output.token_ids, output.log_probs)
    tampered = copy.deepcopy(result)
    tampered["segments"][1]["token_digest"] = digest([[9], [-0.9]])
    with pytest.raises(ValueError, match="segment token"):
        validate_result(
            req, tampered, output.token_ids, output.log_probs, prompt_ids=[1], partial=True
        )
    regressed = copy.deepcopy(result)
    regressed["segments"][1]["policy"] = regressed["segments"][0]["policy"]
    regressed["segments"][0]["policy"] = result["segments"][1]["policy"]
    with pytest.raises(ValueError, match="must not decrease"):
        validate_result(
            req, regressed, output.token_ids, output.log_probs, prompt_ids=[1], partial=True
        )


def test_interrupted_structured_output_turn_restarts_from_its_prompt(partial, monkeypatch):
    # the grammar cannot resume mid-response: the aborted attempt is dropped and the turn is the
    # fresh generation under the new policy, starting from the requested context
    req, output = _resumed_turn(partial, monkeypatch, structured_outputs=object())
    result = output.extra_fields[RESULT_FIELD]
    assert [segment["index"] for segment in result["segments"]] == [1]
    assert [segment["policy"]["policy_version"] for segment in result["segments"]] == [1]
    assert result["segments"][0]["prompt_digest"] == digest([1])
    validate_result(req, result, output.token_ids, output.log_probs, prompt_ids=[1], partial=True)
    duplicated = copy.deepcopy(result)
    # a segment number may be skipped by a restart but never reused or reordered
    duplicated["segments"] = [
        dict(result["segments"][0], termination="cancelled"),
        dict(result["segments"][0], index=1),
    ]
    with pytest.raises(ValueError, match="out of order"):
        validate_result(
            req, duplicated, output.token_ids, output.log_probs, prompt_ids=[1], partial=True
        )


def _receipt(result, response):
    from flash.engine.worker.train.core.rollout.contract import token_digest

    mask = [1] * len(response)
    logs = [-0.1 * token for token in response]
    return (
        {
            "protocol_version": 1,
            "turns": [{"start": 0, "end": len(response), "result": result}],
            "assistant_mask": mask,
            "termination": result["termination"],
            "token_digest": token_digest([1], response, logs, mask),
        },
        logs,
        mask,
    )


def test_partial_episode_trains_later_but_never_ahead_of_the_actor(partial, monkeypatch):
    _, output = _resumed_turn(partial, monkeypatch)
    result = output.extra_fields[RESULT_FIELD]
    receipt, logs, mask = _receipt(result, output.token_ids)
    kwargs = {"run_id": "run-a", "partial": True}
    # submitted at step 1 (policy 0), resumed under policy 1, trained at step 2
    validate_episode(receipt, [1], output.token_ids, logs, mask, optimizer_step=2, **kwargs)
    with pytest.raises(ValueError, match="newer than the actor"):
        validate_episode(receipt, [1], output.token_ids, logs, mask, optimizer_step=1, **kwargs)
    with pytest.raises(ValueError, match=r"field set|stale"):
        validate_episode(
            receipt, [1], output.token_ids, logs, mask, run_id="run-a", optimizer_step=2
        )


def test_agent_receipt_for_a_resumed_rollout_is_sealed_then_bounded_at_ingestion(
    partial, monkeypatch
):
    pytest.importorskip("verl")
    from flash.engine.worker.train.core.rollout.episode import EPISODE_FIELD
    from flash.engine.worker.train.rl.child.contract import ContractRolloutClient

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    transport = _transport(partial)
    client = ContractRolloutClient(transport)
    agent = SimpleNamespace(config=transport.config, tokenizer=partial.model_config.tokenizer)
    identity = {"optimizer_step": 1, "sample_index": 7, "rollout_ordinal": 0, "validate": False}
    original = partial.generate

    async def generate(**kwargs):
        output = await original(**kwargs)
        if output.stop_reason == "aborted":
            await load(partial, 1)
        return output

    partial.generate = generate

    async def scenario():
        await load(partial, 0)
        partial.abort_next = 1
        with client.episode_contract(agent, identity):
            output = await client.generate(
                prompt_ids=[1], sampling_params={"logprobs": True, "max_tokens": 4}, request_id="r"
            )
            episode = SimpleNamespace(
                prompt_ids=[1],
                response_ids=list(output.token_ids),
                response_logprobs=list(output.log_probs),
                response_mask=[1] * len(output.token_ids),
                extra_fields={},
            )
            return client.annotate(episode)

    episode = asyncio.run(scenario())
    assert (episode.extra_fields["min_global_steps"], episode.extra_fields["max_global_steps"]) == (
        0,
        1,
    )
    receipt = episode.extra_fields[EPISODE_FIELD]
    args = (receipt, [1], episode.response_ids, episode.response_logprobs, episode.response_mask)
    validate_episode(*args, run_id="run-a", optimizer_step=2, partial=True)
    with pytest.raises(ValueError, match="newer than the actor"):
        validate_episode(*args, run_id="run-a", optimizer_step=1, partial=True)


def test_partial_ledger_accepts_several_batches_per_submission_step():
    ledger = PartialRolloutIdentityLedger(2, 2, inflight_batches=2)

    def batch(step, first):
        return [
            {
                "optimizer_step": step,
                "sample_index": index,
                "rollout_ordinal": ordinal,
                "validate": False,
            }
            for index in (first, first + 1)
            for ordinal in (0, 1)
        ]

    warmup, step_one = batch(1, 0), batch(1, 2)
    assert ledger.register(warmup) == 1
    assert ledger.register(step_one) == 1
    with pytest.raises(ValueError, match="overlapping"):
        ledger.register(batch(1, 1))
    for identity in warmup + step_one:
        ledger.record(identity, identity["sample_index"])
    ledger.seal(1)
    with pytest.raises(ValueError, match="closed step"):
        ledger.register(batch(1, 10))
    ledger.register(batch(2, 4))
    ledger.register(batch(3, 6))
    ledger.record(batch(2, 4)[0], 4)
    evidence = ledger.finalize([1, 2, 3])
    assert [entry["optimizer_step"] for entry in evidence["steps"]] == [1, 2, 3]
    assert evidence["steps"][1]["observed"]["count"] == 1


def test_partial_ledger_rejects_more_unscored_rollouts_than_can_be_in_flight():
    ledger = PartialRolloutIdentityLedger(1, 2, inflight_batches=1)
    for step in (1, 2):
        ledger.register(
            [
                {
                    "optimizer_step": step,
                    "sample_index": step,
                    "rollout_ordinal": o,
                    "validate": False,
                }
                for o in (0, 1)
            ]
        )
    with pytest.raises(ValueError, match="never scored"):
        ledger.finalize([1, 2])


def test_users_cannot_set_the_scheduler_but_an_operator_override_round_trips():
    from flash.core.spec import JobSpec
    from flash.schema import ConfigError, spec_from_dict
    from tests.test_grpo_zero_signal import _raw

    with pytest.raises(ConfigError, match="rollout_mode"):
        spec_from_dict(_raw(rollout_mode="april"))
    unset = spec_from_dict(_raw())
    assert unset.train.rollout_mode is None
    # unset stays out of the internal payload, so existing preparation digests are unchanged
    assert "rollout_mode" not in unset.to_internal_dict()["train"]
    for value in ("sync", "april"):
        forced = replace(unset, train=replace(unset.train, rollout_mode=value))
        assert JobSpec.from_json(forced.to_json()).train.rollout_mode == value
        # managed: never shown in the public spec, so it can never be re-authored from it
        assert "rollout_mode" not in forced.to_dict()["train"]
    with pytest.raises(ValueError, match="rollout_mode"):
        replace(unset.train, rollout_mode="async")


def test_child_options_accept_partial_rollouts_for_every_grpo_run():
    from flash.engine.worker.train.core.child.options import RuntimeOptions

    base = {"algorithm": "grpo", "total_steps": 4, "readiness_path": "ready"}
    for extra in (
        {},
        {"multi_turn": True},
        {"stop_sequences": ("</a>",)},
        {"structured_outputs": {"json": {}}},
    ):
        assert RuntimeOptions.decode(dict(base, rollout_mode="april", **extra)).rollout_mode == (
            "april"
        )
    with pytest.raises(ValueError, match="only for GRPO"):
        RuntimeOptions.decode(dict(base, algorithm="sft", rollout_mode="april"))
    with pytest.raises(ValueError, match="rollout mode"):
        RuntimeOptions.decode(dict(base, rollout_mode="separate"))


class _CharTokenizer:
    """One token per character: ids are code points."""

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(value) for value in ids)


def _ids(text):
    return [ord(char) for char in text]


@pytest.mark.parametrize(
    ("generated", "stops", "kept"),
    [
        ("abc</a>tail", ["</a>"], len("abc</a>")),
        ("abc</a>", ["</a>"], len("abc</a>")),  # split stop ending on the last token
        ("abc", ["</a>"], None),
        ("x<s>y</a>z", ["</a>", "<s>"], len("x<s>")),  # the earliest stop wins
        ("abc</a>tail", [""], None),
    ],
)
def test_missed_stop_length_cuts_where_vllm_would_have_stopped(generated, stops, kept):
    from flash.engine.worker.train.rl.child.contract import missed_stop_length

    assert missed_stop_length(_CharTokenizer(), _ids(generated), stops) == kept


def test_resumed_turn_that_ran_past_a_split_stop_keeps_its_evidence_and_trims_the_turn(
    monkeypatch,
):
    import asyncio
    from types import SimpleNamespace

    from flash.engine.worker.train.rl.child import contract

    generated = _ids("ab</") + _ids("a>more")
    logprobs = [-0.5] * len(generated)
    result = {"segments": [{}, {}], "termination": "stop"}

    class _Server:
        async def generate(self, **kwargs):
            return SimpleNamespace(
                token_ids=list(generated),
                log_probs=list(logprobs),
                extra_fields={contract.RESULT_FIELD: result, "finish_reason": "length"},
            )

    monkeypatch.setattr(contract, "validate_result", lambda *args, **kwargs: None)
    client = contract.ContractRolloutClient(_Server())
    client._partial, client._tokenizer = True, _CharTokenizer()
    scope = {
        "identity": {"optimizer_step": 3, "sample_index": 1, "rollout_ordinal": 0},
        "policy": SimpleNamespace(encode=dict),
        "definition": "processed_logprobs",
        "attempt_id": "a",
        "turns": [],
    }
    monkeypatch.setattr(contract, "RolloutRequest", lambda *args: SimpleNamespace(encode=dict))
    client._scope.set(scope)
    with client.episode():
        output = asyncio.run(
            client.generate(prompt_ids=[1, 2], sampling_params={"stop": ["</a>"]}, request_id="r")
        )
    assert output.token_ids == _ids("ab</a>")
    assert output.log_probs == logprobs[: len("ab</a>")]
    assert output.extra_fields["finish_reason"] == "stop"
    # the contract evidence keeps every token the engine generated
    assert scope["turns"][0][1] == generated


def _train(**overrides):
    fields = {"rollout_mode": None, "structured_outputs": "", "stop_sequences": ()}
    return SimpleNamespace(**{**fields, **overrides})


def _choose(
    train, *, multi_turn=False, prompt_count=64, prompts_per_step=16, max_completion_tokens=1536
):
    from flash.engine.worker.train.rl.launch.rollout_mode import choose_rollout_mode

    return choose_rollout_mode(
        train,
        multi_turn=multi_turn,
        prompt_count=prompt_count,
        prompts_per_step=prompts_per_step,
        max_completion_tokens=max_completion_tokens,
    )


def test_completion_caps_beyond_the_measured_range_stay_synchronous(monkeypatch, capsys):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    cap = rollout_mode.AUTO_APRIL_MAX_COMPLETION_TOKENS
    assert _choose(_train(), max_completion_tokens=cap) == "april"
    assert _choose(_train(), max_completion_tokens=cap + 1) == "sync"
    assert "limit for automatic APRIL" in capsys.readouterr().out
    # an operator can still force it, e.g. to measure longer caps
    assert _choose(_train(rollout_mode="april"), max_completion_tokens=cap * 8) == "april"


def test_flash_schedules_eligible_runs_with_april_and_logs_why(monkeypatch, capsys):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    assert _choose(_train()) == "april"
    assert "rollout scheduler: april" in capsys.readouterr().out
    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", False)
    assert _choose(_train()) == "sync"


@pytest.mark.parametrize(
    ("train", "kwargs", "reason"),
    [
        (_train(), {"prompt_count": 31}, "at least 32 training prompts"),
    ],
)
def test_ineligible_runs_fall_back_to_sync_and_a_forced_april_fails(
    monkeypatch, capsys, train, kwargs, reason
):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    assert _choose(train, **kwargs) == "sync"
    assert reason in capsys.readouterr().out
    with pytest.raises(ValueError, match=reason):
        _choose(replace_ns(train, rollout_mode="april"), **kwargs)


@pytest.mark.parametrize(
    ("switch", "train", "reason"),
    [
        ("AUTO_APRIL_STOP_SEQUENCES", _train(stop_sequences=("</answer>",)), "stop sequences"),
        ("AUTO_APRIL_STRUCTURED_OUTPUTS", _train(structured_outputs='{"json": {}}'), "structured"),
    ],
)
def test_stop_and_grammar_runs_follow_their_own_switches(
    monkeypatch, capsys, switch, train, reason
):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    monkeypatch.setattr(rollout_mode, switch, False)
    assert _choose(train) == "sync"
    assert reason in capsys.readouterr().out
    assert _choose(replace_ns(train, rollout_mode="april")) == "april"
    monkeypatch.setattr(rollout_mode, switch, True)
    assert _choose(train) == "april"


def test_multi_turn_follows_its_own_switch(monkeypatch, capsys):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    monkeypatch.setattr(rollout_mode, "AUTO_APRIL_MULTI_TURN", False)
    assert _choose(_train(), multi_turn=True) == "sync"
    assert "off for multi-turn" in capsys.readouterr().out
    # an operator can force it while the automatic switch is off, e.g. for an A/B
    assert _choose(_train(rollout_mode="april"), multi_turn=True) == "april"
    monkeypatch.setattr(rollout_mode, "AUTO_APRIL_MULTI_TURN", True)
    assert _choose(_train(), multi_turn=True) == "april"
    assert "eligible multi-turn run" in capsys.readouterr().out


def test_an_operator_override_wins_over_the_automatic_choice(monkeypatch):
    from flash.engine.worker.train.rl.launch import rollout_mode

    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", True)
    assert _choose(_train(rollout_mode="sync")) == "sync"
    monkeypatch.setattr(rollout_mode, "AUTO_APRIL", False)
    assert _choose(_train(rollout_mode="april")) == "april"


def replace_ns(namespace, **changes):
    return SimpleNamespace(**{**vars(namespace), **changes})


def test_april_ingestion_keeps_generations_of_one_example_from_different_submissions(monkeypatch):
    import sys

    from flash.engine.worker.train.core.rollout.episode import EPISODE_FIELD
    from flash.engine.worker.train.rl.child import contract

    class Row(list):
        def tolist(self):
            return list(self)

    data = {
        "prompts": [Row([1]), Row([1])],
        "responses": [Row([2]), Row([2])],
        "rollout_log_probs": [Row([-0.1]), Row([-0.1])],
        "response_mask": [Row([1]), Row([1])],
        "extra_fields": [{EPISODE_FIELD: 1}, {EPISODE_FIELD: 2}],
        "index": [7, 7],
        "session_id": [0, 0],
        "global_steps": [1, 2],
    }
    monkeypatch.setitem(
        sys.modules, "transfer_queue", SimpleNamespace(kv_batch_get=lambda **kwargs: data)
    )
    policy = object()
    monkeypatch.setattr(
        contract,
        "validate_episode",
        lambda step, *args, **kwargs: SimpleNamespace(
            optimizer_step=step,
            sample_index=7,
            rollout_ordinal=0,
            policy=policy,
            logprob_definition="processed_logprobs",
        ),
    )
    batch = SimpleNamespace(keys=["a", "b"], partition_id="train")
    kwargs = {
        "expected_policy": lambda version: policy,
        "logprob_definition": "processed_logprobs",
        "run_id": "run-a",
        "optimizer_step": 3,
        "partial": True,
    }
    accepted = set()
    contract.validate_queue_rollouts(batch, accepted=accepted, **kwargs)
    assert accepted == {(1, 7, 0), (2, 7, 0)}
    data["extra_fields"][1] = {EPISODE_FIELD: 1}
    data["global_steps"][1] = 1
    with pytest.raises(ValueError, match="duplicate logical"):
        contract.validate_queue_rollouts(batch, accepted=set(), **kwargs)


class _LateEngine(ScriptedEngine):
    """Completes generation, then a weight sync runs before the result is handed back."""

    async def abort_all_requests(self, reset_prefix_cache=True, reject_request=False, **kwargs):
        return {"aborted_count": 0, "request_ids": []}

    async def resume_engine_generation(self):
        return None

    async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
        output = await ScriptedEngine.generate(self, prompt_ids, sampling_params, request_id)
        if self.late:
            if self.pause:
                await self.abort_all_requests()
            await load(self, 1)
        return output


class _LateServer(RolloutContractServer, _LateEngine):
    def __init__(self, *, pause):
        PartialServer.__init__(self)
        self.pause = pause
        self.late = False


@pytest.mark.parametrize("pause", [True, False])
def test_completed_segment_delivered_after_a_paused_weight_sync_keeps_its_policy(pause):
    server = _LateServer(pause=pause)

    async def scenario():
        await load(server, 0)
        server.late = True
        return await _call(server, request(), [1], 0)

    if not pause:
        with pytest.raises(ValueError, match="policy changed during generation"):
            asyncio.run(scenario())
        return
    output = asyncio.run(scenario())
    result = output.extra_fields[RESULT_FIELD]
    assert result["termination"] == "stop"
    assert result["segment"]["policy"]["policy_version"] == 0


def test_resuming_under_the_same_policy_withdraws_the_pause():
    from flash.engine.worker.train.core.rollout.lifecycle import PolicyLease

    lease = PolicyLease()
    ack = lease.acknowledge(request().policy)
    lease.halt()
    lease.resume()
    lease.invalidate()
    with pytest.raises(ValueError, match="policy changed"):
        lease.finish(ack, halted_ok=True)
    lease.halt()  # nothing is loaded, so a pause records nothing
    with pytest.raises(ValueError, match="policy changed"):
        lease.finish(ack, halted_ok=True)


@pytest.mark.parametrize("mode", ["sync", "april"])
def test_an_operator_scheduler_override_survives_submit_persistence(mode):
    # submit persists the public half from to_dict(), which drops the managed override; the
    # effective-preparation check must not reject the worker half that still carries it.
    from flash.core.spec import JobSpec
    from flash.runner.lifecycle.preparation import _validate_effective_spec
    from flash.schema import spec_from_dict
    from tests.test_grpo_zero_signal import _raw

    public = spec_from_dict(_raw())
    worker = replace(public, train=replace(public.train, rollout_mode=mode))
    reparsed_public = JobSpec.from_dict(worker.to_dict())
    assert reparsed_public.train.rollout_mode is None
    _validate_effective_spec(reparsed_public, worker)
