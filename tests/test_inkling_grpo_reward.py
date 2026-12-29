"""Native GRPO through the managed reward HTTP server, without verl or a GPU."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flash.core.catalog import INKLING_REVISION
from flash.engine.worker.train.rl.child import inkling_reward as native
from flash.engine.worker.train.rl.rollout.identity import RolloutIdentityLedger
from flash.engine.worker.train.rl.rollout.multi_turn import start_reward_server
from flash.engine.worker.train.rl.rollout.single_turn import score_single_turn_batch
from tests.test_inkling_tokenizer import tokenizer as tokenizer

_PATH = f"models/snapshots/{INKLING_REVISION}"
_STEP = {
    "step": 6,
    "index": 1,
    "count": 2,
    "prompt_ids": [1, 2],
    "temperature": 0.8,
    "max_tokens": 2,
    "policy_version": 5,
}


def _bridge(tok, *, thinking=False, mask=False, path=_PATH):
    return native.InklingReward(
        tok,
        model_path=path,
        run_id="resumed-run",
        template_kwargs={"reasoning_effort": "high" if thinking else "none"},
        mask_truncated=mask,
    )


def _sequence(ids, finish="stop"):
    return {
        "tokens": ids,
        "sampling_logprobs": [-0.125] * len(ids),
        "finish_reason": finish,
        "logprobs": [-9.0] * len(ids),  # policy rescore, NOT generation evidence
        "text": "not the sampled answer",
    }


@pytest.mark.parametrize("thinking", [False, True])
def test_managed_http_group_preserves_behavior_and_scores_answers(
    monkeypatch, worker_context, tokenizer, thinking
):
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, thinking=thinking))
    ledger = RolloutIdentityLedger(prompts_per_step=1, group_size=8)
    barrier = threading.Barrier(8, timeout=5)
    bridge = _bridge(tokenizer, thinking=thinking)
    samples = []
    seen = {}

    class Env:
        def reward(self, completion, example, state):
            context = state["rollout_context"]
            seen[context.rollout_ordinal] = (str(completion), example, state)
            return float(completion)

    def score_batch(batch):
        rows = score_single_turn_batch(
            Env(),
            [(text, {"index": index}) for index, text in batch],
            tok=tokenizer,
            thinking=thinking,
            prompt_opened_thinking=False,
            think_penalty=0,
            context=worker_context,
        )
        return [value for value, _ in rows]

    def judge(index, solution, identity, score):
        # A real relative judge cannot answer until all group members have arrived.
        barrier.wait()
        return score + identity.rollout_ordinal / 10

    server, url = start_reward_server(
        None,
        example_count=2,
        identity_ledger=ledger,
        score_batch=score_batch,
        judged_score=judge,
        worker_threads=8,
    )
    monkeypatch.setenv("FLASH_VERL_REWARD_URL", url)
    try:
        bridge.register(**dict(_STEP, count=8, max_tokens=64))
        for ordinal in range(8):
            text = (
                "<|message_model|><|content_thinking|>work<|end_message|>"
                f"<|message_model|><|content_text|>{8 - ordinal}<|end_message|>"
                "<|content_model_end_sampling|>"
            )
            samples.append(_sequence(tokenizer.encode(text, add_special_tokens=False)))
        assert bridge.score(samples) == [8 - i + i / 10 for i in range(8)]
        with pytest.raises(RuntimeError, match="no registered"):
            bridge.score(samples)
        ledger.seal(6)
        evidence = ledger.finalize([6])["steps"][0]
        assert evidence["registered"] == evidence["observed"]
        assert evidence["observed"]["count"] == 8
    finally:
        server.shutdown()
    for i, sample in enumerate(samples):
        completion, example, state = seen[i]
        assert example == {"index": 1}
        assert completion == str(8 - i)
        assert state["raw"] == ("<think>work</think>" if thinking else "") + completion
        if thinking:
            assert state["thinking"] == "work"
        context = state["rollout_context"]
        assert context.optimizer_step == 6
        assert context.sample_index == 1
        assert context.policy.policy_version == 5
        assert context.policy.base_revision == INKLING_REVISION
        assert context.policy.adapter_revision == "resumed-run/policy/5"
        assert context.logprob_definition == "processed_logprobs"
        (turn,) = context.turns
        assert turn.prompt_token_ids == (1, 2)
        assert turn.token_ids == tuple(sample["tokens"])
        assert turn.token_logprobs == tuple(sample["sampling_logprobs"])
        assert turn.finish_reason == "stop"
        assert turn.sampling == {
            "temperature": 0.8,
            "top_p": 1.0,
            "top_k": 0,
            "eos_token_id": tokenizer.eos_token_id,
            "max_tokens": 64,
        }


def test_registration_must_be_confirmed_by_the_parent(monkeypatch, tokenizer):
    ledger = RolloutIdentityLedger(prompts_per_step=1, group_size=3)
    server, url = start_reward_server(None, example_count=2, identity_ledger=ledger)
    monkeypatch.setenv("FLASH_VERL_REWARD_URL", url)
    bridge = _bridge(tokenizer)
    try:
        with pytest.raises(RuntimeError, match="expected exactly 3"):
            bridge.register(**_STEP)
        with pytest.raises(RuntimeError, match="no registered"):
            bridge.score([])
    finally:
        server.shutdown()


@pytest.fixture
def mock_registration(monkeypatch):
    monkeypatch.setenv("FLASH_VERL_REWARD_URL", "http://localhost:0")
    monkeypatch.setattr(
        native,
        "post_json",
        lambda *a, **kw: {"optimizer_step": 6, "registered": 2},
    )
    monkeypatch.setattr(native, "compute_score", lambda *a: pytest.fail("unexpected reward"))


@pytest.mark.parametrize("mask", [False, True])
def test_truncated_thought_retains_evidence_but_never_grades_as_answer(
    monkeypatch, mock_registration, tokenizer, mask
):
    bridge = _bridge(tokenizer, mask=mask)
    tokens = tokenizer.encode("<|message_model|><|content_thinking|>4", add_special_tokens=False)
    bridge.register(**dict(_STEP, max_tokens=len(tokens)))
    check = native.validate_episode
    masks, requests = [], []

    def validate(receipt, prompt, response, logs, loss_mask, **kwargs):
        masks.append(loss_mask)
        requests.append(check(receipt, prompt, response, logs, loss_mask, **kwargs))
        return requests[-1]

    def score(source, solution, truth, extra):
        turn = extra["flash_rollout_context"]["turns"][0]
        if turn["finish_reason"] == "length":
            assert solution == ""
            assert turn["token_ids"] == tuple(tokens)
            return -1.0
        return 1.0

    monkeypatch.setattr(native, "validate_episode", validate)
    monkeypatch.setattr(native, "compute_score", score)
    samples = [_sequence(tokens, "length"), _sequence([tokenizer.eos_token_id])]
    assert bridge.score(samples) == [-1.0, 1.0]
    assert masks == [[int(not mask)] * len(tokens), [1]]
    assert requests[0].attempt_id != requests[1].attempt_id
    assert requests[0].request_id != requests[1].request_id
    with pytest.raises(ValueError, match="consecutive"):
        bridge.register(**_STEP)


def test_invalid_group_never_partially_submitted(mock_registration, tokenizer):
    eos = tokenizer.eos_token_id
    good = _sequence([1, eos])
    malformed = [
        _sequence([]),
        _sequence([True, eos]),
        _sequence([-1, eos]),
        _sequence([len(tokenizer), eos]),
        _sequence([1, 1, eos]),
        _sequence([eos, eos]),
        _sequence([1], "length"),
        _sequence([1, eos], "length"),
        _sequence([1, 1]),
        _sequence([1, 1], "cancelled"),
        *[dict(good, sampling_logprobs=logs) for logs in (None, [-1], [0, 1], [0, float("nan")])],
    ]
    for bad in malformed:
        bridge = _bridge(tokenizer)
        bridge.register(**_STEP)
        with pytest.raises(ValueError, match=r"rollout|token|logprob|termination"):
            bridge.score([good, bad])
        with pytest.raises(RuntimeError, match="no registered"):
            bridge.score([good, good])


def test_fail_closed_registration_and_prompt_binding(mock_registration, tokenizer, monkeypatch):
    with pytest.raises(ValueError, match="pinned Inkling"):
        _bridge(tokenizer, path="snapshots/" + "a" * 40)
    bridge = _bridge(tokenizer)
    for change in (
        {"count": 1},
        {"count": 9},
        {"index": True},
        {"policy_version": 4},
        {"prompt_ids": []},
        {"temperature": 0},
        {"temperature": float("inf")},
        {"max_tokens": 2047},
    ):
        with pytest.raises(ValueError, match=r"rollout|temperature|context"):
            bridge.register(**dict(_STEP, **change))
    with monkeypatch.context() as m:
        m.setattr(native, "post_json", lambda *a, **kw: {"optimizer_step": 6, "registered": 1})
        with pytest.raises(RuntimeError, match="acknowledgement"):
            bridge.register(**_STEP)
    prompt = [1, 2]
    bridge.register(**dict(_STEP, prompt_ids=prompt))
    with pytest.raises(RuntimeError, match="pending"):
        bridge.register(**_STEP)
    prompt.append(3)
    with pytest.raises(ValueError, match="context does not match"):
        bridge.score([_sequence([tokenizer.eos_token_id])] * 2)


def test_reject_wrong_count_and_nonfinite_scores(monkeypatch, mock_registration, tokenizer):
    good = _sequence([tokenizer.eos_token_id])
    bridge = _bridge(tokenizer)
    bridge.register(**_STEP)
    with pytest.raises(ValueError, match="count"):
        bridge.score([good])
    bridge = _bridge(tokenizer)
    bridge.register(**_STEP)
    monkeypatch.setattr(native, "compute_score", lambda *a: float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        bridge.score([good, good])


def test_check_backward_inputs_against_generation_receipt(
    mock_registration, tokenizer, monkeypatch
):
    bridge = _bridge(tokenizer)
    bridge.register(**_STEP)
    samples = [_sequence([tokenizer.eos_token_id]) for _ in range(2)]

    def mutate(*args):
        samples[0]["sampling_logprobs"][0] = -5.0
        return 1.0

    monkeypatch.setattr(native, "compute_score", mutate)
    with pytest.raises(ValueError, match="training tensors do not match"):
        bridge.score(samples)


def test_native_sample_through_http_reward_to_backward(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.inkling2_loop")
    pytest.importorskip("peft")
    from flash.engine.worker.train.rl.child.inkling import _step
    from tests.test_inkling_model import _native_client

    backend = _native_client(tmp_path).backend
    model, tok = backend.model, backend.tokenizer
    model.train()
    opts = SimpleNamespace(
        prompts=[{"prompt_ids": [6, 4, 5, 8, 7]}],
        group_size=3,
        max_completion=5,
        temperature=0.6,
        loss_horizon="micro_batch",
        mask_truncated_completions=False,
    )
    ledger = RolloutIdentityLedger(prompts_per_step=1, group_size=opts.group_size)
    rewards = {}

    def score(index, solution):
        context = solution.rollout_context
        turn = context.turns[0]
        assert str(solution) == tok.decode(list(turn.token_ids), skip_special_tokens=True)
        value = sum(turn.token_ids) / 100
        rewards[context.rollout_ordinal] = value
        return value

    server, url = start_reward_server(score, example_count=1, identity_ledger=ledger)
    monkeypatch.setenv("FLASH_VERL_REWARD_URL", url)
    try:
        torch.manual_seed(101)
        metrics = _step(opts, model, tok, _bridge(tok), policy_version=0)
        ledger.seal(1)
        ledger.finalize([1])
    finally:
        server.shutdown()
    assert len(set(rewards.values())) > 1
    assert metrics["critic/rewards/mean"] == pytest.approx(sum(rewards.values()) / opts.group_size)
    assert metrics["flash/update_skipped"] == 0.0
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.count_nonzero() for g in grads)
