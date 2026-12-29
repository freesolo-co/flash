"""Numerical and restart checks using the real looped Transformer at tiny dimensions."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("peft")


@pytest.fixture
def native(tmp_path):
    from tests.test_inkling_model import _native_client

    backend = _native_client(tmp_path).backend
    backend.model.train()
    return backend.model, backend.tokenizer


def dense(model, prompt, tokens, temperature):
    logits = model(input_ids=torch.tensor([prompt + tokens[:-1]]), use_cache=False).logits
    distribution = (logits[0, -len(tokens) :] / temperature).log_softmax(-1)
    return distribution[torch.arange(len(tokens)), tokens]


@pytest.mark.parametrize(("horizon", "mask"), [(None, False), (8, False), (None, True), (8, True)])
def test_dual_clip_common_horizon_and_all_gradients(native, horizon, mask):
    from flash.engine.worker.train.rl.child.inkling_policy import action_logprobs, backward_group

    model, _ = native
    params = [p for p in model.parameters() if p.requires_grad]
    prompt = [4, 9, 6, 8, 3, 5, 11]
    group, references = [], []
    for tokens, ratios in (([7, 2], [1.4, 0.6]), ([5, 3, 11, 7], [0.6, 1.4, 1.1, 3.2])):
        selected = dense(model, prompt, tokens, 0.7)
        references.append(selected)
        actual = action_logprobs(model, prompt, tokens, 0.7, chunk_size=1)
        torch.testing.assert_close(actual, selected)
        group.append(
            {
                "tokens": tokens,
                "sampling_logprobs": (selected.detach() - torch.tensor(ratios).log()).tolist(),
                "finish_reason": "stop" if tokens[-1] == 2 else "length",
            }
        )

    # Rewards 5,1 produce advantages +2,-2. The positive 1.4, negative 0.6,
    # and negative 3.2 must have zero derivative for three different reasons.
    divisor = 2 * (horizon or 4)
    derivative = torch.tensor([0.0, -1.2, 0.0, 2.8, 2.2, 0.0]) / divisor
    if mask:
        derivative[2:] = 0
    expected = torch.autograd.grad(torch.cat(references), params, grad_outputs=derivative)
    metrics = backward_group(
        model,
        prompt,
        group,
        [5, 1],
        temperature=0.7,
        mask_truncated=mask,
        fixed_horizon=horizon,
    )
    expected_loss = (-3.6 + (0.0 if mask else 2 * (0.8 + 1.4 + 1.1 + 3.0))) / divisor
    assert metrics["actor/pg_loss"] == pytest.approx(expected_loss, abs=1e-6)
    assert metrics["flash/update_skipped"] == 0
    assert metrics["response_length/clip_ratio"] == 0.5
    torch.testing.assert_close(tuple(p.grad for p in params), expected, atol=1e-7, rtol=1e-5)


def test_cached_sampling_uses_actual_scores_and_eos(native, monkeypatch):
    from flash.engine.worker.train.rl.child.inkling_policy import sample_group

    model, tokenizer = native
    generate = model.generate
    expected = []

    def observe(**kwargs):
        assert not model.training
        assert not torch.is_grad_enabled()
        config = kwargs["generation_config"]
        assert config.do_sample
        assert config.use_cache
        assert config.top_k == 0
        assert config.temperature == 0.6
        assert config.top_p == 1.0
        result = generate(**kwargs)
        tokens = result.sequences[0, kwargs["input_ids"].shape[1] :].tolist()
        logs = [
            score[0].softmax(-1)[token].log().item()
            for score, token in zip(result.scores, tokens, strict=True)
        ]
        expected.append((tokens, logs))
        return result

    monkeypatch.setattr(model, "generate", observe)
    prompt = [6, 4, 5, 8, 7]
    torch.manual_seed(101)
    group = sample_group(model, tokenizer, prompt, group_size=3, max_completion=5, temperature=0.6)
    assert model.training
    assert len(group) == len(expected) == 3
    assert len({tuple(row["tokens"]) for row in group}) > 1
    for row, (tokens, logs) in zip(group, expected, strict=True):
        assert row["tokens"] == tokens
        assert row["text"] == tokenizer.decode(tokens, skip_special_tokens=False)
        assert row["sampling_logprobs"] == pytest.approx(logs)
        assert row["finish_reason"] == ("stop" if tokens[-1] == 2 else "length")
        with torch.no_grad():
            torch.testing.assert_close(dense(model, prompt, tokens, 0.6), torch.tensor(logs))

    # Reuse the same draw but treat the first sampled token as EOS.
    torch.manual_seed(101)
    tokenizer.eos_token_id = group[0]["tokens"][0]
    stopped = sample_group(
        model, tokenizer, prompt, group_size=2, max_completion=5, temperature=0.6
    )
    assert stopped[0]["tokens"] == [tokenizer.eos_token_id]
    assert stopped[0]["finish_reason"] == "stop"


def test_inert_and_invalid_groups():
    from flash.engine.worker.train.rl.child.inkling_policy import backward_group

    def backward(rewards, stops):
        rows = [
            {"tokens": [5], "finish_reason": "stop" if i in stops else "length"}
            for i in range(len(rewards))
        ]
        return backward_group(
            None, [4], rows, rewards, temperature=1, mask_truncated=True, fixed_horizon=None
        )

    assert backward([0.7] * 8, range(8))["flash/update_skipped"] == 1
    assert backward([1, 2, 3], [1])["flash/update_skipped"] == 1
    with pytest.raises(RuntimeError, match="no trainable response tokens remain"):
        backward([0, 1], [])
    with pytest.raises(ValueError, match="finite reward"):
        backward([1, float("nan")], [0, 1])
