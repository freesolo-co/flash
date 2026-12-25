"""Offline MoE replay checks. The fake FA2 boundary tests dispatch, not CUDA numerics."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "benchmark_moe_replay", Path(__file__).resolve().parents[1] / "scripts/benchmark_moe_replay.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture
def attempts():
    def segment(start, stop):
        return {
            "steps": [
                {"step": i, "global_tokens": 994, "lr": 1e-4, "loss": 0.5, "grad_norm": 1.0}
                for i in range(start, stop)
            ]
        }

    return {
        f"{name}{index}": segment(first, last)
        for arm in ("base", "new")
        for name, index, first, last in (
            (arm, 0, 1, 13),
            ("r" + arm, 0, 1, 3),
            ("r" + arm, 1, 3, 13),
        )
    }


def test_compares_restarts_against_matching_continuous_steps(attempts):
    assert not any(any(pair.values()) for pair in bench.compare_runs(attempts).values())
    attempts["rbase1"]["steps"][0]["grad_norm"] = 1.1
    attempts["rnew0"]["steps"][1]["loss"] += 0.003
    attempts["new0"]["steps"][-1]["lr"] += 1e-12
    attempts["base0"]["steps"][4]["global_tokens"] += 1
    result = bench.compare_runs(attempts)
    assert result["stock_replay"]["grad_norm"] == result["restarted"]["grad_norm"] == [3]
    assert result["candidate_replay"]["loss"] == result["restarted"]["loss"] == [2]
    assert result["uninterrupted"]["lr"] == [12]
    assert result["uninterrupted"]["global_tokens"] == [5]


@pytest.mark.parametrize("name", ["base0", "new0", "rbase0", "rbase1", "rnew0", "rnew1"])
def test_missing_window_is_not_a_pass(attempts, name):
    attempts[name]["steps"].clear()
    with pytest.raises(ValueError, match="incomplete"):
        bench.compare_runs(attempts)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("step", 4),
        ("grad_norm", float("nan")),
        ("loss", float("inf")),
        ("global_tokens", 1.5),
        ("lr", False),
    ],
)
def test_invalid_evidence(attempts, key, value):
    attempts["rnew1"]["steps"][0][key] = value
    with pytest.raises(ValueError, match=r"invalid|reordered"):
        bench.compare_runs(attempts)


def _tiny_model(transformers):
    cfg = transformers.Qwen3_5MoeConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 16,
            "use_cache": False,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "num_heads": 2,
            "intermediate_size": 16,
            "out_hidden_size": 16,
            "patch_size": 2,
            "num_position_embeddings": 16,
        },
    )
    cfg._attn_implementation = "eager"
    model = transformers.Qwen3_5MoeForConditionalGeneration(cfg).train()
    model.config._attn_implementation = "flash_attention_2"
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def test_deterministic_text_forward_and_recomputation_only(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "5.12.1":
        pytest.skip("requires pinned worker Transformers")
    from transformers import modeling_flash_attention_utils as fa

    from flash.engine.worker.train.core.child.model import configure_gdn

    calls = []

    def varlen(
        q,
        k,
        v,
        *,
        causal,
        deterministic,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        **kw,
    ):
        assert torch.equal(cu_seqlens_q, cu_seqlens_k)
        assert max_seqlen_q == max_seqlen_k
        calls.append(
            (causal, deterministic, torch.is_grad_enabled(), cu_seqlens_q.tolist(), max_seqlen_q)
        )
        return q + k + v

    def regular(q, k, v, *, causal, deterministic, **kw):
        calls.append((causal, deterministic, torch.is_grad_enabled(), None, None))
        return q + k + v

    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    process = fa._lazy_define_process_function(varlen)
    monkeypatch.setattr(
        fa,
        "lazy_import_flash_attention",
        lambda *a, **kw: ((regular, varlen, None, None, None), process),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = _tiny_model(transformers)
        other = _tiny_model(transformers)
        for item in (model, other):
            configure_gdn(item, "qwen3_5_moe")
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
            "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
        }
        text = model.model.language_model
        with bench.deterministic_text_attention(model):
            text(**batch).last_hidden_state.sum().backward()
            grad = text.layers[0].self_attn.q_proj.weight.grad
            assert torch.isfinite(grad).all()
            assert grad.count_nonzero()
            assert calls == [(True, True, enabled, [0, 3, 5], 3) for enabled in (False, True)]
            text(input_ids=batch["input_ids"]).last_hidden_state.sum().backward()
            assert calls[-2:] == [(True, True, enabled, None, None) for enabled in (False, True)]
            model.model.visual.blocks[0].attn(
                torch.randn(4, 16),
                cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
                position_embeddings=(torch.ones(4, 8), torch.zeros(4, 8)),
            )
            assert calls[-1] == (False, False, True, [0, 4], 4)
            other.model.language_model(**batch)
            assert calls[-1] == (True, False, False, [0, 3, 5], 3)
        with (
            pytest.raises(ValueError, match="conflicting"),
            bench.deterministic_text_attention(model),
        ):
            text(**batch, deterministic=False)
        text(**batch)
        assert calls[-1] == (True, False, False, [0, 3, 5], 3)
        monkeypatch.setattr(
            fa, "lazy_import_flash_attention", lambda _: ((regular, lambda **kw: None), process)
        )
        with (
            pytest.raises(ValueError, match="advertise"),
            bench.deterministic_text_attention(model),
        ):
            pytest.fail("unsupported deterministic keyword accepted")
        model.config._attn_implementation = "eager"
        with pytest.raises(ValueError, match="one Qwen"), bench.deterministic_text_attention(model):
            pytest.fail("wrong backend accepted")
