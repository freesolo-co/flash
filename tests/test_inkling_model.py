"""Run in the Inkling interpreter; the main worker deliberately pins older Transformers."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("peft")


def tiny_model(*, full_depth=False):
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    config = Inkling2LoopConfig(
        text_config={
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "swa_num_attention_heads": 2,
            "swa_num_key_value_heads": 1,
            "swa_head_dim": 16,
            "vocab_size": 128,
            "unpadded_vocab_size": 120,
            "eos_token_id": 2,
            "num_hidden_layers": 24 if full_depth else 6,
            "n_layers_per_attn_res_block": 2,
            "loop_layer_index_start": 6 if full_depth else 2,
            "loop_layer_index_end": 18 if full_depth else 4,
            "loop_num_passes": 3,
            "loop_gate_rank": 4,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "d_rel": 4,
            "rel_extent": 16,
            "sliding_window_size": 8,
            "final_logit_softcapping": 0.25,
        },
        vision_config={
            "text_hidden_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "projection_hidden_dim": 32,
        },
    )
    torch.manual_seed(123)
    return Inkling2LoopForConditionalGeneration(config)


def test_offline_grouped_loader_matches_eager(tmp_path, monkeypatch):
    from transformers import Inkling2LoopForConditionalGeneration as Inkling

    from flash.engine.worker.train.sft.child.inkling_model import (
        attach_lora,
        load_model,
        masked_loss,
    )

    tiny_model(full_depth=True).save_pretrained(tmp_path)
    original = Inkling.from_pretrained

    def cpu_loader(path, **kwargs):
        assert kwargs.pop("device_map") == {"": "cuda:0"}
        assert kwargs["local_files_only"]
        assert not kwargs["use_kernels"]
        assert kwargs["experts_implementation"] == "grouped_mm"
        return original(path, device_map={"": "cpu"}, **kwargs)

    monkeypatch.setattr(Inkling, "from_pretrained", staticmethod(cpu_loader))
    eager = original(
        tmp_path, dtype=torch.bfloat16, experts_implementation="eager", use_kernels=False
    )
    torch.manual_seed(10)
    reference = attach_lora(eager, 4, 8)
    torch.manual_seed(10)
    grouped = load_model({"model_path": tmp_path, "lora_rank": 4, "lora_alpha": 8})
    ids = torch.tensor([[1, 3, 8, 9, 6, 7, 2, 4, 9, 3, 5, 2]])
    positions = torch.tensor([3, 4, 5, 9, 10, 11])

    def evaluate(model):
        loss = masked_loss(model, ids, positions)
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.requires_grad}

    torch.testing.assert_close(evaluate(grouped), evaluate(reference))


def test_native_loss_and_adapter_gradients(tmp_path):
    from flash.engine.worker.train.sft.child.inkling_model import (
        attach_lora,
        load_delta,
        masked_loss,
    )

    model = attach_lora(tiny_model(), 4, 8)
    ids = torch.tensor([[1, 3, 8, 9, 6, 7, 2, 4, 9, 3, 5, 2]])
    positions = torch.tensor([3, 4, 5, 9, 10, 11])
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(".language_model." in n and ".lora_" in n for n in params)
    model.get_base_model().activation_checkpointing_disable()
    logits = model(input_ids=ids, use_cache=False).logits
    native = torch.nn.functional.cross_entropy(logits[0, positions - 1], ids[0, positions])
    native.backward()
    expected = {n: p.grad.clone() for n, p in params.items()}
    model.zero_grad(set_to_none=True)
    model.get_base_model().activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    actual = masked_loss(model, ids, positions, chunk_size=2)
    torch.testing.assert_close(actual, native)
    actual.backward()
    for n, p in params.items():
        torch.testing.assert_close(p.grad, expected[n])
    assert any(p.grad.abs().sum() > 0 for n, p in params.items() if "message_gate" in n)
    torch.optim.AdamW(params.values(), lr=0.001).step()
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    other = attach_lora(tiny_model(), 4, 8)
    load_delta(other, tmp_path)
    import json

    from peft import PeftModel

    expected_logits = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(expected_logits, other(input_ids=ids, use_cache=False).logits)
    config = tmp_path / "adapter_config.json"
    config.write_text(
        json.dumps({**json.loads(config.read_text()), "target_modules": "all-linear"})
    )
    vanilla = PeftModel.from_pretrained(tiny_model(), tmp_path)
    torch.testing.assert_close(expected_logits, vanilla(input_ids=ids, use_cache=False).logits)


def test_ordered_resume_and_warm_start(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import load_file

    from flash.engine.support.verl_checkpoint import inspect_inkling_checkpoint_manifest
    from flash.engine.worker.train.sft.child import inkling
    from flash.engine.worker.train.sft.child.inkling_model import attach_lora

    rows = [
        {
            "input_ids": [1, 3, x, 9, 6, 7, 2, 4, 9, 3, 5, 2],
            "loss_mask": [0] * 9 + [1] * 3,
            "images": [],
            "multimodal_inputs": b"",
        }
        for x in (8, 5)
    ]
    path = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    opts = SimpleNamespace(
        train_files=path,
        total_steps=3,
        resume_step=0,
        loop_epochs=2,
        save_at_steps=[1],
        lr=0.001,
        warmup_ratio=0.1,
        local_dir=tmp_path / "a",
        readiness_path=tmp_path / "ready",
        checkpoint_published_dir=tmp_path,
        max_length=12,
        lora_adapter_path=None,
    )
    monkeypatch.delenv("FLASH_SPOT_CHECKPOINT_SECONDS", raising=False)
    inkling.train(opts, attach_lora(tiny_model(), 4, 8))
    checkpoint = opts.local_dir / "global_step_1"
    assert inspect_inkling_checkpoint_manifest(str(checkpoint), expected_world_size=1).loadable
    assert (tmp_path / "ready").read_text() == "runtime-ready\n"

    def weights():
        return load_file(opts.local_dir / "global_step_3/huggingface/adapter_model.safetensors")

    expected = weights()
    (opts.local_dir / "global_step_3").rename(tmp_path / "reference")
    opts.resume_step = 1
    inkling.train(opts, attach_lora(tiny_model(), 4, 8))
    torch.testing.assert_close(weights(), expected, rtol=0, atol=0)
    assert (opts.local_dir / "latest_checkpointed_iteration.txt").read_text() == "3"
    reference = torch.load(tmp_path / "reference/training_state.pt", weights_only=True)
    resumed = torch.load(opts.local_dir / "global_step_3/training_state.pt", weights_only=True)
    torch.testing.assert_close(resumed, reference, rtol=0, atol=0)
    opts.total_steps = 4
    with pytest.raises(ValueError, match="recovery step mismatch"):
        inkling.train(opts, attach_lora(tiny_model(), 4, 8))
    opts.total_steps = 3
    opts.local_dir = tmp_path / "warm"
    opts.resume_step = 0
    opts.lora_adapter_path = checkpoint / "huggingface"
    inkling.train(opts, attach_lora(tiny_model(), 4, 8))
    assert any(not torch.equal(v, expected[k]) for k, v in weights().items())
    with pytest.raises(ValueError, match="no predictable"):
        inkling._batch({**rows[0], "loss_mask": [1] + [0] * 11}, 12, torch.device("cpu"))


def test_spot_schedule_and_emergency_cutoff(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from flash.engine.worker.train.sft.child import inkling

    opts = SimpleNamespace(total_steps=10, save_at_steps=[8])
    saves = []
    monkeypatch.setattr(inkling, "_save", lambda opts, step, *args: saves.append(step))
    monkeypatch.setenv("FLASH_SPOT_CHECKPOINT_SECONDS", "600")
    notice = tmp_path / "notice"
    monkeypatch.setenv(inkling.preemption.NOTICE_ENV, str(notice))

    def update(step):
        inkling._checkpoint(opts, step, None, None, None, None)

    update(1)
    update(2)
    assert saves == [1]
    notice.write_text('{"save_by": 9999999999}')
    with pytest.raises(SystemExit) as exc:
        update(3)
    assert exc.value.code == 75
    assert saves == [1, 3]
    notice.write_text('{"save_by": 0}')
    with pytest.raises(SystemExit) as exc:
        update(4)
    assert exc.value.code == 75
    assert saves == [1, 3]
    notice.unlink()
    update(8)
    update(10)
    assert saves == [1, 3, 8, 10]


@pytest.mark.parametrize(
    "change",
    [
        {"images": ["image"]},
        {"multimodal_inputs": b"x"},
        {"loss_mask": [1]},
        {"loss_mask": [0, 2]},
        {"input_ids": [-1, 2]},
        {"input_ids": [1, 200058]},
    ],
)
def test_invalid_training_rows(change):
    from flash.engine.worker.train.sft.child.inkling import _batch

    row = {"images": [], "multimodal_inputs": b"", "input_ids": [1, 2], "loss_mask": [0, 1]}
    with pytest.raises(ValueError, match="Inkling"):
        _batch({**row, **change}, 2, torch.device("cpu"))
