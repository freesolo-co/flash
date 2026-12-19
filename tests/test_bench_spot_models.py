import json
import re
import sys
from argparse import Namespace

import pytest

from flash.core.catalog import MODELS
from scripts import bench_spot_serve as serve
from scripts.bench_spot_custom import exercise, initial_parameters, restore_start
from scripts.bench_spot_models import REVISIONS, checkpoint_identity


def test_benchmark_pins_cover_original_training_catalog():
    assert REVISIONS.keys() == MODELS.keys()
    for name, model in MODELS.items():
        assert re.fullmatch("[a-f0-9]{40}", REVISIONS[name])
        if model.managed_revision:
            assert model.managed_revision == REVISIONS[name]


def test_moe_smoke_uses_smaller_scheduler(monkeypatch):
    model = next(m.id for m in MODELS.values() if m.is_moe)
    monkeypatch.setattr(sys, "argv", ["bench", "--model", model, "--cpu-smoke"])
    args = serve.parse_args()
    assert args.batches == [1, 8]
    assert serve.engine_settings(args)["max_num_batched_tokens"] == 4096
    args.batches.append(32)
    with pytest.raises(ValueError, match="at most 8"):
        serve.run(args)


def test_adapter_contents_bind_both_arms_without_reporting_paths(tmp_path):
    model = "Qwen/Qwen3.5-9B-Base"
    metadata = {"model": model, "model_revision": REVISIONS[model]}
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {"base_model_name_or_path": model, "r": 8}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"fixture-a")
    args = Namespace(
        arm="baseline",
        model=model,
        seed=42,
        batches=[1],
        repeats=2,
        checkpoint=tmp_path,
        cpu_smoke=True,
    )
    base = serve.run(args)
    assert str(tmp_path) not in json.dumps(base)
    assert base["settings"]["enable_lora"]
    assert base["settings"]["max_lora_rank"] == 8
    weights.write_bytes(b"fixture-b")
    assert checkpoint_identity(tmp_path, model) != base["args"]["adapter"]
    path.write_text(json.dumps({**metadata, "model_revision": "main"}))
    with pytest.raises(ValueError, match="revision differs"):
        serve.run(args)


def test_custom_optimizer_checkpoint_reload_and_generation(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from flash.custom.backend import TorchBackend

    vocab = ["[PAD]", "[EOS]", "[UNK]", "+", "=", "Question", "Examples", *map(str, range(20))]
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(vocab, range(len(vocab)), strict=True)), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    codec = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", eos_token="[EOS]"
    )

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_hidden_layers=1,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(config)
        model.requires_grad_(False)
        model.model.layers[0].self_attn.v_proj.requires_grad_(True)
        backend = TorchBackend(model, codec, checkpoint_dir=tmp_path)
        initial = restore_start(backend, None)
        rng = torch.get_rng_state()
        result = exercise(backend, 2, lambda: None)
        assert backend.optimizer.state
        torch.manual_seed(88)
        assert restore_start(backend, tmp_path / "initial") == initial
        assert torch.equal(torch.get_rng_state(), rng)
        assert not backend.optimizer.state
        assert initial_parameters(backend) == result["initial_parameter_sha256"]
        backend.checkpoint_dir = tmp_path / "repeat"
        backend.checkpoint_dir.mkdir()
        repeat = exercise(backend, 2, lambda: None)
        for key in ("warmup", "parameter_sha256", "probe_logprobs", "generated_ids"):
            assert result[key] == repeat[key]
        for first, second in zip(result["steps"], repeat["steps"], strict=True):
            assert first["loss"] == second["loss"]
            assert first["grad_norm"] == second["grad_norm"]
    assert len(result["steps"]) == 2
    assert result["restore_verified"]
    assert result["warmup"]["grad_norm"] > 0
    assert len(result["inputs_sha256"]) == 64
    assert result["initial_parameter_sha256"] != result["parameter_sha256"]
    assert result["generated_ids"]
    assert (tmp_path / "final" / "state.pt").exists()
