"""Exercise the production managed path using a full-depth tiny native checkpoint."""

import json

import pytest

from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.custom.backend import load_backend
from flash.custom.types import Datum

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("peft")


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from tests.test_inkling_model import tiny_model

    source = tmp_path / "snapshot"
    tiny_model(full_depth=True).save_pretrained(source)
    vocab = {f"word{i}": i for i in range(120)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="word0")),
        eos_token="word2",
        pad_token="word1",
    )
    tokenizer.save_pretrained(source)
    _load_on_cpu(monkeypatch)
    return source


def _load_on_cpu(monkeypatch):
    from transformers import Inkling2LoopForConditionalGeneration as Inkling

    original = Inkling.from_pretrained

    def cpu_loader(path, **kwargs):
        assert kwargs.pop("device_map") == {"": "cuda:0"}
        assert kwargs["local_files_only"]
        assert kwargs["use_kernels"] is False
        assert kwargs["experts_implementation"] == "grouped_mm"
        assert kwargs["dtype"] == torch.bfloat16
        return original(path, device_map={"": "cpu"}, **kwargs)

    monkeypatch.setattr(Inkling, "from_pretrained", staticmethod(cpu_loader))


def _cpu_attempt(*args):
    from scripts.qualify_inkling_custom import _run_attempt

    with pytest.MonkeyPatch.context() as patch:
        _load_on_cpu(patch)
        return _run_attempt(*args)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_managed_custom_spot_recovery(snapshot, optimizer, monkeypatch):
    from scripts import qualify_inkling_custom as qualification

    monkeypatch.setattr(qualification, "_run_attempt", _cpu_attempt)
    qualification.qualify(snapshot, optimizer=optimizer, rank=4)


def test_native_warm_start_validates_adapter_and_keeps_optimizer_fresh(snapshot, tmp_path):
    from safetensors.torch import load_file, save_file

    from scripts.qualify_inkling_custom import local_runtime

    def load(adapter=None):
        return load_backend(
            INKLING_ID,
            revision=INKLING_REVISION,
            lora_rank=4,
            checkpoint_dir=tmp_path / "save",
            init_adapter=adapter,
        )

    with local_runtime(snapshot, tmp_path):
        backend = load()
        assert backend.info()["vocab_size"] == 120
        assert backend.info()["images"] is False
        assert backend.info()["max_batch"] == 16
        assert backend.checkpointing
        with pytest.raises(ValueError, match="token"):
            backend.validate("forward", {"data": [Datum([2, 120]).to_dict()]})
        row = Datum([5, 6, 7], weights=[1.0, 0.5]).to_dict()
        args = backend.validate("forward_backward", {"data": [row, row]})
        backend.execute("forward_backward", args)
        backend.execute("optim_step", backend.validate("optim_step", {"learning_rate": 1e-4}))
        assert backend.optimizer.state
        backend.save_checkpoint("source", metadata={"step": 1}, algorithm_state={"x": 1})
        directory = backend.checkpoint_dir / "source"
        adapter = directory / "adapter"
        fresh = load(adapter)
        assert not fresh.optimizer.state
        assert not fresh.algorithm_state
        torch.testing.assert_close(backend.parameters, fresh.parameters, atol=0, rtol=0)
        metadata = json.loads((directory / "metadata.json").read_text())
        for field, bad in (("optimizer", "muon"), ("model", "wrong"), ("model_revision", "bad")):
            (directory / "metadata.json").write_text(json.dumps({**metadata, field: bad}))
            expected = "optimizer" if field == "optimizer" else "base model or immutable revision"
            with pytest.raises(ValueError, match=expected):
                fresh.restore_checkpoint(directory)
        cfg = adapter / "adapter_config.json"
        original = json.loads(cfg.read_text())
        for key, value, expected in (
            ("r", 5, "rank or alpha"),
            ("lora_alpha", 7, "rank or alpha"),
            ("revision", "a" * 40, "base revision"),
            ("base_model_name_or_path", "wrong", "base model"),
            ("exclude_modules", None, "text-only language"),
            ("use_dora", True, "uniform standard LoRA"),
        ):
            cfg.write_text(json.dumps({**original, key: value}))
            with pytest.raises(ValueError, match=expected):
                load(adapter)
        cfg.write_text(json.dumps(original))
        weights = adapter / "adapter_model.safetensors"
        state = load_file(weights)
        state.pop(next(iter(state)))
        save_file(state, weights)
        with pytest.raises(ValueError, match="language LoRA targets"):
            load(adapter)
