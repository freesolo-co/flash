"""Exercise the qualification's managed parent, two children and real reward HTTP."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import qualify_inkling_grpo as probe


def test_reject_file_instead_of_snapshot(tmp_path):
    snapshot = tmp_path / "not-weights"
    snapshot.touch()
    with pytest.raises(ValueError, match="directory"):
        probe.qualify(snapshot)


def test_reject_nonreproducible_behavior_even_if_reward_repeats(monkeypatch, tmp_path):
    def attempt(path, workdir, prior=None):
        assert path.resolve() == tmp_path
        assert path.name == probe.INKLING_REVISION
        assert path.parent.name == "snapshots"
        return workdir, {(2, 0): (workdir.name, "changed" if prior else "original", 0.2)}

    monkeypatch.setattr(probe, "_attempt", attempt)
    monkeypatch.setattr(probe, "_compare", lambda *_: pytest.fail("accepted changed rollout"))
    with pytest.raises(AssertionError):
        probe.qualify(tmp_path)


def test_replay_rejects_different_cuda_rng_even_with_identical_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    reference, replay = tmp_path / "reference", tmp_path / "replay"
    for root, step in ((reference, 1), (reference, 2), (replay, 2)):
        ckpt = root / f"global_step_{step}"
        (ckpt / "huggingface").mkdir(parents=True)
        save_file(
            {"A": torch.tensor([float(step)])}, ckpt / "huggingface/adapter_model.safetensors"
        )
        torch.save(
            {
                "step": step,
                "total_steps": 2,
                "optimizer": {"state": {0: {"step": step}}, "param_groups": [{"signature": "a"}]},
                "cuda_rng": torch.tensor([int(root == replay)], dtype=torch.uint8),
            },
            ckpt / "training_state.pt",
        )
    with pytest.raises(AssertionError, match="cuda_rng"):
        probe._compare(reference, replay)


# Only the physical model and device probe are replaced. The actual CLI reads
# the parent config, uses the real native generation, HTTP and loss paths, and
# restores an independently initialized model in another interpreter.
_CPU_CHILD = """
from flash.engine.worker.train.rl.child import inkling
from flash.engine.worker.train.sft.child.inkling_model import attach_lora
from tests.test_inkling_model import tiny_model
inkling.torch.set_num_threads(1)
inkling.torch.cuda.device_count = lambda: 1
inkling.load_model = lambda cfg: attach_lora(tiny_model(), cfg['lora_rank'], cfg['lora_alpha'])
inkling.main()
"""


def _tiny_snapshot(root):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    # Numeric outputs permit grading genuine samples without a pretrained model.
    # All framing ids fit the input embedding but are above the 120 output ids.
    vocab = {f"hidden-{i}": i for i in range(120)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="hidden-0")),
        eos_token="hidden-2",
        pad_token="hidden-1",
        chat_template="{{ 'hidden-6' if reasoning_effort == 'none' else 'hidden-7' }}",
    )
    tokenizer.add_tokens(
        ["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>"],
        special_tokens=True,
    )
    tokenizer.save_pretrained(root)


def test_native_parent_reward_launch_and_recovery(monkeypatch, tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.inkling2_loop")
    pytest.importorskip("peft")
    _tiny_snapshot(tmp_path)
    launches = []

    def launch(command, **kwargs):
        assert command[1:3] == ["-m", "flash.engine.worker.train.rl.child.inkling"]
        config = json.loads(Path(command[3]).read_text())
        assert config["steps"] == 2
        assert config["rollout_template_kwargs"]["reasoning_effort"] == "none"
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["FLASH_VERL_REWARD_URL"].startswith("http://127.0.0.1:")
        launches.append(config["resume_step"])
        return subprocess.Popen([command[0], "-c", _CPU_CHILD, *command[3:]], **kwargs)

    processes = Mock(wraps=subprocess)
    processes.PIPE, processes.STDOUT = subprocess.PIPE, subprocess.STDOUT
    processes.Popen = launch
    monkeypatch.setattr(probe.runner, "subprocess", processes)
    uploads = Mock(side_effect=AssertionError("qualification must be offline"))
    monkeypatch.setattr(probe.artifacts, "upload_artifact_file", uploads)
    probe.qualify(tmp_path)
    uploads.assert_not_called()
    assert launches == [0, 1]
    captured = capsys.readouterr()
    assert "12 scored rollouts" in captured.out
    assert "[redacted]" in captured.out
    assert "hidden-" not in captured.out + captured.err
