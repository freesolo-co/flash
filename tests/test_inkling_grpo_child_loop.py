"""Exercise Inkling's managed training loop, not the standalone policy probe."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("peft")


def config(root):
    from flash.core.catalog import INKLING_REVISION

    return {
        "model_path": str(root / "snapshots" / INKLING_REVISION),
        "rollout_run_id": "initial",
        "rollout_template_kwargs": {"reasoning_effort": "none"},
        "prompts": [{"prompt_ids": [4, 6, 8, 7]}, {"prompt_ids": [9, 7, 5, 11, 13, 6]}],
        "steps": 4,
        "seed": 16,
        "engine_len": 32,
        "group_size": 2,
        "max_completion": 4,
        "temperature": 0.75,
        "top_p": 1.0,
        "lr": 0.002,
        "lora_rank": 4,
        "lora_alpha": 8,
        "loss_horizon": "micro_batch",
        "mask_truncated_completions": False,
        "resume_step": 0,
        "local_dir": str(root),
        "save_freq": 4,
        "save_at_steps": [1, 2],
        "checkpoint_published_dir": str(root / "published"),
        "readiness_path": str(root / "ready"),
    }


class Reward:
    def __init__(self):
        self.seen = []
        self.pending = None

    def register(self, **kwargs):
        assert self.pending is None
        assert kwargs["policy_version"] == kwargs["step"] - 1
        assert kwargs["index"] == kwargs["policy_version"] % 2
        self.pending = kwargs

    def score(self, group):
        assert self.pending["count"] == len(group)
        self.seen.append((self.pending, group))
        inert = self.pending["step"] == 2
        self.pending = None
        return [0.7, 0.7] if inert else [-100.0, 100.0]


def state(root, step):
    from safetensors.torch import load_file

    folder = root / f"global_step_{step}"
    return (
        load_file(folder / "huggingface" / "adapter_model.safetensors"),
        torch.load(folder / "training_state.pt", weights_only=True),
    )


def test_checkpoint_restart_replays_actions_optimizer_and_inert_step(tmp_path, monkeypatch):
    from flash.engine.worker.train.rl.child import inkling
    from tests.test_inkling_model import _native_client

    monkeypatch.setenv("FLASH_SPOT_CHECKPOINT_SECONDS", "600")
    monkeypatch.setattr(inkling.preemption, "save_allowed", lambda: True)

    def train(root, *, resume=0, stop=None, reverse=False):
        root.mkdir(exist_ok=True)
        settings = dict(config(root), resume_step=resume)
        if reverse:
            settings["prompts"].reverse()
        reward = Reward()
        backend = _native_client(root).backend
        monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(root / "journal.jsonl"))
        monkeypatch.setattr(
            inkling.preemption, "requested", lambda: resume + len(reward.seen) == stop
        )
        if stop:
            with pytest.raises(SystemExit) as exc:
                inkling.train(settings, backend.model, backend.tokenizer, reward)
            assert exc.value.code == inkling.preemption.EMERGENCY_EXIT_CODE
        else:
            inkling.train(settings, backend.model, backend.tokenizer, reward)
        assert (root / "ready").read_text() == "runtime-ready\n"
        return reward.seen

    baseline, replay = tmp_path / "baseline", tmp_path / "replay"
    samples = train(baseline)
    interrupted = train(replay, stop=3)
    assert (replay / "latest_checkpointed_iteration.txt").read_text() == "3"
    stamp = json.loads((replay / "global_step_3" / "inkling_state.json").read_text())
    assert stamp == {"format": "inkling-grpo-v1", "step": 3, "world_size": 1}
    (replay / "ready").unlink()
    with pytest.raises(ValueError, match="recovery prompt or policy mismatch"):
        train(replay, resume=3, reverse=True)
    assert not (replay / "ready").exists()
    resumed = train(replay, resume=3)
    assert samples == interrupted + resumed
    assert not (replay / "global_step_3").exists()
    for step in [1, 2, 4]:
        ref, expected = state(baseline, step)
        adapter, actual = state(replay, step)
        assert expected["optimizer"].pop("param_groups") == actual["optimizer"].pop("param_groups")
        torch.testing.assert_close((adapter, actual), (ref, expected), rtol=0, atol=0)
    before, first = state(replay, 1)
    after, second = state(replay, 2)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert first["optimizer"].pop("param_groups") == second["optimizer"].pop("param_groups")
    for name in ["optimizer", "scheduler"]:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
    final, last = state(replay, 4)
    assert any(not torch.equal(final[k], before[k]) for k in final)
    assert last["scheduler"]["last_epoch"] == 3
    assert last["optimizer"]["param_groups"][0]["lr"] == config(replay)["lr"]
    records = [json.loads(line) for line in (replay / "journal.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 2, 3, 4]
    assert records[0]["data"]["actor/grad_norm"] > 1.0
    assert records[1]["data"]["flash/update_skipped"] == 1
    assert records[1]["data"]["actor/grad_norm"] == 0


@pytest.mark.parametrize("trainer", ["sft", "grpo"])
def test_cross_algorithm_recovery_rejected_before_tensor_load(tmp_path, trainer):
    from types import SimpleNamespace

    from flash.engine.worker.train.rl.child import inkling

    settings = dict(config(tmp_path), resume_step=1)
    if trainer == "grpo":
        opts = inkling._options(settings)
        other = "inkling-peft-v1"
    else:
        opts = SimpleNamespace(**settings)
        other = "inkling-grpo-v1"
    folder = tmp_path / "global_step_1"
    folder.mkdir()
    (folder / "inkling_state.json").write_text(
        json.dumps({"format": other, "step": 1, "world_size": 1})
    )
    with pytest.raises(ValueError, match="recovery checkpoint format"):
        inkling._restore(opts, None, None, None, None)


def test_entrypoint_to_managed_http_reward_server(tmp_path, monkeypatch, capsys):
    from flash.engine.worker.train.rl.child import inkling
    from flash.engine.worker.train.rl.rollout.identity import RolloutIdentityLedger
    from flash.engine.worker.train.rl.rollout.multi_turn import start_reward_server
    from tests.test_inkling_model import _native_client

    settings = dict(config(tmp_path), steps=1, group_size=3)
    backend = _native_client(tmp_path).backend
    backend.tokenizer.save_pretrained(settings["model_path"])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(sys, "argv", ["inkling", str(path)])
    monkeypatch.setattr(inkling, "load_model", lambda _: backend.model)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    ledger = RolloutIdentityLedger(prompts_per_step=1, group_size=3)
    server, url = start_reward_server(
        None,
        example_count=2,
        identity_ledger=ledger,
        score_batch=lambda batch: [0.0] * len(batch),
        judged_score=lambda index, solution, identity, score: float(identity.rollout_ordinal),
        worker_threads=3,
    )
    monkeypatch.setenv("FLASH_VERL_REWARD_URL", url)
    try:
        inkling.main()
        ledger.seal(1)
        evidence = ledger.finalize([1])["steps"][0]
        assert evidence["registered"] == evidence["observed"]
        assert evidence["observed"]["count"] == 3
    finally:
        server.shutdown()
    stdout = capsys.readouterr().out
    assert "step:1 - actor/pg_loss:" in stdout
    assert "critic/rewards/mean:1.0" in stdout
    assert "flash/update_skipped:0.0" in stdout
    assert Path(settings["readiness_path"]).is_file()
    _, training = state(tmp_path, 1)
    assert training["optimizer"]["state"]


@pytest.mark.parametrize(
    "change",
    [
        {"policy_loss": "cispo"},
        {"loss_agg_mode": "token-mean"},
        {"kl_coef": 0.1},
        {"ppo_epochs": 2},
        {"rollout_mode": "april"},
        {"group_size": 1},
        {"group_size": 9},
        {"prompts_per_step": 2},
        {"top_p": 0.9},
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"max_completion": 27},
        {"engine_len": 2049},
        {"multi_turn": True},
        {"lora_rank": 65},
    ],
)
def test_rejects_invalid_runtime_options(tmp_path, change):
    from flash.engine.worker.train.rl.child.inkling import _options

    with pytest.raises(ValueError, match="Inkling GRPO"):
        _options(config(tmp_path) | change)
