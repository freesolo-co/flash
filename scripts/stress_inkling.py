"""Offline, single-GPU stress test in the Inkling overlay.

PYTHONPATH=. python scripts/stress_inkling.py /path/to/pinned/snapshot

Uses the real SFT trainer. The algorithm probes below exercise local
client/backend operations, not admission, managed custom sessions or verl GRPO.
"""

import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast

from flash.core.catalog import INKLING_MAX_CONTEXT
from flash.custom.backend import TorchBackend
from flash.custom.client import TrainingClient
from flash.custom.types import Datum
from flash.engine.profiling.sft_rows import tokenize_inkling_row
from flash.engine.worker.train.core.child import preemption
from flash.engine.worker.train.sft.child.inkling import train
from flash.engine.worker.train.sft.child.inkling_model import load_delta, load_model
from scripts.smoke_inkling import compare

GIB = 2**30
STEPS = 64
THINK = "<|content_thinking|>"
TEXT = "<|content_text|>"
ROLE = "<|message_model|>"
END = "<|end_message|>"


def build_rows(tokenizer):
    prompt = [{"role": "user", "content": "excluded: What is 17 times 3?"}]
    call = {"id": "calc", "function": {"name": "multiply", "arguments": {"values": [17, 3]}}}
    tools = [
        {"role": "assistant", "content": None, "reasoning_content": "Check.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "calc", "content": f"excluded: {ROLE}{THINK}51{END}"},
        {"role": "assistant", "content": "<think>Verified.</think>答案是 51."},
    ]
    rows = []

    def add(messages, thinking, cap=INKLING_MAX_CONTEXT, *, long=False, cut_thought=False):
        text, counts, encoded = tokenize_inkling_row(
            tokenizer, prompt, messages, thinking=thinking, tools=None, max_length=cap
        )
        ids, mask = encoded["input_ids"], encoded["completion_mask"]
        target = tokenizer.decode([x for x, m in zip(ids, mask, strict=True) if m])
        assert f"Thinking effort level: {'0.9' if thinking else '0'}{END}" in text
        assert "excluded" not in target
        assert counts.authored_turns == counts.rendered_spans == target.count(THINK)
        assert counts.truncated_spans == int(cut_thought)
        assert bool(counts.authored_turns) == thinking
        if long:
            assert len(ids) == cap < encoded["untruncated_length"]
            assert ids[-1] != tokenizer.eos_token_id
            assert sum(mask) > cap - 100
        else:
            assert ids[-1] == tokenizer.eos_token_id
            assert mask[-1] == 1
        print("row", len(ids), "targets", sum(mask), "thoughts", counts)
        rows.append({"input_ids": ids, "loss_mask": mask, "images": [], "multimodal_inputs": b""})

    add(tools, True)
    add([{"role": "assistant", "content": "51"}], False)
    for cap, thinking in (
        (1023, False),
        (1024, True),
        (1025, False),
        (2047, True),
        (2048, False),
        (2048, True),
    ):
        message = {"role": "assistant", "content": " 51" * 2100}
        if thinking:
            message["reasoning_content"] = "17 + 17 + 17 = 51. " * (400 if cap == 2048 else 1)
        add([message], thinking, cap, long=True, cut_thought=thinking and cap == 2048)
    return rows


def checkpoint(root, step):
    path = root / f"global_step_{step}"
    adapter = load_file(path / "huggingface/adapter_model.safetensors")
    assert len(adapter) == 624
    assert all(torch.isfinite(v).all() for v in adapter.values())
    assert any(v.count_nonzero() for k, v in adapter.items() if "lora_B" in k)
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    assert state["step"] == step
    assert len(state["optimizer"]["state"]) == len(adapter)
    return adapter, state


def stress_train(model, rows, root):
    data = root / "mixed.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data)
    notice = root / "notice"
    os.environ[preemption.NOTICE_ENV] = str(notice)
    memory, losses = [], []

    def run(directory, resume=0, stop=None):
        directory.mkdir(exist_ok=True)
        started = time.monotonic()

        def log(metrics, step):
            nonlocal started
            assert all(math.isfinite(v) for v in metrics.values())
            torch.cuda.synchronize()
            now = time.monotonic()
            live, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            print(
                f"step {step} seconds {now - started:.3f} live {live / GIB:.4f} reserved {reserved / GIB:.4f} GiB"
            )
            started = now
            if not resume:
                memory.append(live)
                losses.append(metrics["train/loss"])
            if step + 1 == stop:
                notice.write_text('{"save_by":9999999999}')

        opts = SimpleNamespace(
            train_files=str(data),
            total_steps=STEPS,
            loop_epochs=STEPS // len(rows),
            save_at_steps=[16, 33],
            resume_step=resume,
            lr=2e-5,
            warmup_ratio=0.1,
            local_dir=directory,
            checkpoint_published_dir=directory,
            readiness_path=directory / "ready",
            max_length=INKLING_MAX_CONTEXT,
            lora_adapter_path=None,
        )
        try:
            train(opts, model, run=SimpleNamespace(log=log))
        except SystemExit as exc:
            if stop is None or exc.code != preemption.EMERGENCY_EXIT_CODE:
                raise
            notice.unlink()
        else:
            assert stop is None
        assert (directory / "latest_checkpointed_iteration.txt").read_text() == str(stop or STEPS)

    reference, replay = root / "reference", root / "replay"
    torch.cuda.reset_peak_memory_stats()
    run(reference)
    assert len(memory) == STEPS
    print("steady live MiB range", min(memory[8:]) / 2**20, max(memory[8:]) / 2**20)
    assert max(memory[-8:]) - max(memory[8:16]) < 256 * 2**20
    first, last = sum(losses[:8]) / 8, sum(losses[-8:]) / 8
    print("first/last epoch mean loss", first, last)
    assert last < first
    replay.mkdir()
    (reference / "global_step_16").rename(replay / "global_step_16")
    resume = 16
    for stop in (24, 41, 57, None):
        # Discard every trainable tensor's contents; the frozen base can stay resident.
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        torch.manual_seed(1000 + resume)
        run(replay, resume, stop)
        if stop == 41:
            torch.testing.assert_close(
                checkpoint(replay, 33), checkpoint(reference, 33), rtol=0, atol=0
            )
            (replay / "step-33").touch()
        if stop:
            resume = stop
    assert not (replay / "global_step_33").exists()
    actual, expected = checkpoint(replay, STEPS), checkpoint(reference, STEPS)
    print(
        "adapter max error",
        max((v - expected[0][k]).abs().max().item() for k, v in actual[0].items()),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(
        "64 reference + 48 replay updates matched, peak allocated/reserved GiB",
        torch.cuda.max_memory_allocated() / GIB,
        torch.cuda.max_memory_reserved() / GIB,
    )


class LocalClient(TrainingClient):
    """Use the real custom derivative conversion and operation validation, without RPC."""

    def __init__(self, backend):
        self.backend = backend
        self._lock = threading.RLock()

    def _call(self, operation, **arguments):
        return self.backend.execute(operation, self.backend.validate(operation, arguments))


def prompt_ids(tokenizer, question, effort):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )


def generation(client, tokenizer):
    for question, answer in (
        ("What is 17 times 3? Reply with just the number.", "51"),
        ("What is the capital of France? Reply with just the city.", "Paris"),
    ):
        for effort in ("none", "high"):
            prompt = prompt_ids(tokenizer, question, effort)
            result = client.sample(prompt, max_tokens=192, temperature=0)["sequences"][0]
            text, ids = result["text"], result["tokens"]
            assert len(ids) == len(result["logprobs"]) <= 192
            assert all(math.isfinite(v) for v in result["logprobs"])
            assert result["sampling_logprobs"] == [0.0] * len(ids)
            assert text.startswith(ROLE)
            stopped = result["finish_reason"] == "stop"
            assert stopped == (ids[-1] == tokenizer.eos_token_id)
            response = text.rpartition(ROLE + TEXT)[2].partition(END)[0].strip().rstrip(".")
            print(
                "greedy",
                answer,
                effort,
                len(ids),
                "thoughts",
                text.count(ROLE + THINK),
                "nonempty thoughts",
                sum(bool(part.partition(END)[0].strip()) for part in text.split(ROLE + THINK)[1:]),
                "stop",
                stopped,
                "exact answer",
                response == answer,
            )
            assert stopped, f"No EOS for {answer} at effort {effort}"
            assert text.endswith(END + tokenizer.eos_token)
            assert response == answer, f"Incorrect answer for {answer} at effort {effort}"


def custom_step(client, row):
    ids = row["input_ids"]
    index = next(i for i, m in enumerate(row["loss_mask"]) if m) + 2
    datum = Datum(ids, target_positions=[index - 1], target_tokens=[[ids[index], ids[index + 1]]])

    def loss_fn(_, scores):
        return -scores[0].log_softmax(-1)[0, 0], {}

    scored = client.forward([datum], top_k=3)["outputs"][0]
    assert len(scored["top_logprobs"][0]) == 3
    result = client.forward_backward_custom([datum], loss_fn)
    torch.testing.assert_close(
        result["outputs"][0]["logprobs"], scored["logprobs"], rtol=1e-5, atol=1e-5
    )
    metrics = client.optim_step(learning_rate=1e-5, algorithm_state={"objective": "ranking"})[
        "metrics"
    ]
    print("ranking", result["metrics"]["custom_loss"], metrics)
    assert metrics["grad_norm"] > 0


def clipped_loss(current, old, advantages):
    ratio = (current - old).exp()
    return -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()


def update_group(client, prompt, group, rewards):
    # Skipping even the optimizer step matters with nonzero momentum.
    if rewards.max() == rewards.min():
        return False
    advantages = rewards - rewards.mean()
    assert advantages.min() < 0 < advantages.max()
    old = torch.tensor([r["logprobs"][0] for r in group])
    behavior = torch.tensor([r["sampling_logprobs"][0] for r in group])
    torch.testing.assert_close(old, behavior, rtol=1e-5, atol=1e-5)
    data = [Datum(prompt + r["tokens"], target_positions=[len(prompt) - 1]) for r in group]

    def loss_fn(_, scores):
        current = torch.cat(scores)
        torch.testing.assert_close(current, old, rtol=1e-5, atol=1e-5)
        return clipped_loss(current, old, advantages), {}

    result = client.forward_backward_custom(data, loss_fn)
    torch.testing.assert_close(
        torch.tensor([r["logprobs"][0] for r in result["outputs"]]), old, rtol=1e-5, atol=1e-5
    )
    metrics = client.optim_step(learning_rate=1e-5)["metrics"]
    assert metrics["grad_norm"] > 0
    new = torch.tensor([r["logprobs"][0] for r in client.forward(data)["outputs"]])
    gain = ((new - old) * advantages).mean().item()
    print(
        "one-token GRPO rewards", rewards.tolist(), metrics, "advantage-weighted logprob gain", gain
    )
    assert gain > 0
    return True


def grpo_step(client, tokenizer):
    """Single-action bandit: sample digits, reward larger digits. No KL or std scaling."""
    prompt = prompt_ids(
        tokenizer, "Choose a random digit from 0 to 9. Give only the digit.", "none"
    )
    prompt += client.encode(ROLE + TEXT)
    for _ in range(3):
        group = client.sample(prompt, max_tokens=1, temperature=1.0, num_samples=8)["sequences"]
        rewards = torch.tensor(
            [int(r["text"]) / 9 if r["text"] in list("0123456789") else -1.0 for r in group]
        )
        if update_group(client, prompt, group, rewards):
            versions = [p._version for p in client.backend.parameters]
            assert not update_group(client, prompt, group, torch.ones_like(rewards))
            assert versions == [p._version for p in client.backend.parameters]
            return
        print("inert reward group, no optimizer step", rewards.tolist())
    raise AssertionError("No nonconstant rewards in three sampled groups")


def response_backward(client, prompt, group, rewards):
    """Clip against the actual sampling policy, not the BF16 full-sequence rescore."""
    data = []
    for row in group:
        tokens = prompt + row["tokens"]
        assert len(row["tokens"]) == len(row["logprobs"]) == len(row["sampling_logprobs"])
        data.append(Datum(tokens, target_positions=list(range(len(prompt) - 1, len(tokens) - 1))))
    lengths = torch.tensor([len(row["tokens"]) for row in group])
    weights = torch.repeat_interleave(rewards - rewards.mean(), lengths)
    assert weights.min() < 0 < weights.max()
    old = torch.cat([torch.tensor(row["logprobs"]) for row in group])
    behavior = torch.cat([torch.tensor(row["sampling_logprobs"]) for row in group])
    delta = old - behavior
    assert torch.isfinite(delta).all()
    print(
        "response lengths",
        lengths.tolist(),
        "cached vs full logprob MAE/max",
        delta.abs().mean().item(),
        delta.abs().max().item(),
        "ratios outside clipping range",
        ((delta.exp() - 1).abs() > 0.2).sum().item(),
    )

    def objective(_, scores):
        current = torch.cat(scores)
        torch.testing.assert_close(current, old, rtol=1e-5, atol=1e-5)
        return clipped_loss(current, behavior, weights), {}

    result = client.forward_backward_custom(data, objective)
    actual = torch.cat([torch.tensor(row["logprobs"]) for row in result["outputs"]])
    torch.testing.assert_close(actual, old, rtol=1e-5, atol=1e-5)
    return data, old, weights


def response_step(client, tokenizer, *, long):
    question = "Choose six random digits, separated by spaces. Return only the digits and spaces."
    if long:
        question = "Ignore the following padding:" + " x" * 1000 + "\n" + question
    prompt = prompt_ids(tokenizer, question, "none") + client.encode(ROLE + TEXT)
    print("multi-token GRPO prompt length", len(prompt))
    assert (len(prompt) >= 1024) == long
    for _ in range(3):
        group = client.sample(prompt, max_tokens=16, temperature=1.0, num_samples=4)["sequences"]
        rewards = []
        for row in group:
            digits = [int(c) for c in row["text"] if c in "0123456789"]
            rewards.append(sum(digits) / (9 * len(digits)) if digits else -1.0)
        if min(rewards) != max(rewards):
            break
    else:
        raise AssertionError("No nonconstant multi-token reward group")
    assert max(len(row["tokens"]) for row in group) > 2
    data, old, weights = response_backward(client, prompt, group, torch.tensor(rewards))
    metrics = client.optim_step(learning_rate=1e-5)["metrics"]
    assert metrics["grad_norm"] > 0
    new = torch.cat([torch.tensor(row["logprobs"]) for row in client.forward(data)["outputs"]])
    gain = ((new - old) * weights).mean().item()
    print("multi-token rewards", rewards, metrics, "advantage-weighted logprob gain", gain)
    assert gain > 0
    return [row["tokens"] for row in group]


def response_replay(client, tokenizer):
    response_step(client, tokenizer, long=False)
    before = client.save_checkpoint("before_sampling")["checkpoint"]
    samples = response_step(client, tokenizer, long=True)
    original = client.save_checkpoint("original")["checkpoint"]
    assert original["parameter_sha256"] != before["parameter_sha256"]
    torch.manual_seed(1001)
    client.load_checkpoint("before_sampling")
    repeated = response_step(client, tokenizer, long=True)
    assert repeated == samples
    replay = client.save_checkpoint("replayed")["checkpoint"]
    assert replay["parameter_sha256"] == original["parameter_sha256"]
    print("multi-token samples and adapter replay exact")


def custom_replay(client, rows):
    optimizer = client.backend.optimizer_name
    assert client.backend.checkpointing
    custom_step(client, rows[1])
    first = client.save_checkpoint("first")["checkpoint"]
    custom_step(client, rows[-1])
    second = client.save_checkpoint("second")["checkpoint"]
    assert first["parameter_sha256"] != second["parameter_sha256"]
    torch.manual_seed(1001)
    restored = client.load_checkpoint("first")
    assert restored["algorithm_state"] == {"objective": "ranking"}
    custom_step(client, rows[-1])
    replayed = client.save_checkpoint("replay")["checkpoint"]
    assert replayed["parameter_sha256"] == second["parameter_sha256"]
    states = [
        torch.load(
            client.backend.checkpoint_dir / name / "state.pt", map_location="cpu", weights_only=True
        )
        for name in ("second", "replay")
    ]
    if optimizer == "muon":
        # Muon groups include string-valued settings unsupported by assert_close.
        original, replay = [s["optimizer"]["parts"]["muon"].pop("param_groups") for s in states]
        assert original == replay
    torch.testing.assert_close(*states, rtol=0, atol=0)
    print(optimizer, "custom adapter, optimizer and RNG replay exact")


def probe(name, model, tokenizer, rows, root):
    load_delta(model, root / "initial")
    model.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    if name == "sft":
        model.train()
        ids = torch.tensor([rows[0]["input_ids"]], device="cuda")
        positions = torch.tensor(rows[0]["loss_mask"], device="cuda").nonzero().flatten()
        compare(model, ids, positions)
        stress_train(model, rows, root)
    else:
        optimizer = "muon" if name == "muon" else "adamw"
        backend = TorchBackend(model, tokenizer, checkpoint_dir=root / name, optimizer=optimizer)
        assert backend.vocab_size == 200058
        client = LocalClient(backend)
        if name == "decode":
            generation(client, tokenizer)
        elif name == "grpo":
            for _ in range(2):
                grpo_step(client, tokenizer)
        elif name == "responses":
            response_replay(client, tokenizer)
        else:
            custom_replay(client, rows)
    print(name, "passed, peak allocated GiB", torch.cuda.max_memory_allocated() / GIB)


def main(snapshot):
    if not __debug__:
        raise RuntimeError("Inkling stress checks require assertions; run without -O")
    assert torch.cuda.device_count() == 1
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(snapshot, local_files_only=True)
    rows = build_rows(tokenizer)
    model = load_model({"model_path": snapshot, "lora_rank": 64, "lora_alpha": 128})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model.save_pretrained(root / "initial", save_embedding_layers=False)
        failures = []
        for name in ("sft", "decode", "responses", "adamw", "muon", "grpo"):
            print("starting", name)
            try:
                probe(name, model, tokenizer, rows, root)
            except Exception:
                import traceback

                traceback.print_exc()
                failures.append(name)
        if failures:
            raise RuntimeError(f"Failed Inkling probes: {failures}")
    print("Inkling stress checks passed")


if __name__ == "__main__":
    os.environ["FLASH_SPOT_CHECKPOINT_SECONDS"] = "600"
    main(sys.argv[1])
