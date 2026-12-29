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


def _native_client(tmp_path, optimizer="adamw"):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from flash.custom.backend import TorchBackend
    from flash.engine.worker.train.sft.child.inkling_model import attach_lora
    from scripts.stress_inkling import LocalClient

    vocab = {f"word{i}": i for i in range(120)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="word0")),
        eos_token="word2",
        pad_token="word1",
    )
    model = attach_lora(tiny_model(), 4, 8)
    return LocalClient(TorchBackend(model, tokenizer, checkpoint_dir=tmp_path, optimizer=optimizer))


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_local_custom_gradient_and_optimizer_replay(tmp_path, optimizer):
    from flash.custom.types import Datum
    from scripts.stress_inkling import custom_replay

    client = _native_client(tmp_path, optimizer)
    backend = client.backend
    assert backend.vocab_size == 120
    tokens = [4, 9, 6, 8, 3, 5, 11, 7, 2]
    positions = [2, 5, 7]
    targets = [[8, 6], [11, 119], [2, 7]]
    datum = Datum(tokens, target_tokens=targets, target_positions=positions)
    with pytest.raises(ValueError, match=r"token must be an integer in \[0, 119\]"):
        client.forward([Datum([4, 120])])
    # Native full softmax, independent of the backend's sparse gather and client VJP.
    logits = backend.model(input_ids=torch.tensor([tokens[:-1]]), use_cache=False).logits
    selected = logits[0, positions].log_softmax(-1).gather(1, torch.tensor(targets))
    loss = torch.nn.functional.cross_entropy(selected, torch.tensor([0, 1, 0]))
    expected = torch.autograd.grad(loss, backend.parameters)

    def objective(_, scores):
        return -scores[0].log_softmax(-1)[range(3), [0, 1, 0]].mean(), {}

    result = client.forward_backward_custom([datum], objective)
    assert result["metrics"]["custom_loss"] == pytest.approx(loss.item())
    torch.testing.assert_close(torch.tensor(result["outputs"][0]["logprobs"]), selected)
    torch.testing.assert_close(tuple(p.grad for p in backend.parameters), expected)
    assert all(p.grad is None for p in backend.model.parameters() if not p.requires_grad)
    client.zero_grad()
    row = {"input_ids": tokens, "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1, 1]}
    custom_replay(client, [row, row])


@pytest.fixture
def native_https_session(tmp_path, monkeypatch):
    import secrets
    import socket
    import threading

    import uvicorn

    from flash.custom.managed import session_tls, session_token
    from flash.custom.server import create_app
    from flash.custom.session import TrainingSession

    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", secrets.token_hex(32))
    identity = session_tls("inkling", 0)
    token = session_token("inkling", 0)
    for name, value in identity.items():
        (tmp_path / name).write_text(value)
    session = TrainingSession(_native_client(tmp_path / "checkpoints").backend)
    ready = threading.Event()

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    config = uvicorn.Config(
        create_app(session, token),
        ssl_certfile=str(tmp_path / "cert"),
        ssl_keyfile=str(tmp_path / "key"),
        log_config=None,
        access_log=False,
        ws="none",
    )
    server = Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"https://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            assert ready.wait(10)
            assert server.started
            yield url, token, identity["cert"], session
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def test_native_https_custom_retry_and_replay(native_https_session, monkeypatch):
    from flash.client.http import ApiError
    from flash.custom.client import TrainingClient
    from scripts.stress_inkling import custom_step

    url, token, cert, session = native_https_session
    with pytest.raises(ApiError) as error:
        TrainingClient(url, api_key="wrong", tls_cert=cert, timeout=10)
    assert error.value.status == 401
    assert session.attached_at is None
    client = TrainingClient(url, api_key=token, tls_cert=cert, timeout=10)
    assert session.attached_at is not None
    row = {"input_ids": [4, 9, 6, 8, 3, 5, 11, 7, 2], "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1, 1]}
    custom_step(client, row)
    first = client.save_checkpoint("first")["checkpoint"]
    request = client._http._request

    def lose_response(method, path, payload, **kwargs):
        response = request(method, path, payload, **kwargs)
        if payload["operation"] == "optim_step":
            raise TimeoutError("lost optimizer response")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(client._http, "_request", lose_response)
        with pytest.raises(TimeoutError, match="lost optimizer"):
            custom_step(client, row)
    assert (client.step, session.step) == (1, 2)
    pending = client.pending_request
    assert client.retry_pending()["sequence"] == pending["sequence"]
    assert (client.step, client.model_version, session.step) == (2, 2, 2)
    assert sum(event["operation"] == "optim_step" for event in client.logs()["events"]) == 2
    stale = {**pending, "sequence": pending["sequence"] + 1}
    with pytest.raises(ApiError, match="stale model version") as error:
        request("POST", "/v1/custom/operation", stale)
    assert error.value.status == 409
    second = client.save_checkpoint("second")["checkpoint"]
    assert first["parameter_sha256"] != second["parameter_sha256"]
    client.load_checkpoint("first")
    assert client.restored_state == {"objective": "ranking"}
    custom_step(client, row)
    assert (client.step, client.model_version) == (3, 4)
    assert (
        client.save_checkpoint("replay")["checkpoint"]["parameter_sha256"]
        == second["parameter_sha256"]
    )
    client.close()
    assert session.closed
    assert not session.failed


def test_local_group_update_clipping_and_inert_momentum(tmp_path):
    from scripts.stress_inkling import clipped_loss, update_group

    # Fresh on-policy ratios are one. Independently exercise both clipped tails.
    current = torch.tensor([1.4, 0.6, 1.4, 0.6]).log().requires_grad_()
    clipped_loss(current, torch.zeros(4), torch.tensor([1.0, -1.0, -1.0, 1.0])).backward()
    torch.testing.assert_close(current.grad, torch.tensor([0.0, 0.0, 0.35, -0.15]))
    client = _native_client(tmp_path)
    prompt = [4, 9, 6, 8, 3, 5, 11, 7, 9, 3]
    group = client.sample(prompt, max_tokens=1, temperature=1.0, num_samples=8)["sequences"]
    rewards = torch.tensor([r["tokens"][0] % 10 for r in group], dtype=torch.float32)
    assert update_group(client, prompt, group, rewards)
    client.save_checkpoint("before")
    assert not update_group(client, prompt, group, torch.ones_like(rewards))
    client.save_checkpoint("after")
    states = [
        torch.load(tmp_path / name / "state.pt", weights_only=True) for name in ("before", "after")
    ]
    torch.testing.assert_close(*states, rtol=0, atol=0)


def test_response_clipping_uses_sampling_scores_not_rescores(tmp_path):
    """Force cached/full drift across both clip boundaries, even on the FP32 CPU model."""
    from scripts.stress_inkling import response_backward

    client = _native_client(tmp_path)
    backend = client.backend
    prompt = [4, 9, 6, 8, 3, 5, 11]
    group, dense = [], []
    for tokens, ratios in (([7, 2], [1.4, 0.6]), ([5, 3, 2], [0.6, 1.4, 1.1])):
        ids = torch.tensor([prompt + tokens[:-1]])
        logits = backend.model(input_ids=ids, use_cache=False).logits
        selected = -torch.nn.functional.cross_entropy(
            logits[0, -len(tokens) :], torch.tensor(tokens), reduction="none"
        )
        dense.append(selected)
        group.append(
            {
                "tokens": tokens,
                "logprobs": selected.detach().tolist(),
                "sampling_logprobs": (selected.detach() - torch.tensor(ratios).log()).tolist(),
            }
        )

    # Centered rewards are +1 and -1. The first token in each response is clipped;
    # the remaining three retain the signed likelihood ratio in their derivative.
    derivative = torch.tensor([0.0, -0.6, 0.0, 1.4, 1.1]) / 5
    expected = torch.autograd.grad(torch.cat(dense), backend.parameters, grad_outputs=derivative)
    response_backward(client, prompt, group, torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(tuple(p.grad for p in backend.parameters), expected)


def test_sampled_response_only_policy_gradients(tmp_path):
    """Compare cached decoding and sparse response-only training to native dense scoring."""
    from scripts.stress_inkling import response_backward

    client = _native_client(tmp_path)
    backend = client.backend
    prompt = [4, 9, 6, 8, 3, 5, 11]  # The tiny model's sliding window is eight.
    group = client.sample(prompt, max_tokens=7, temperature=1.0, num_samples=4)["sequences"]
    rewards = torch.tensor([sum(r["tokens"]) / len(r["tokens"]) for r in group])
    advantages = rewards - rewards.mean()
    assert advantages.min() < 0 < advantages.max()
    assert max(len(r["tokens"]) for r in group) > 2
    old, dense = [], []
    for row in group:
        completion = row["tokens"]
        tokens = prompt + completion
        assert (row["finish_reason"] == "stop") == (completion[-1] == 2)
        assert 2 not in completion[:-1]
        policy = torch.tensor(row["logprobs"])
        old.append(policy)
        torch.testing.assert_close(torch.tensor(row["sampling_logprobs"]), policy)
        logits = backend.model(input_ids=torch.tensor([tokens[:-1]]), use_cache=False).logits
        selected = -torch.nn.functional.cross_entropy(
            logits[0, -len(completion) :], torch.tensor(completion), reduction="none"
        )
        torch.testing.assert_close(selected, policy)
        dense.append(selected)

    # At the collecting policy the ratio is one, so the clipped derivative must
    # equal the plain reward-weighted policy gradient (no prompt terms).
    weights = torch.repeat_interleave(advantages, torch.tensor([len(x) for x in old]))
    expected = torch.autograd.grad(-(torch.cat(dense) * weights).mean(), backend.parameters)

    response_backward(client, prompt, group, rewards)
    torch.testing.assert_close(tuple(p.grad for p in backend.parameters), expected)
    assert client.optim_step(learning_rate=1e-5)["metrics"]["grad_norm"] > 0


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


def test_repeated_emergency_restarts_and_checkpoint_rotation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import load_file

    from flash.engine.worker.train.sft.child import inkling
    from flash.engine.worker.train.sft.child.inkling_model import attach_lora

    notice = tmp_path / "notice"
    monkeypatch.setenv(inkling.preemption.NOTICE_ENV, str(notice))
    monkeypatch.setenv("FLASH_SPOT_CHECKPOINT_SECONDS", "600")
    rows = [
        {
            "input_ids": list(range(4, 4 + n)),
            "loss_mask": [int(j % 3 != 0) for j in range(n)],
            "images": [],
            "multimodal_inputs": b"",
        }
        for n in (7, 8, 9, 17, 33)
    ]
    path = tmp_path / "mixed.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    reference, interrupted = tmp_path / "ref", tmp_path / "run"

    def train(root, resume=0, stop=None):
        def log(metrics, step):
            if step + 1 == stop:
                notice.write_text('{"save_by": 9999999999}')

        opts = SimpleNamespace(
            train_files=path,
            total_steps=20,
            resume_step=resume,
            loop_epochs=4,
            save_at_steps=[3],
            lr=0.001,
            warmup_ratio=0.25,
            local_dir=root,
            readiness_path=tmp_path / "ready",
            checkpoint_published_dir=root,
            max_length=33,
            lora_adapter_path=None,
        )
        inkling.train(opts, attach_lora(tiny_model(), 4, 8), SimpleNamespace(log=log))

    train(reference)
    resume = 0
    for stop in (2, 5, 11, 15, 19):
        with pytest.raises(SystemExit) as exc:
            train(interrupted, resume, stop)
        assert exc.value.code == 75
        notice.unlink()
        assert (interrupted / "latest_checkpointed_iteration.txt").read_text() == str(stop)
        if stop > 2:
            assert (interrupted / "global_step_3").exists() == (stop <= 11)
        if stop == 11:
            (interrupted / "step-3").touch()
        resume = stop
    train(interrupted, resume)
    assert list(interrupted.glob("global_step_*")) == [interrupted / "global_step_20"]

    def state(root):
        step = root / "global_step_20"
        return (
            load_file(step / "huggingface/adapter_model.safetensors"),
            torch.load(step / "training_state.pt", weights_only=True),
        )

    torch.testing.assert_close(state(interrupted), state(reference), rtol=0, atol=0)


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
