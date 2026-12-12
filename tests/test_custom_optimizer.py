"""Custom-session optimizers on real CPU torch: Muon step math, wiring and checkpoint state."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flash.custom import Datum, TrainingClient
from flash.custom.backend import TorchBackend
from flash.custom.optimizers import CompositeOptimizer, is_muon_parameter
from flash.custom.session import TrainingSession

VOCAB, HIDDEN, RANK = 11, 8, 3


class LoRALinear(torch.nn.Module):
    """A frozen base linear plus PEFT-named LoRA factors (``lora_A.default.weight``...)."""

    def __init__(self, fan_in, fan_out):
        super().__init__()
        self.base_layer = torch.nn.Linear(fan_in, fan_out, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(fan_in, RANK, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(RANK, fan_out, bias=False)})
        torch.nn.init.normal_(self.lora_B["default"].weight, std=0.1)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))


class TinyLoRALM(torch.nn.Module):
    """LoRA matrices (Muon) plus a trainable 1-D bias (AdamW fallback) over a frozen base."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.embed.weight.requires_grad_(False)
        self.hidden = LoRALinear(HIDDEN, HIDDEN)
        self.head = LoRALinear(HIDDEN, VOCAB)
        self.head_bias = torch.nn.Parameter(torch.zeros(VOCAB))
        self.config = SimpleNamespace(_name_or_path="test/tiny-lora")

    def get_output_embeddings(self):
        return self.head.base_layer

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, use_cache=False):
        hidden = torch.tanh(self.hidden(self.embed(input_ids)))
        return SimpleNamespace(logits=self.head(hidden) + self.head_bias)

    def save_pretrained(self, path):
        path.mkdir(parents=True)
        torch.save(self.state_dict(), path / "model.pt")


class TinyTokenizer:
    def save_pretrained(self, path):
        pass


def _backend(tmp_path, optimizer, seed=5):
    torch.manual_seed(seed)
    return TorchBackend(TinyLoRALM(), TinyTokenizer(), checkpoint_dir=tmp_path, optimizer=optimizer)


def _named_trainable(backend):
    return {n: p for n, p in backend.model.named_parameters() if p.requires_grad}


DATA = [Datum([1, 2, 3, 4], [0, 1, 1]), Datum([5, 6, 7], [1, -0.5])]


# --- an independent reference: Keller Jordan's Muon with Moonshot's AdamW-RMS lr scale ---


def reference_newton_schulz(matrix, steps=5, eps=1e-7, dtype=torch.bfloat16):
    """Quintic Newton-Schulz: X <- aX + (bA + cA^2)X with A = XX^T, on the wide orientation.

    Muon runs it in bf16, where rounding is chaotic over five iterations, so the bf16 form uses
    the same fused multiply-adds (one rounding per addmm) to be comparable bit for bit; the fp64
    form checks the iteration itself.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrix.to(dtype)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    x = x / torch.clamp(torch.linalg.vector_norm(x), min=eps)
    for _ in range(steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return (x.T if tall else x).float()


def reference_muon_step(param, grad, buffer, lr, momentum=0.95):
    buffer = momentum * buffer + (1 - momentum) * grad
    nesterov = (1 - momentum) * grad + momentum * buffer
    scale = 0.2 * math.sqrt(max(param.shape))
    return param - lr * scale * reference_newton_schulz(nesterov), buffer


def reference_adamw_step(param, grad, m, v, step, lr, betas=(0.9, 0.999), eps=1e-8):
    m = betas[0] * m + (1 - betas[0]) * grad
    v = betas[1] * v + (1 - betas[1]) * grad * grad
    m_hat, v_hat = m / (1 - betas[0] ** step), v / (1 - betas[1] ** step)
    return param - lr * m_hat / (v_hat.sqrt() + eps), m, v


def test_newton_schulz_reference_orthogonalizes():
    torch.manual_seed(0)
    for shape in ((3, 40), (40, 3), (16, 16)):
        matrix = torch.randn(shape)
        exact = reference_newton_schulz(matrix, dtype=torch.float64)
        singular = torch.linalg.svdvals(exact.double())
        # the quintic trades exact convergence for speed: singular values land near 1, not on it.
        assert singular.min() > 0.5
        assert singular.max() < 1.3
        # same left/right singular vectors as the polar factor U V^T.
        u, _, vh = torch.linalg.svd(matrix.double(), full_matrices=False)
        polar = u @ vh
        cosine = torch.trace(polar.T @ exact.double()) / (polar.norm() * exact.double().norm())
        assert cosine > 0.95
        rounded = reference_newton_schulz(matrix)
        assert (rounded - exact).norm() / exact.norm() < 0.1


def test_muon_splits_lora_matrices_from_everything_else(tmp_path):
    backend = _backend(tmp_path, "muon")
    assert isinstance(backend.optimizer, CompositeOptimizer)
    muon, adamw = backend.optimizer.parts["muon"], backend.optimizer.parts["adamw"]
    named = _named_trainable(backend)
    muon_names = {
        n for n, p in named.items() if any(p is q for q in muon.param_groups[0]["params"])
    }
    assert muon_names == {n for n in named if ".lora_" in n}
    assert list(adamw.param_groups[0]["params"]) == [named["head_bias"]]
    assert muon.defaults["momentum"] == 0.95
    assert muon.defaults["nesterov"] is True
    assert muon.defaults["weight_decay"] == 0.0
    assert adamw.defaults["weight_decay"] == 0.0
    assert muon.defaults["adjust_lr_fn"] == "match_rms_adamw"
    assert not is_muon_parameter("x.lora_embedding_A.default", torch.zeros(2, 2))
    assert not is_muon_parameter("x.lora_A.default.bias", torch.zeros(2))
    assert backend.info()["optimizer"] == "muon"


def test_adamw_default_is_the_original_single_optimizer(tmp_path):
    backend = TorchBackend(TinyLoRALM(), TinyTokenizer(), checkpoint_dir=tmp_path)
    assert type(backend.optimizer) is torch.optim.AdamW
    assert backend.optimizer.defaults["weight_decay"] == 0.0
    assert backend.optimizer.param_groups[0]["params"] == backend.parameters
    assert backend.info()["optimizer"] == "adamw"


def test_unknown_optimizer_and_muon_without_matrices_fail_clearly(tmp_path):
    with pytest.raises(ValueError, match="expected one of: adamw, muon"):
        _backend(tmp_path, "sgd")

    class BiasOnly(TinyLoRALM):
        def __init__(self):
            super().__init__()
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(name == "head_bias")

    with pytest.raises(ValueError, match="2-D LoRA matrices"):
        TorchBackend(BiasOnly(), TinyTokenizer(), checkpoint_dir=tmp_path, optimizer="muon")


def test_muon_steps_match_the_reference_with_global_clipping_and_one_lr(tmp_path):
    backend = _backend(tmp_path, "muon")
    named = _named_trainable(backend)
    expected = {n: p.detach().clone() for n, p in named.items()}
    buffers = {n: torch.zeros_like(p) for n, p in named.items()}
    m = {n: torch.zeros_like(p) for n, p in named.items()}
    v = {n: torch.zeros_like(p) for n, p in named.items()}
    generator = torch.Generator().manual_seed(3)
    for step, (lr, clip) in enumerate(((0.02, 1e9), (0.005, 0.5), (0.01, 1e9)), start=1):
        grads = {n: torch.randn(p.shape, generator=generator) * 3 for n, p in named.items()}
        for name, parameter in named.items():
            parameter.grad = grads[name].clone()
        total = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads.values()]))
        coefficient = min(1.0, clip / (float(total) + 1e-6))
        metrics = backend.optim_step(learning_rate=lr, max_grad_norm=clip)["metrics"]
        assert metrics["grad_norm"] == pytest.approx(float(total), rel=1e-5)
        assert all(group["lr"] == lr for group in backend.optimizer.param_groups)
        for name in named:
            grad = grads[name] * coefficient
            if ".lora_" in name:
                expected[name], buffers[name] = reference_muon_step(
                    expected[name], grad, buffers[name], lr
                )
            else:
                expected[name], m[name], v[name] = reference_adamw_step(
                    expected[name], grad, m[name], v[name], step, lr
                )
            torch.testing.assert_close(named[name].detach(), expected[name])
        assert all(p.grad is None for p in named.values())


def test_match_rms_scale_gives_muon_updates_adamw_rms(tmp_path):
    """The point of the lr scale: one AdamW-scale learning rate moves both groups alike."""
    backend = _backend(tmp_path, "muon")
    named = _named_trainable(backend)
    before = {n: p.detach().clone() for n, p in named.items()}
    for parameter in named.values():
        parameter.grad = torch.randn(parameter.shape)
    backend.optim_step(learning_rate=0.01, max_grad_norm=1e9)
    for name, parameter in named.items():
        rms = (parameter.detach() - before[name]).pow(2).mean().sqrt().item()
        # Muon: ~0.2 * lr per element (Moonshot); Adam's first step: ~lr per element.
        low, high = (0.0015, 0.003) if ".lora_" in name else (0.009, 0.0101)
        assert low < rms < high, (name, rms)


@pytest.fixture(params=["adamw", "muon"])
def session_client(request, tmp_path, monkeypatch):
    backend = _backend(tmp_path, request.param)
    session = TrainingSession(backend)

    class InProcessHTTP:
        def _request(self, method, path, body=None, **kwargs):
            return session.status() if method == "GET" else session.execute(body)

    monkeypatch.setattr("flash.custom.client.ApiClient", lambda *a, **k: InProcessHTTP())
    return TrainingClient("http://localhost", api_key="test"), backend


def test_optimizer_state_round_trips_through_a_new_backend(session_client, tmp_path):
    client, original = session_client
    name = original.optimizer_name
    assert client.optimizer == name
    assert client.status()["optimizer"] == name
    for _ in range(2):
        client.forward_backward(DATA)
        client.optim_step(learning_rate=0.05)
    saved = client.save_checkpoint("durable")["checkpoint"]
    assert saved["optimizer"] == name
    assert json.loads((tmp_path / "durable" / "metadata.json").read_text())["optimizer"] == name
    client.forward_backward(DATA)
    client.optim_step(learning_rate=0.05)
    expected = {n: p.detach().clone() for n, p in _named_trainable(original).items()}

    fresh = _backend(tmp_path / "fresh", name)
    fresh.restore_checkpoint(tmp_path / "durable")
    state = fresh.optimizer.state_dict()
    if name == "muon":
        assert set(state["parts"]) == {"muon", "adamw"}
        assert all("momentum_buffer" in s for s in state["parts"]["muon"]["state"].values())
        assert len(state["parts"]["muon"]["state"]) == 4
    fresh.forward_backward(DATA)
    fresh.optim_step(learning_rate=0.05, max_grad_norm=1.0)
    for key, parameter in _named_trainable(fresh).items():
        assert torch.equal(parameter, expected[key]), key


@pytest.mark.parametrize(("saved", "session"), [("muon", "adamw"), ("adamw", "muon")])
def test_restore_refuses_another_optimizers_checkpoint(tmp_path, saved, session):
    writer = _backend(tmp_path, saved)
    writer.save_checkpoint("ckpt")
    reader = _backend(tmp_path / "other", session, seed=8)
    before = {n: p.detach().clone() for n, p in _named_trainable(reader).items()}
    with pytest.raises(ValueError, match=f"set \\[custom\\] optimizer = '{saved}'"):
        reader.restore_checkpoint(tmp_path / "ckpt")
    for key, parameter in _named_trainable(reader).items():
        assert torch.equal(parameter, before[key])


def test_checkpoints_without_the_field_are_adamw(tmp_path):
    writer = _backend(tmp_path, "adamw")
    writer.forward_backward(DATA)
    writer.optim_step(learning_rate=0.05, max_grad_norm=1.0)
    writer.save_checkpoint("legacy")
    metadata_path = tmp_path / "legacy" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    del metadata["optimizer"]
    metadata_path.write_text(json.dumps(metadata))
    _backend(tmp_path / "a", "adamw").restore_checkpoint(tmp_path / "legacy")
    with pytest.raises(ValueError, match="trained with optimizer = 'adamw'"):
        _backend(tmp_path / "m", "muon").restore_checkpoint(tmp_path / "legacy")


def test_composite_state_with_other_parts_is_refused(tmp_path):
    backend = _backend(tmp_path, "muon")
    with pytest.raises(ValueError, match="optimizer parts"):
        backend.optimizer.load_state_dict(torch.optim.AdamW(backend.parameters).state_dict())


def test_muon_on_real_peft_lora_adapter(tmp_path):
    """PEFT's own parameter names: every lora_A/lora_B weight goes to Muon and steps."""
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from peft import LoraConfig, get_peft_model

    config = transformers.LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(1)
    model = get_peft_model(
        transformers.LlamaForCausalLM(config),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0, target_modules="all-linear"),
    )
    backend = TorchBackend(model, TinyTokenizer(), checkpoint_dir=tmp_path, optimizer="muon")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names
    assert all(".lora_A." in n or ".lora_B." in n for n in names)
    assert set(backend.optimizer.parts) == {"muon"}
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    backend.forward_backward(DATA)
    backend.optim_step(learning_rate=0.01, max_grad_norm=1.0)
    moved = [
        n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p, before[n])
    ]
    # lora_B starts at zero, so its step moves it; lora_A then has a zero gradient this step.
    assert moved
    assert all(".lora_B." in n for n in moved)
