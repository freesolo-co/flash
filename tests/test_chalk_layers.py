"""Layer-only training must not change routing, weights or FSDP ownership."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.core.catalog import get_model
from flash.engine.worker.train.core.child import chalk_layers
from flash.engine.worker.train.core.child.options import RuntimeOptions


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.6-35B-A3B"])
def test_child_checks_geometry_and_real_device(model_id):
    info = get_model(model_id)
    arch = "qwen3_5_moe" if info.is_moe else "qwen3_5"
    rt = RuntimeOptions(
        "sft", 1, "ready", chalk_kernels=True, chalk_layer_model=model_id, gdn_model_type=arch
    )
    text = SimpleNamespace(
        hidden_size=info.hidden_size, num_hidden_layers=info.num_layers, hidden_act="silu"
    )
    config = SimpleNamespace(model_type=arch, get_text_config=lambda: text)
    module = SimpleNamespace(config=config, dtype="bf16")
    model = SimpleNamespace(use_remove_padding=True, lora_adapter_path=None)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        is_bf16_supported=lambda: True,
        get_device_capability=lambda: (9, 0),
    )
    torch = SimpleNamespace(
        bfloat16="bf16", cuda=cuda, distributed=SimpleNamespace(get_world_size=lambda: 1)
    )
    if info.is_moe:
        # A launch serialized before the failed 35B qualification must also stay stock.
        assert not chalk_layers.supported(rt, model, module, torch)
        return
    assert chalk_layers.supported(rt, model, module, torch)
    for obj, field, bad in [
        (text, "hidden_size", 7),
        (text, "num_hidden_layers", 2),
        (text, "hidden_act", "gelu"),
        (module, "dtype", "float32"),
        (config, "model_type", "unknown"),
        (config, "get_text_config", None),
        (cuda, "device_count", lambda: 2),
        (cuda, "get_device_capability", lambda: (7, 5)),
        (cuda, "is_bf16_supported", lambda: False),
        (model, "use_remove_padding", False),
        (model, "lora_adapter_path", "adapter"),
        (torch.distributed, "get_world_size", lambda: 2),
    ]:
        old = getattr(obj, field)
        setattr(obj, field, bad)
        assert not chalk_layers.supported(rt, model, module, torch)
        setattr(obj, field, old)
    text.quantization_config = {"bits": 8}
    assert not chalk_layers.supported(rt, model, module, torch)


def _decoder(moe):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    config = SimpleNamespace(
        hidden_size=16,
        hidden_act="silu",
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
    )
    block = torch.nn.Module()
    if moe:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

        block.mlp = Qwen3_5MoeSparseMoeBlock(config)
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5RMSNorm

        block.mlp = Qwen3_5MLP(config, 32)
        block.input_layernorm = Qwen3_5RMSNorm(16)
        block.post_attention_layernorm = Qwen3_5RMSNorm(16)
    text = torch.nn.Module()
    text.layers = torch.nn.ModuleList([block])
    if not moe:
        text.norm = Qwen3_5RMSNorm(16)
    return SimpleNamespace(
        model=SimpleNamespace(language_model=text),
        config=SimpleNamespace(model_type="qwen3_5_moe" if moe else "qwen3_5"),
    )


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_real_transformers_layer_scope_and_cpu_fallback(monkeypatch, moe, reject):
    torch = pytest.importorskip("torch")
    module = _decoder(moe)
    sibling = _decoder(moe)
    mlps, norms = chalk_layers._targets(module)
    sibling_mlp = chalk_layers._targets(sibling)[0][0]
    original = type(sibling_mlp).forward
    text = module.model.language_model
    weights = list(text.named_parameters())
    assert len(norms) == (0 if moe else 3)
    ops = ModuleType("chalk.ops")
    ops.rmsnorm = Mock()
    ops.swiglu = Mock()
    if reject:
        ops.swiglu._self_test.side_effect = RuntimeError("parity")
    monkeypatch.setitem(sys.modules, "chalk.ops", ops)
    x = torch.randn(4, 16, requires_grad=True)

    def run():
        y = mlps[0](norms[0](x) if norms else x)
        return y.detach(), torch.autograd.grad(y.sum(), x)[0]

    before = run()
    assert chalk_layers.install(module) is not reject
    assert all(("forward" in vars(layer)) is not reject for layer in mlps + norms)
    assert type(sibling_mlp).forward is original
    assert "forward" not in vars(sibling_mlp)
    assert [(k, id(v)) for k, v in weights] == [(k, id(v)) for k, v in text.named_parameters()]
    if moe:
        for layer in (text.layers[0].mlp, text.layers[0].mlp.gate, text.layers[0].mlp.experts):
            assert "forward" not in vars(layer)
        ops.rmsnorm.load_rmsnorm.assert_not_called()
    for a, b in zip(before, run(), strict=True):
        assert torch.equal(a, b)
    ops.swiglu.load_swiglu.return_value.assert_not_called()
    ops.rmsnorm.load_rmsnorm.return_value.assert_not_called()


@pytest.mark.parametrize("moe", [False, True])
def test_late_activation_hook_preserves_order_values_and_gradients(monkeypatch, moe):
    torch = pytest.importorskip("torch")
    module = _decoder(moe)
    mlp = chalk_layers._targets(module)[0][0].bfloat16()
    ops = ModuleType("chalk.ops")
    ops.rmsnorm, ops.swiglu = Mock(), Mock()
    ops.swiglu.is_plain_silu.side_effect = lambda act: not act._forward_hooks
    fused = ops.swiglu.load_swiglu.return_value
    fused.side_effect = lambda gate, up: torch.nn.functional.silu(gate) * up
    monkeypatch.setitem(sys.modules, "chalk.ops", ops)
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    order = []

    def hooked(layer, args, out):
        order.append("activation")
        return out.square()

    def run():
        order.clear()
        with mlp.act_fn.register_forward_hook(hooked):
            y = mlp(x)
        assert order == ["activation", "up"]
        return y.detach(), torch.autograd.grad(y.sum(), x)[0]

    with mlp.up_proj.register_forward_hook(lambda *_: order.append("up")):
        before = run()
        assert chalk_layers.install(module)
        # Trigger the device branch on CPU tensors without loading a CUDA kernel.
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        for a, b in zip(before, run(), strict=True):
            assert torch.equal(a, b)
        fused.assert_not_called()
        mlp(x)
        fused.assert_called_once()


def test_fused_calls_use_current_projections_after_lora(monkeypatch):
    torch = pytest.importorskip("torch")
    tensor = SimpleNamespace(is_cuda=True, device="cuda", dtype=torch.bfloat16)
    mlp = SimpleNamespace(
        down_proj=Mock(),
        gate_proj=Mock(),
        up_proj=Mock(return_value=tensor),
        act_fn=torch.nn.SiLU(),
    )
    norm = SimpleNamespace(weight=tensor, eps=1e-6)
    activation, normalize = Mock(), Mock()
    monkeypatch.setattr(
        chalk_layers,
        "_prepare",
        lambda model: ([mlp], [norm], activation, normalize, lambda _: True),
    )
    assert chalk_layers.install(object())
    mlp.gate_proj = Mock(return_value=tensor)
    assert mlp.forward(tensor) is mlp.down_proj.return_value
    mlp.gate_proj.assert_called_once_with(tensor)
    activation.assert_called_once_with(tensor, tensor)
    mlp.down_proj.assert_called_once_with(activation.return_value)
    assert norm.forward(tensor) is normalize.return_value
    normalize.assert_called_once_with(tensor, tensor, 1e-6)
