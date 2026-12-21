"""Exercise the separate 35B benchmark against the pinned PEFT and torch versions."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
if (torch.__version__.split("+")[0], peft.__version__, transformers.__version__) != (
    "2.10.0",
    "0.21.2",
    "5.12.1",
):
    pytest.skip("requires pinned worker stack", allow_module_level=True)

# The pinned verl checkout also has a top-level scripts package.
spec = importlib.util.spec_from_file_location(
    "benchmark_moe_fold", Path(__file__).resolve().parents[1] / "scripts/benchmark_moe_fold.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture
def case():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        block = bench.make_block("cpu", experts=16, hidden=64, width=32)
        x = torch.randn(1, 11, 64, dtype=torch.bfloat16, requires_grad=True)
        yield block, x, torch.randn_like(x)


def test_only_duplicate_folds_removed_and_no_persistent_state(case):
    block, x, cotangent = case
    original = {k: id(p) for k, p in block.named_parameters()}
    result = bench.verify(block, x, cotangent)
    assert result["calls"] == [8, 4]
    assert result["exact_tensors"] == 14
    stock, candidate = result["fold_output_bytes"]
    assert stock == 2 * candidate
    assert candidate == 2 * 16 * 3 * 64 * 32 * 2
    assert original == {k: id(p) for k, p in block.named_parameters()}
    assert "_activate_lora" not in vars(block.experts)
    assert "_activate_lora" not in vars(block.experts.base_layer)


def test_updates_do_not_reuse_old_expert_weights(case):
    block, x, cotangent = case
    with bench.single_fold(block):
        before = bench.train_block(block, x, cotangent)
        torch.optim.AdamW(block.parameters(), lr=0.01).step()
        after = bench.train_block(block, x, cotangent)
    assert not torch.equal(before, after)
    assert torch.equal(after, bench.train_block(block, x, cotangent))


@pytest.mark.parametrize("mode", ["eval", "inference", "late_hook"])
def test_nontraining_or_hooked_experts_use_stock(case, mode):
    block, x, _ = case
    with bench.single_fold(block), bench.count_folds() as calls:
        if mode == "eval":
            block.eval()(x)
        elif mode == "inference":
            with torch.inference_mode():
                block(x)
        else:

            def replace_output(module, args, out):
                return torch.zeros_like(out)

            base = block.experts.get_base_layer()
            with base.register_forward_hook(replace_output):
                out = block(x)
            flat = x.flatten(0, 1)
            shared = torch.sigmoid(block.shared_expert_gate(flat)) * block.shared_expert(flat)
            assert torch.equal(out, shared.view_as(x))
    assert len(calls) == 4


@pytest.mark.parametrize("factor", ["lora_A", "lora_B"])
def test_parametrized_factor_does_not_consume_an_extra_rng_draw(case, factor):
    block, x, cotangent = case
    layer = getattr(block.experts, factor)["default"]
    torch.nn.utils.parametrize.register_parametrization(layer, "weight", torch.nn.Dropout(0.5))
    rng = torch.get_rng_state()
    stock = bench.train_block(block, x, cotangent)
    stock_grad = x.grad.clone()
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    with bench.single_fold(block), bench.count_folds() as calls:
        candidate = bench.train_block(block, x, cotangent)
    assert torch.equal(candidate, stock)
    assert torch.equal(x.grad, stock_grad)
    assert torch.equal(torch.get_rng_state(), after)
    assert len(calls) == 6  # Only the other, unparametrized projection is optimized.


def test_exception_unwinds_parametrizations_and_scope(case, monkeypatch):
    block, x, _ = case
    keys = set(block.state_dict())
    base = block.experts.get_base_layer()

    def fail(*args, **kwargs):
        raise RuntimeError("grouped compute failed")

    with monkeypatch.context() as scope:
        scope.setattr(base, "_apply_gate", fail)
        with pytest.raises(RuntimeError, match="grouped compute failed"), bench.single_fold(block):
            block(x)
    assert not torch.nn.utils.parametrize.is_parametrized(base)
    assert set(block.state_dict()) == keys
    with bench.count_folds() as calls:
        block(x)
    assert len(calls) == 4


def test_fold_rechecks_grad_mode_and_mutated_factors():
    weight = torch.zeros(8, 4, 4, dtype=torch.bfloat16)
    left = torch.ones_like(weight, requires_grad=True)
    right = torch.ones_like(weight)
    proxy = bench._OneUseFold(left, right, 1.0)
    with torch.no_grad():
        proxy(weight)
    assert proxy(weight).requires_grad
    proxy = bench._OneUseFold(left, right, 1.0)
    old = proxy(weight)
    right.mul_(2)
    assert torch.equal(proxy(weight), 2 * old)
