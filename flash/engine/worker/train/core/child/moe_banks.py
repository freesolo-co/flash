"""Keep only the immutable expert projections local on a one-rank FSDP2 mesh."""

from contextlib import contextmanager

import torch
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from flash.engine.worker.train.core.child import moe_policy

_GEOMETRY = (256, 2048, 512)


def _identify(module, device):
    from peft.tuners.lora.layer import ParamWrapper
    from transformers.activations import SiLUActivation
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeExperts,
        Qwen3_5MoeSparseMoeBlock,
    )

    experts, hidden, width = _GEOMETRY
    owners = []
    banks = set()
    for block in module.modules():
        if not isinstance(block, Qwen3_5MoeSparseMoeBlock):
            continue
        outer = block.experts
        if type(outer) is not ParamWrapper or type(outer.base_layer) is not ParamWrapper:
            raise ValueError("unexpected expert wrappers")
        inner = outer.base_layer
        owner = inner.base_layer
        # Moving this child must not also move adapters, buffers or other state.
        if not (
            type(owner) is Qwen3_5MoeExperts
            and set(owner._parameters) == {"gate_up_proj", "down_proj"}
            and tuple(owner._modules) == ("act_fn",)
            and type(owner.act_fn) is SiLUActivation
            and not any(
                (
                    owner._buffers,
                    owner.act_fn._modules,
                    owner.act_fn._buffers,
                    owner.act_fn._parameters,
                    owner.act_fn._forward_hooks,
                    owner.act_fn._forward_pre_hooks,
                    owner.act_fn._backward_hooks,
                )
            )
        ):
            raise ValueError("unexpected expert owner")
        owners.append(owner)
        for wrapper, name, shape in (
            (inner, "gate_up_proj", (experts, 2 * width, hidden)),
            (outer, "down_proj", (experts, hidden, width)),
        ):
            value = getattr(owner, name)
            if not (
                wrapper.parameter_name == name
                and wrapper.get_param() is value
                and not wrapper.merged
                and not wrapper.disable_adapters
                and wrapper.active_adapters == ["default"]
                and type(value) is torch.nn.Parameter
                and not value.requires_grad
                and value.is_contiguous()
                and value.dtype == torch.bfloat16
                and value.shape == shape
                and (value.device.type == "cpu" or value.device == device)
            ):
                raise ValueError("unsupported frozen projection")
            banks.add(value)
    selected = {k: p for k, p in module.named_parameters(remove_duplicate=False) if p in banks}
    if not (
        len(owners) == 40
        and len(selected) == len(banks) == 80
        and len({(p.device, p.untyped_storage().data_ptr()) for p in banks}) == 80
        and all("lora_" not in k for k in selected)
    ):
        raise ValueError("missing or aliased frozen projections")
    return owners, selected


class LocalBanks:
    def __init__(self, params):
        self.params = params
        self.pointers = {k: p.data_ptr() for k, p in params.items()}

    def check_storage(self, state):
        for name, ptr in self.pointers.items():
            value = state.get(name)
            if (
                value is None
                or isinstance(value, DTensor)
                or value.dtype != torch.bfloat16
                or value.device != self.params[name].device
                or value.data_ptr() != ptr
            ):
                raise RuntimeError("FSDP2 replaced frozen expert storage")

    def verify(self, module):
        params = dict(module.named_parameters())
        self.check_storage(params)
        if any(params[k] is not p or p.requires_grad for k, p in self.params.items()):
            raise RuntimeError("FSDP2 changed a frozen expert parameter")
        if any(
            not isinstance(p, DTensor) or p.device_mesh.size() != 1
            for k, p in params.items()
            if k not in self.params
        ):
            raise RuntimeError("unexpected unsharded parameter outside frozen experts")

    @contextmanager
    def compatible_load(self, module):
        """Localize legacy full-state banks only. Compact validation still owns missing keys."""
        if torch.distributed.get_world_size() != 1:
            raise RuntimeError("local expert restore requires one rank")
        self.verify(module)

        def convert(root, state, prefix, *args):
            if root is not module or prefix:
                raise RuntimeError("expected a root model load")
            converted = {}
            for name, param in self.params.items():
                if name not in state:
                    continue
                value = state[name]
                if isinstance(value, DTensor):
                    mesh = value.device_mesh
                    if not (
                        mesh.ndim == mesh.size() == 1
                        and mesh.get_coordinate() == [0]
                        and value.shape == param.shape
                        and len(value.placements) == 1
                        and (value.placements[0].is_shard() or value.placements[0].is_replicate())
                    ):
                        raise ValueError("invalid frozen expert checkpoint placement")
                    value = value.to_local()
                if not (
                    type(value) is torch.Tensor
                    and not value.is_meta
                    and value.shape == param.shape
                    and value.dtype == param.dtype
                ):
                    raise ValueError("invalid frozen expert checkpoint tensor")
                converted[name] = value
            state.update(converted)

        with module.register_load_state_dict_pre_hook(convert):
            yield
        self.verify(module)


def try_place(engine, module):
    from verl.utils.fsdp_utils import apply_fsdp2, fsdp2_load_full_state_dict

    device = moe_policy.rank_device(engine, module)
    if device is None:
        return None
    try:
        owners = _identify(module, device)[0]
    except ValueError:
        return None
    # No fallback past here. Capture rank zero's state *after* moving the banks,
    # or the distributed full-state load can allocate a second set on the GPU.
    for owner in owners:
        owner.to(device=device)
    # Parameter objects may have changed during CPU -> CUDA transfer.
    banks = LocalBanks(_identify(module, device)[1])
    full_state = module.state_dict()
    banks.check_storage(full_state)
    engine._autocast_dtype = torch.bfloat16
    engine.scaler = None
    engine._uses_fsdp2_cpu_offload_policy = False
    mesh = engine.device_mesh
    kwargs = {
        "mesh": mesh,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        ),
        "reshard_after_forward": True,
        "offload_policy": None,
        "ignored_params": set(banks.params.values()),
    }
    apply_fsdp2(module, kwargs, engine.engine_config)
    banks.verify(module)
    loaded = False

    def check_load(root, state, prefix, *args):
        nonlocal loaded
        if root is not module or prefix or loaded:
            raise RuntimeError("unexpected FSDP2 cold load")
        banks.check_storage(state)
        loaded = True

    with module.register_load_state_dict_pre_hook(check_load):
        fsdp2_load_full_state_dict(module, full_state, mesh, None)
    banks.verify(module)
    wrapped = sum(
        isinstance(m, FSDPModule) and hasattr(getattr(m, "mlp", None), "experts")
        for m in module.modules()
    )
    if not (
        loaded
        and isinstance(module, FSDPModule)
        and wrapped == 40
        and all(p.device == device for p in module.parameters())
        and moe_policy.valid_trainables(module)
    ):
        raise RuntimeError("incomplete frozen expert placement")
    return banks
