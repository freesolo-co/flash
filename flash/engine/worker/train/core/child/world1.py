"""verl's FSDP engine at world size one, without wrapping the module in FSDP2.

Every Flash training run trains on one GPU, where FSDP2 shards nothing: each ``fully_shard`` unit
still all-gathers into a separate unsharded copy, casts it, runs pre/post hooks and reduces the
gradient through a one-rank "collective". Skipping the wrapper measured +3% (9B) to +22% (0.8B)
train throughput with lower peak memory. Dropping FSDP2 must not change what is trained, so
everything FSDP2 does to numerics or to the on-disk format is reproduced here explicitly:

* **forward dtypes.** ``MixedPrecisionPolicy(param_dtype, cast_forward_inputs=True)`` casts the
  floating-point positional/keyword inputs of the root and of every ``fully_shard`` unit to
  ``param_dtype`` before the unit runs. :func:`install_input_casts` registers the same cast,
  using torch's own ``_cast_fp_tensor``, on exactly the modules verl's ``apply_fsdp2`` wraps.
  Parameters are used as stored: eligibility requires every frozen parameter already in
  ``param_dtype`` (Flash builds the base in bf16), so FSDP2's all-gather cast is the identity. A
  trainable fp32 parameter (warm-start adapters PEFT loads in fp32) is allowed only as a LoRA
  ``nn.Linear`` weight: FSDP2 computes with its bf16 copy, and verl's ``torch.autocast`` makes
  ``F.linear`` use the identical bf16 cast, with the bf16 gradient cast back to fp32.
* **gradient accumulation.** With ``reduce_dtype`` fp32 FSDP2 does not accumulate a bf16
  parameter's micro-batch gradients in bf16: while gradient sync is deferred it upcasts and sums
  them in fp32 (``FSDPParam.to_accumulated_grad_if_needed``), and the final reduce casts the fp32
  sum back to the parameter dtype and adds it to any gradient already held.
  :class:`GradAccumulator` reproduces that order exactly; parameters already in ``reduce_dtype``
  accumulate natively, as they do under FSDP2.
* **checkpoints.** FSDP2 world-1 checkpoints hold every parameter as a ``DTensor`` placed
  ``Shard(0)`` on the one-rank mesh (buffers stay plain) and Adam moments as matching DTensors,
  stamped ``FSDP_version: 2``. :func:`dtensor_save_hooks` writes that same format, and
  :func:`local_load_hooks` reads either it or plain tensors back into the plain module, so
  checkpoints stay interchangeable with FSDP2 runs, older Flash workers, Flash's resume inspector
  and the adapter merger.
* **weight sync.** FSDP2's LoRA collection returns fresh CPU copies (``full_tensor().cpu()``);
  without FSDP verl would hand the rollout live GPU views of the training parameters.
  :func:`owned_tensors` restores private copies on the same device FSDP2 would have produced.

Paths that genuinely need FSDP (multi-rank, offload policies, QAT, merged-LoRA sync/export, fp16
scaling, ulysses, forward-only engines) are refused by :func:`blocker`, and those runs keep FSDP2.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager

import torch
import torch.nn as nn

MARKER = "[flash-verl] world-size-1 engine runs without FSDP2"


def _contents(config, key):
    if config is None:
        return None
    value = config.get(key) if hasattr(config, "get") else getattr(config, key, None)
    return list(value) if value is not None else None


def blocker(
    *,
    enabled: bool,
    world_size: int,
    strategy: str,
    forward_only: bool,
    is_lora: bool,
    ulysses_size: int,
    offload: bool,
    activation_offload: bool,
    qat: bool,
    merge_lora: bool,
    checkpoint_config,
    param_dtype: torch.dtype,
) -> str | None:
    """why this engine must keep FSDP2, or None when the unwrapped path is exact."""
    reasons = [
        (not enabled, "disabled by runtime option"),
        (world_size != 1, f"world size {world_size}"),
        (strategy != "fsdp2", f"strategy {strategy}"),
        (forward_only, "forward-only engine"),
        (not is_lora, "full-parameter training"),
        (ulysses_size != 1, "ulysses sequence parallel"),
        (offload, "parameter/optimizer offload"),
        (activation_offload, "activation offload"),
        (qat, "QAT"),
        (merge_lora, "merged-LoRA weight sync"),
        ("hf_model" in (_contents(checkpoint_config, "save_contents") or []), "hf_model export"),
        (param_dtype != torch.bfloat16, f"param dtype {param_dtype}"),
    ]
    found = [reason for hit, reason in reasons if hit]
    return ", ".join(found) if found else None


def lora_linear_weights(module: nn.Module) -> set[int]:
    """ids of the LoRA A/B ``nn.Linear`` weights, the only fp32 parameters autocast casts exactly."""
    from peft.tuners.lora import LoraLayer
    from peft.tuners.lora import layer as lora_layer

    param_wrapper = getattr(lora_layer, "ParamWrapper", ())
    allowed: set[int] = set()
    for layer in module.modules():
        if not isinstance(layer, LoraLayer) or isinstance(layer, param_wrapper):
            continue
        for container in (layer.lora_A, layer.lora_B):
            for linear in container.values():
                if type(linear) is nn.Linear and linear.bias is None:
                    allowed.add(id(linear.weight))
    return allowed


def dtype_blocker(module: nn.Module, param_dtype: torch.dtype) -> str | None:
    """parameters FSDP2 would compute in a different dtype than the plain module would."""
    allowed = lora_linear_weights(module)
    for name, parameter in module.named_parameters():
        if parameter.dtype == param_dtype:
            continue
        if (
            parameter.requires_grad
            and parameter.dtype == torch.float32
            and id(parameter) in allowed
        ):
            continue
        return f"parameter {name} is {parameter.dtype}, not {param_dtype}"
    return None


def wrap_targets(module: nn.Module, wrap_policy) -> list[nn.Module]:
    """the modules verl's ``apply_fsdp2`` calls ``fully_shard`` on, root last."""
    from verl.utils.fsdp_utils import _select_fsdp2_wrap_targets

    names = (wrap_policy or {}).get(
        "transformer_layer_cls_to_wrap", getattr(module, "_no_split_modules", None)
    )
    if isinstance(names, str):
        names = [names]
    names = list(names) if names is not None else []
    if not names or names[0] is None:
        raise RuntimeError("no transformer layer classes to mirror FSDP2 wrapping")
    return [*_select_fsdp2_wrap_targets(module, names), module]


def install_input_casts(modules, dtype: torch.dtype) -> list:
    """FSDP2's ``cast_forward_inputs`` on each module it would have wrapped."""
    from torch.distributed.fsdp._fully_shard._fsdp_common import _cast_fp_tensor
    from torch.distributed.utils import _apply_to_tensors

    changed = {"logged": False}

    def cast(tensor):
        out = _cast_fp_tensor(dtype, tensor)
        if out is not tensor and not changed["logged"]:
            changed["logged"] = True
            print(
                f"[flash-verl] world-1 input cast engaged ({tensor.dtype} -> {dtype})", flush=True
            )
        return out

    def hook(_module, args, kwargs):
        return _apply_to_tensors(cast, args), _apply_to_tensors(cast, kwargs)

    return [
        module.register_forward_pre_hook(hook, with_kwargs=True, prepend=True) for module in modules
    ]


class GradAccumulator:
    """FSDP2's deferred-sync gradient accumulation for parameters not stored in reduce_dtype."""

    def __init__(self, parameters, reduce_dtype: torch.dtype | None):
        self.reduce_dtype = reduce_dtype
        self.parameters = [
            p
            for p in parameters
            if p.requires_grad and reduce_dtype is not None and p.dtype != reduce_dtype
        ]
        self.deferred = False
        self.sums: dict[nn.Parameter, torch.Tensor] = {}
        self.held: dict[nn.Parameter, torch.Tensor] = {}
        self.handles = [p.register_post_accumulate_grad_hook(self._hook) for p in self.parameters]

    def _hook(self, parameter):
        if not self.deferred or parameter.grad is None:
            return
        grad = parameter.grad
        parameter.grad = None
        total = self.sums.get(parameter)
        if total is None:
            self.sums[parameter] = grad.to(self.reduce_dtype)
        else:
            total += grad

    @contextmanager
    def no_sync(self):
        # a gradient already reduced (held by FSDP2 as the sharded grad) is kept apart from the
        # unsharded accumulation, then receives the reduced sum in its own dtype.
        for parameter in self.parameters:
            if parameter.grad is not None and parameter not in self.held:
                self.held[parameter] = parameter.grad
                parameter.grad = None
        self.deferred = True
        try:
            yield
        finally:
            self.deferred = False

    @torch.no_grad()
    def sync(self):
        """the last micro-batch's reduce: fp32 sum -> parameter dtype -> add into held grads."""
        for parameter in self.parameters:
            total = self.sums.pop(parameter, None)
            held = self.held.pop(parameter, None)
            grad = parameter.grad
            if total is not None:
                if grad is not None:
                    total += grad
                grad = total.to(parameter.dtype)
            if held is not None:
                grad = held if grad is None else held.add_(grad)
            parameter.grad = grad

    def clear(self):
        self.sums.clear()
        self.held.clear()
        self.deferred = False


def _shard(mesh, value):
    from torch.distributed.tensor import DTensor, Shard

    if isinstance(value, DTensor) or not isinstance(value, torch.Tensor):
        return value
    return DTensor.from_local(value, mesh, [Shard(0)], run_check=False)


def _local(value):
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        if value.device_mesh.size() != 1:
            raise RuntimeError("a multi-rank FSDP checkpoint cannot load into a world-1 engine")
        return value.to_local()
    return value


def _moment_keys(optimizer) -> dict[int, set[str]]:
    """per param index, the optimizer state keys shaped like the parameter (FSDP2 DTensors)."""
    keys: dict[int, set[str]] = {}
    index = 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            keys[index] = {
                key
                for key, value in state.items()
                if isinstance(value, torch.Tensor)
                and value.dim() > 0
                and value.shape == parameter.shape
            }
            index += 1
    return keys


@contextmanager
def dtensor_save_hooks(module: nn.Module, optimizer, mesh):
    """state dicts taken inside are in FSDP2's world-1 format: params/moments as Shard(0) DTensors."""
    parameter_names = {name for name, _ in module.named_parameters(remove_duplicate=False)}

    def model_hook(_module, state, prefix, _metadata):
        for key in list(state):
            if key[len(prefix) :] in parameter_names:
                state[key] = _shard(mesh, state[key])

    handles = [module.register_state_dict_post_hook(model_hook)]
    if optimizer is not None:
        moments = _moment_keys(optimizer)

        def optimizer_hook(_optimizer, state_dict):
            # Keep the origin outside param_groups, so older PyTorch loaders ignore it.
            # A stock destination must not inherit a plain worker's optimizer kernel flags.
            state_dict["flash_world1"] = True
            # torch packs the LIVE per-parameter state dicts into state_dict["state"]: rewriting
            # them in place would leave the running optimizer holding DTensor moments after a
            # mid-run save. rewrite private copies.
            for index, live in list(state_dict["state"].items()):
                entries = state_dict["state"][index] = dict(live)
                for key in moments.get(index, ()):
                    if key in entries:
                        entries[key] = _shard(mesh, entries[key])
                step = entries.get("step")
                if isinstance(step, torch.Tensor) and step.dim() == 0 and not step.is_cpu:
                    # fused AdamW keeps its step count on the gpu; FSDP2's non-fused AdamW keeps it
                    # on the cpu. write the cpu form; torch moves it to the device on fused load.
                    entries["step"] = torch.tensor(step.item(), dtype=step.dtype)
            return state_dict

        handles.append(optimizer.register_state_dict_post_hook(optimizer_hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def adamw_load_policy(optimizer, *, unwrapped=True):
    """Keep the destination's AdamW kernels, not the saving worker's execution policy."""
    if type(optimizer) is not torch.optim.AdamW:
        yield
        return

    def restore_policy(opt, state_dict):
        source_unwrapped = state_dict.pop("flash_world1", False)
        if not unwrapped and source_unwrapped is not True:
            return  # stock-to-stock resumes retain native PyTorch behavior
        # Torch uses the incoming fused flag to place the step tensor, so a post-hook is too late.
        # Copy only group mappings; checkpoint LR, parameter IDs and moments stay authoritative.
        groups = state_dict["param_groups"]
        if len(groups) != len(opt.param_groups):
            return  # let torch report its native group-count error
        state_dict["param_groups"] = [
            dict(saved, fused=live["fused"], foreach=live["foreach"])
            for saved, live in zip(groups, opt.param_groups, strict=True)
        ]

    handle = optimizer.register_load_state_dict_pre_hook(restore_policy)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def local_load_hooks(module: nn.Module, optimizer):
    """loads inside accept FSDP2 world-1 DTensor checkpoints into the plain module."""

    def model_hook(_module, state, *unused):
        for key, value in list(state.items()):
            state[key] = _local(value)

    handles = [module.register_load_state_dict_pre_hook(model_hook)]
    if optimizer is not None:

        def optimizer_hook(_optimizer, state_dict):
            for entries in state_dict.get("state", {}).values():
                for key, value in list(entries.items()):
                    entries[key] = _local(value)
            return state_dict

        handles.append(optimizer.register_load_state_dict_pre_hook(optimizer_hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def finalize_before_retention(manager):
    """Finish the on-disk format before verl registers the new save and prunes the last one."""
    register = manager.register_checkpoint
    previous = vars(manager).get("register_checkpoint")

    def finalize(new_path, max_ckpt_to_keep):
        stamp_fsdp2(new_path)
        return register(new_path, max_ckpt_to_keep)

    manager.register_checkpoint = finalize
    try:
        yield
    finally:
        if previous is None:
            del manager.register_checkpoint
        else:
            manager.register_checkpoint = previous


def stamp_fsdp2(local_path: str) -> None:
    """record the FSDP2 world-1 format the shards were written in (verl stamps the wrapper: 0)."""
    path = os.path.join(local_path, "fsdp_config.json")
    with open(path) as file:
        stamp = json.load(file)
    if stamp.get("world_size") != 1:
        raise RuntimeError("world-1 checkpoint stamped with a different world size")
    stamp["FSDP_version"] = 2
    temporary = path + ".tmp"
    with open(temporary, "w") as file:
        json.dump(stamp, file, indent=4)
    os.replace(temporary, path)


def owned_tensors(items):
    """private CPU copies of live adapter views, as FSDP2's ``full_tensor().detach().cpu()``."""
    return [(name, value.detach().to("cpu", copy=True)) for name, value in items]
