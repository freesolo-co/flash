"""explicit FSDP engine selected by the model configuration in every training rank."""

import copy
from contextlib import contextmanager, nullcontext
from dataclasses import is_dataclass, replace

from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

from flash.engine.worker.runtime.phases import training_phase
from flash.engine.worker.train.core.child.model import (
    configure_gdn,
    install_vision_input_grads,
    resolve_text_lora_target_modules,
)
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.core.child.startup import initialize_process


@EngineRegistry.register(model_type="language_model", backend=["flash_fsdp", "flash_fsdp2"])
class FlashFSDPEngine(FSDPEngineWithLMHead):
    def __init__(self, *args, **kwargs):
        initialize_process()
        kwargs["engine_config"] = kwargs["engine_config"].native_config()
        super().__init__(*args, **kwargs)
        self.runtime = RuntimeOptions.decode(self.model_config.runtime_options)

    @training_phase("model_initialization")
    def _build_module(self):
        from flash.engine.worker.train.core.child.flashinfer_cache import activate_current

        activate_current()
        module = super()._build_module()
        options = self.runtime
        if options.reentrant_checkpointing:
            module.enable_input_require_grads()
            module.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": True}
            )
            if options.multimodal:
                install_vision_input_grads(module)
        if options.gdn_model_type:
            configure_gdn(module, options.gdn_model_type)
        if options.chalk_kernels:
            from flash.engine.worker.train.core.child.kernels import install_chalk

            install_chalk(module)
        return module

    def _build_lora_module(self, module):
        prefix = self.runtime.lora_language_prefix
        targets = None
        engine = self
        if prefix and self.model_config.lora_adapter_path is None:
            if (
                self.model_config.target_modules != "all-linear"
                or self.model_config.exclude_modules is not None
            ):
                raise RuntimeError(
                    "exact language LoRA targeting requires all-linear and no exclusion regex"
                )
            if not is_dataclass(self.model_config):
                raise RuntimeError(
                    "exact language LoRA targeting requires Verl's dataclass model config"
                )
            targets = resolve_text_lora_target_modules(module, prefix)
            engine = copy.copy(self)
            engine.model_config = replace(self.model_config, target_modules=targets)
        result = super(FlashFSDPEngine, engine)._build_lora_module(module)
        if targets is not None and set(result.base_model.targeted_module_names) != set(targets):
            raise RuntimeError("PEFT did not attach the complete exact language LoRA target set")
        if self.runtime.kl_ref_adapter:
            from flash.engine.worker.train.core.child.reference import snapshot

            result = snapshot(result)
        return result

    def disable_adapter(self):
        if not self.runtime.kl_ref_adapter:
            return super().disable_adapter()
        from flash.engine.worker.train.core.child.reference import use_ref_adapter

        return use_ref_adapter(self.module)

    def _build_optimizer(self, module):
        from flash.engine.worker.train.core.child.world1 import fused_optimizer_config

        config = fused_optimizer_config(
            self.optimizer_config, unwrapped=getattr(self, "world1_grads", None) is not None
        )
        if config is None:
            return super()._build_optimizer(module)
        from verl.workers.config.optimizer import build_optimizer

        print("[flash-verl] fused AdamW on the unwrapped world-size-1 module", flush=True)
        return build_optimizer(module.parameters(), config)

    def _build_lr_scheduler(self, optimizer):
        if self.runtime.algorithm != "sft":
            return super()._build_lr_scheduler(optimizer)
        from flash.engine.worker.train.sft.child.schedule import linear_warmup_scheduler

        config = self.optimizer_config
        warmup = config.lr_warmup_steps
        if warmup <= 0:
            warmup = int(config.lr_warmup_steps_ratio * config.total_training_steps)
        return linear_warmup_scheduler(
            optimizer, num_warmup_steps=warmup, num_training_steps=config.total_training_steps
        )

    def _world1_blocker(self, module, param_dtype):
        import torch.distributed

        from flash.engine.worker.train.core.child import world1

        reason = world1.blocker(
            enabled=self.runtime.fsdp_world1_unwrapped,
            world_size=torch.distributed.get_world_size(),
            strategy=self.engine_config.strategy,
            forward_only=self.engine_config.forward_only,
            is_lora=self._is_lora,
            ulysses_size=self.ulysses_sequence_parallel_size,
            offload=bool(
                self._is_offload_param
                or self._is_offload_optimizer
                or self.engine_config.offload_policy
            ),
            activation_offload=bool(self.model_config.enable_activation_offload),
            qat=bool(self._qat_enabled),
            merge_lora=bool((self.model_config.lora or {}).get("merge", False)),
            checkpoint_config=self.checkpoint_config,
            param_dtype=param_dtype,
        )
        return reason or world1.dtype_blocker(module, param_dtype)

    def _build_fsdp_module(self, module):
        import torch
        from verl.utils.torch_dtypes import PrecisionType

        from flash.engine.worker.train.core.child import world1

        self.world1_grads = None
        policy = self.engine_config.mixed_precision
        param_dtype = PrecisionType.to_dtype((policy or {}).get("param_dtype", "bf16"))
        reduce_dtype = PrecisionType.to_dtype((policy or {}).get("reduce_dtype", "fp32"))
        reason = self._world1_blocker(module, param_dtype)
        if reason is not None:
            if self.runtime.fsdp_world1_unwrapped and not self.engine_config.forward_only:
                print(f"[flash-verl] keeping FSDP2 ({reason})", flush=True)
            return super()._build_fsdp_module(module)
        from verl.utils.device import get_device_id

        # what verl's FSDP2 branch leaves behind besides the wrapper (transformer_impl.py).
        self._autocast_dtype = param_dtype
        self.scaler = None
        self._uses_fsdp2_cpu_offload_policy = False
        module = module.to(get_device_id())
        world1.install_input_casts(
            world1.wrap_targets(module, self.engine_config.wrap_policy), param_dtype
        )
        self.world1_grads = world1.GradAccumulator(
            module.parameters(), None if reduce_dtype == param_dtype else reduce_dtype
        )
        assert torch.distributed.get_world_size() == 1
        print(world1.MARKER, flush=True)
        return module

    @contextmanager
    def _gradient_sync_context(self, *, is_last_micro_batch):
        accumulator = getattr(self, "world1_grads", None)
        if accumulator is None:
            with super()._gradient_sync_context(is_last_micro_batch=is_last_micro_batch):
                yield
            return
        defer = getattr(self.engine_config, "use_no_sync_for_gradient_accumulation", True)
        if is_last_micro_batch or not defer:
            yield
            accumulator.sync()
        else:
            with accumulator.no_sync():
                yield

    def optimizer_zero_grad(self):
        super().optimizer_zero_grad()
        if getattr(self, "world1_grads", None) is not None:
            self.world1_grads.clear()

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        params, peft_config = super().get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=base_sync_done, **kwargs
        )
        if (
            getattr(self, "world1_grads", None) is not None
            and peft_config is not None
            and base_sync_done
        ):
            from flash.engine.worker.train.core.child.world1 import owned_tensors

            params = owned_tensors(params)
        return params, peft_config

    @training_phase("checkpoint_capture")
    def save_checkpoint(self, local_path, *args, **kwargs):
        from flash.engine.worker.train.core.child.compact_checkpoint import saving

        if self.runtime.chalk_kernels:
            from flash.engine.worker.train.core.child.kernels import report_fallbacks

            report_fallbacks()
        unwrapped = getattr(self, "world1_grads", None) is not None
        if unwrapped:
            from flash.engine.worker.train.core.child import world1

            native = world1.dtensor_save_hooks(self.module, self.optimizer, self.device_mesh)
        else:
            native = nullcontext()
        with native, saving(self.checkpoint_manager, local_path, unwrapped=unwrapped):
            result = super().save_checkpoint(local_path, *args, **kwargs)
        if unwrapped and self.checkpoint_manager.rank == 0:
            world1.stamp_fsdp2(local_path)
        return result

    def load_checkpoint(self, local_path, *args, **kwargs):
        from flash.engine.worker.train.core.child.compact_checkpoint import loading

        unwrapped = getattr(self, "world1_grads", None) is not None
        if unwrapped:
            from flash.engine.worker.train.core.child.world1 import local_load_hooks

            native = local_load_hooks(self.module, self.optimizer)
        else:
            native = nullcontext()
        with native, loading(self.checkpoint_manager, local_path, unwrapped=unwrapped):
            return super().load_checkpoint(local_path, *args, **kwargs)
