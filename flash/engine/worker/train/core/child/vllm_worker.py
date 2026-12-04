"""Explicit vLLM worker startup for image-baked kernels."""

from vllm.v1.worker.gpu_worker import Worker

from flash.engine.worker.runtime.phases import training_phase
from flash.engine.worker.train.core.child.flashinfer_cache import activate_current


class FlashGPUWorker(Worker):
    def init_device(self):
        result = super().init_device()
        activate_current()
        return result

    @training_phase("model_initialization")
    def load_model(self, *args, **kwargs):
        return super().load_model(*args, **kwargs)

    @training_phase("vllm_memory_profile")
    def determine_available_memory(self, *args, **kwargs):
        # vLLM's profile run is the first forward, so torch.compile (or its cache load) lands here.
        return super().determine_available_memory(*args, **kwargs)

    @training_phase("kv_cache_init")
    def initialize_from_config(self, *args, **kwargs):
        return super().initialize_from_config(*args, **kwargs)

    @training_phase("compilation_and_warmup")
    def compile_or_warm_up_model(self):
        time_graph_capture(getattr(self, "model_runner", None))
        return super().compile_or_warm_up_model()


def time_graph_capture(runner):
    """Time cuda-graph capture inside compilation_and_warmup. Never raises."""
    capture = getattr(runner, "capture_model", None)
    if capture is None or getattr(capture, "_flash_timed", False):
        return

    def timed(*args, **kwargs):
        with training_phase("cuda_graph_capture"):
            return capture(*args, **kwargs)

    timed._flash_timed = True
    try:
        runner.capture_model = timed
    except Exception:
        return
