"""engine construction, generation, streaming, accounting, images, and death handling."""

from __future__ import annotations

import asyncio
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from transformers.utils import chat_template_utils  # noqa: F401 -- preload before runtime stubs

from flash.core.catalog import MODELS
from flash.serve.request.tool_calls import qualified_tool_parser
from flash.serve.runtime import (
    AdapterSpec,
    EngineConfig,
    EngineDeadError,
    GenerationRequest,
    PromptError,
    RuntimeConfigurationError,
    RuntimeNotReadyError,
    StaleIncarnationError,
    StreamChoiceFinished,
    StreamDelta,
    StreamFinished,
    StreamReady,
    VllmLoraRuntime,
)
from flash.serve.runtime import engine as engine_module

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]
MODEL_REVISION = "a" * 40
TOKENIZER_REVISION = "b" * 40


class _Tokenizer:
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self) -> None:
        self.pad_token = None
        self.pad_token_id = None
        self.eos_token = "<eos>"
        self.eos_token_id = 9
        self.unk_token_id = None
        self.template_calls: list[dict[str, Any]] = []
        self.template_messages: list[Any] = []

    @classmethod
    def from_pretrained(cls, model: str, **kwargs: Any):
        cls.calls.append((model, kwargs))
        return cls()

    def apply_chat_template(self, messages, **kwargs: Any):
        self.template_messages.append(messages)
        self.template_calls.append(kwargs)
        return [10, 11, 12]

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 8

    def encode(self, _prompt: str, **_kwargs: Any):
        return [20, 21]


class _Processor:
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()
        self.template_calls: list[tuple[Any, dict[str, Any]]] = []

    @classmethod
    def from_pretrained(cls, model: str, **kwargs: Any):
        cls.calls.append((model, kwargs))
        return cls()

    def apply_chat_template(self, messages: Any, **kwargs: Any):
        self.template_calls.append((messages, kwargs))
        return "rendered image prompt"


@dataclass
class _AsyncEngineArgs:
    model: str = ""
    revision: str | None = None
    tokenizer: str = ""
    tokenizer_revision: str | None = None
    trust_remote_code: bool = False
    enable_lora: bool = False
    max_loras: int = 0
    max_lora_rank: int = 0
    max_cpu_loras: int = 0
    reasoning_parser: str | None = None
    limit_mm_per_prompt: dict[str, int] | None = None
    mm_processor_cache_gb: int | None = None
    enable_tower_connector_lora: bool | None = None
    dtype: str | None = None
    quantization: str | None = None
    kv_cache_dtype: str | None = None
    max_model_len: int | None = None
    scheduler_cls: str | None = None
    gdn_prefill_backend: str | None = None
    additional_config: Any = None
    nested: Any = None


class _LoRARequest:
    def __init__(self, name: str, lora_int_id: int, path: str) -> None:
        self.lora_name = name
        self.lora_int_id = lora_int_id
        self.lora_path = path


class _Logprob:
    def __init__(self, value: float, token: str) -> None:
        self.logprob = value
        self.decoded_token = token


class _SamplingParams:
    created: ClassVar[int] = 0

    def __init__(self, **kwargs: Any) -> None:
        type(self).created += 1
        self.kwargs = kwargs


class _StructuredOutputsParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _RequestOutputKind:
    FINAL_ONLY = "final-only"
    DELTA = "delta"


class _Engine:
    latest: _Engine | None = None
    args: _AsyncEngineArgs | None = None

    def __init__(self) -> None:
        self.errored = False
        self.responses: list[Any] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.added: list[_LoRARequest] = []
        self.pinned: list[int] = []
        self.removed: list[int] = []
        self.shutdown_called = False
        self.seen_images: list[Any] = []
        type(self).latest = self

    @classmethod
    def from_engine_args(cls, args: _AsyncEngineArgs):
        cls.args = args
        return cls()

    async def add_lora(self, request: _LoRARequest) -> None:
        self.added.append(request)

    async def pin_lora(self, int_id: int) -> None:
        self.pinned.append(int_id)

    async def remove_lora(self, int_id: int) -> None:
        self.removed.append(int_id)

    async def shutdown(self) -> None:
        self.shutdown_called = True

    async def generate(
        self,
        prompt: dict[str, Any],
        sampling: _SamplingParams,
        request_id: str,
        *,
        lora_request: _LoRARequest | None,
        reasoning_ended: bool | None,
        reasoning_parser_kwargs: dict[str, Any] | None,
    ):
        self.generate_calls.append(
            {
                "prompt": prompt,
                "sampling": sampling,
                "request_id": request_id,
                "lora_request": lora_request,
                "reasoning_ended": reasoning_ended,
                "reasoning_parser_kwargs": reasoning_parser_kwargs,
            }
        )
        image = (prompt.get("multi_modal_data") or {}).get("image")
        if image is not None:
            self.seen_images.append(image)
        scenario = self.responses.pop(0)
        if isinstance(scenario, BaseException):
            raise scenario
        for output in scenario:
            yield output


@pytest.fixture(autouse=True)
def _no_hub_credential(monkeypatch):
    """pin the loader to the credentialless case unless a test says otherwise.

    whether the loader may reach the hub depends on a real ambient token, so without this the
    result would differ between a developer machine with HF_TOKEN exported and CI without one.
    the packaged serving container is credentialless, so that is the default here; the test that
    owns the credentialed path overrides this.
    """

    monkeypatch.setattr(engine_module, "_has_hub_credential", lambda _token: False)


@pytest.fixture(autouse=True)
def _fake_modules(monkeypatch):
    from flash.serve.runtime import hub

    monkeypatch.setattr(
        hub, "engine_tokenizer_path", lambda config: config.effective_tokenizer_model
    )
    _Tokenizer.calls = []
    _Processor.calls = []
    _SamplingParams.created = 0
    _Engine.latest = None
    _Engine.args = None

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = _Tokenizer
    transformers.AutoProcessor = _Processor

    vllm = types.ModuleType("vllm")
    vllm.AsyncEngineArgs = _AsyncEngineArgs
    vllm.AsyncLLMEngine = _Engine
    vllm.SamplingParams = _SamplingParams

    sampling = types.ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = _RequestOutputKind
    sampling.StructuredOutputsParams = _StructuredOutputsParams

    lora = types.ModuleType("vllm.lora")
    lora_request = types.ModuleType("vllm.lora.request")
    lora_request.LoRARequest = _LoRARequest

    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", lora_request)


@pytest.fixture
def adapter_dir(tmp_path: Path) -> Path:
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    return path


def _output(
    text: str,
    token_ids: list[int],
    *,
    prompt_tokens: int = 3,
    cached_tokens: Any = 0,
    finish_reason: str | None = "stop",
    index: int = 0,
    logprobs: Any = None,
):
    return SimpleNamespace(
        outputs=[
            SimpleNamespace(
                index=index,
                text=text,
                token_ids=token_ids,
                finish_reason=finish_reason,
                logprobs=logprobs,
            )
        ],
        prompt_token_ids=list(range(prompt_tokens)),
        num_cached_tokens=cached_tokens,
    )


def test_exact_engine_args_and_processor_construction() -> None:
    runtime = VllmLoraRuntime(
        EngineConfig(
            model="logical/model",
            served_model="served/model",
            tokenizer_model="tokenizer/model",
            hf_token="secret",
            model_revision=MODEL_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
            trust_remote_code=True,
            max_loras=6,
            max_lora_rank=128,
            max_cpu_loras=12,
            image_limit=4,
            mm_processor_cache_gb=1.5,
            enable_tower_connector_lora=True,
            reasoning_parser="qwen3",
            engine_args={
                "dtype": "bfloat16",
                "quantization": None,
                "kv_cache_dtype": "fp8",
                "max_model_len": 32768,
            },
        )
    )
    asyncio.run(runtime.start())

    assert _Engine.args == _AsyncEngineArgs(
        model="served/model",
        revision=MODEL_REVISION,
        tokenizer="tokenizer/model",
        tokenizer_revision=TOKENIZER_REVISION,
        trust_remote_code=True,
        enable_lora=True,
        max_loras=6,
        max_lora_rank=128,
        max_cpu_loras=12,
        reasoning_parser="qwen3",
        limit_mm_per_prompt={"image": 4},
        mm_processor_cache_gb=1.5,
        enable_tower_connector_lora=True,
        dtype="bfloat16",
        quantization=None,
        kv_cache_dtype="fp8",
        max_model_len=32768,
        gdn_prefill_backend="triton",
    )
    assert _Processor.calls == [
        (
            "tokenizer/model",
            {
                "token": "secret",
                "trust_remote_code": True,
                "local_files_only": True,
                "revision": TOKENIZER_REVISION,
            },
        )
    ]
    assert _Tokenizer.calls == []
    assert runtime.health().served_model == "served/model"
    asyncio.run(runtime.close())


def test_text_tokenizer_receives_exact_revision() -> None:
    runtime = VllmLoraRuntime(
        EngineConfig(
            model="served/model",
            model_revision=MODEL_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
            tokenizer_kwargs={"use_fast": True},
        )
    )
    asyncio.run(runtime.start())

    assert _Tokenizer.calls == [
        (
            "served/model",
            {
                "token": None,
                "trust_remote_code": False,
                "local_files_only": True,
                "revision": TOKENIZER_REVISION,
                "use_fast": True,
            },
        )
    ]
    assert _Processor.calls == []
    assert _Engine.args is not None
    assert _Engine.args.revision == MODEL_REVISION
    assert _Engine.args.tokenizer_revision == TOKENIZER_REVISION
    asyncio.run(runtime.close())


@pytest.mark.parametrize(
    ("image_limit", "recorder", "other"),
    [
        (None, _Tokenizer, _Processor),
        (4, _Processor, _Tokenizer),
    ],
    ids=["text", "multimodal"],
)
def test_a_credentialless_loader_never_reaches_the_network(
    image_limit: int | None, recorder: Any, other: Any
) -> None:
    """without a credential both loaders must resolve from the hydrated cache alone.

    the served base model is private and the artifact token is deleted at the end of bootstrap,
    so every later start of the packaged container is credentialless. transformers enumerates
    the repo's additional_chat_templates/ over the network unless told otherwise, and a 401
    there surfaces as RepositoryNotFoundError, which it deliberately re-raises instead of
    falling back to the cache. so a populated cache is not enough on its own.

    setting HF_HUB_OFFLINE cannot substitute for this: huggingface_hub binds that constant when
    it is imported, and hydration imports it earlier in the same process, so a later env write
    is silently inert.
    """

    runtime = VllmLoraRuntime(
        EngineConfig(
            model="served/model",
            model_revision=MODEL_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
            image_limit=image_limit,
        )
    )
    asyncio.run(runtime.start())

    assert other.calls == []
    assert len(recorder.calls) == 1
    assert recorder.calls[0][1]["local_files_only"] is True
    asyncio.run(runtime.close())


@pytest.mark.parametrize(
    ("image_limit", "recorder"),
    [(None, _Tokenizer), (4, _Processor)],
    ids=["text", "multimodal"],
)
def test_a_credentialed_loader_may_still_populate_a_cold_cache(
    monkeypatch, image_limit: int | None, recorder: Any
) -> None:
    """with a credential the loader must stay allowed to download.

    the packaged app deployed by `flash serve deploy` is the other consumer of this runtime. it
    starts against an empty volume and fetches the base model with HF_TOKEN, so forcing local-only
    unconditionally would make its very first start fail closed instead of populating the cache.
    """

    monkeypatch.setattr(engine_module, "_has_hub_credential", lambda _token: True)
    runtime = VllmLoraRuntime(
        EngineConfig(
            model="served/model",
            model_revision=MODEL_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
            image_limit=image_limit,
        )
    )
    asyncio.run(runtime.start())

    assert len(recorder.calls) == 1
    assert recorder.calls[0][1]["local_files_only"] is False
    asyncio.run(runtime.close())


def test_an_ambient_token_counts_as_a_hub_credential(monkeypatch) -> None:
    """the generated app authenticates through the environment, not through EngineConfig.

    it passes no hf_token and relies on HF_TOKEN being present, so a check that only read
    config.hf_token would report "no credential" for a container that can in fact download.
    huggingface_hub is asked directly because its own order also covers HUGGING_FACE_HUB_TOKEN,
    the cached login file, and OIDC exchange.
    """

    # the autouse fixture replaces this function for every other test; undo that here so the
    # real implementation is the thing under test rather than the stub standing in for it.
    monkeypatch.undo()
    from flash.serve.runtime.engine import _has_hub_credential

    assert _has_hub_credential("explicit-token") is True

    hub = types.ModuleType("huggingface_hub")
    hub.get_token = lambda: "ambient-token"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert _has_hub_credential(None) is True

    hub.get_token = lambda: None
    assert _has_hub_credential(None) is False

    def _explode() -> str:
        raise RuntimeError("hub unavailable")

    hub.get_token = _explode
    assert _has_hub_credential(None) is False


def test_runtime_mappings_thaw_to_detached_shape_preserving_builtin_containers() -> None:
    nested = {
        "mapping": {"value": 1},
        "list": [2],
        "tuple": (3,),
        "set": {4},
        "frozenset": frozenset({5}),
    }
    text_runtime = VllmLoraRuntime(
        EngineConfig(
            model="model",
            engine_args={"nested": nested},
            tokenizer_kwargs={"nested": nested},
        )
    )
    asyncio.run(text_runtime.start())

    assert _Engine.args is not None
    engine_nested = _Engine.args.nested
    tokenizer_nested = _Tokenizer.calls[0][1]["nested"]
    for thawed in (engine_nested, tokenizer_nested):
        assert type(thawed) is dict
        assert type(thawed["mapping"]) is dict
        assert type(thawed["list"]) is list
        assert type(thawed["tuple"]) is tuple
        assert type(thawed["set"]) is set
        assert type(thawed["frozenset"]) is frozenset
    engine_nested["mapping"]["value"] = 10
    engine_nested["list"].append(20)
    assert text_runtime.config.engine_args["nested"]["mapping"]["value"] == 1
    assert tuple(text_runtime.config.engine_args["nested"]["list"]) == (2,)
    asyncio.run(text_runtime.close())

    image_runtime = VllmLoraRuntime(
        EngineConfig(
            model="model",
            image_limit=1,
            processor_kwargs={"nested": nested},
        )
    )
    asyncio.run(image_runtime.start())
    processor_nested = _Processor.calls[0][1]["nested"]
    assert type(processor_nested) is dict
    assert type(processor_nested["list"]) is list
    assert type(processor_nested["tuple"]) is tuple
    assert type(processor_nested["set"]) is set
    assert type(processor_nested["frozenset"]) is frozenset
    processor_nested["set"].add(40)
    assert image_runtime.config.processor_kwargs["nested"]["set"] == frozenset({4})
    asyncio.run(image_runtime.close())


def test_nonstream_generation_binds_thinking_structured_outputs_and_accounting(
    adapter_dir: Path,
) -> None:
    runtime = VllmLoraRuntime(
        EngineConfig(model="model", reasoning_parser="qwen3", prompt_cache_size=4)
    )
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    spec = AdapterSpec(
        adapter_id="adapter",
        path=str(adapter_dir),
        incarnation="incarnation-1",
        thinking=False,
        structured_outputs=SCHEMA,
    )
    asyncio.run(runtime.register_adapter(spec))
    engine.responses.extend(
        [
            [_output('{"answer":"yes"}', [7, 8], prompt_tokens=5, cached_tokens=2)],
            [_output("again", [9], prompt_tokens=5, cached_tokens=None)],
        ]
    )
    request = GenerationRequest(
        adapter_id="adapter",
        expected_incarnation="incarnation-1",
        messages=[{"role": "user", "content": "answer"}],
        chat_template_kwargs={"enable_thinking": True, "return_tensors": "pt"},
    )

    result = asyncio.run(runtime.generate(request))
    second = asyncio.run(runtime.generate(request))

    assert result.text == '{"answer":"yes"}'
    assert result.prompt_tokens == 5
    assert result.completion_tokens == 2
    assert result.cached_tokens == 2
    assert result.cached_tokens_reported is True
    assert result.thinking is False
    assert result.incarnation == "incarnation-1"
    assert second.cached_tokens == 0
    assert second.cached_tokens_reported is False
    tokenizer = runtime._tokenizer
    assert tokenizer.template_calls == [
        {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": False,
            "enable_thinking": False,
        }
    ]
    call = engine.generate_calls[0]
    assert call["sampling"].kwargs["output_kind"] == "final-only"
    assert call["sampling"].kwargs["structured_outputs"].kwargs == {"json": SCHEMA}
    assert call["reasoning_ended"] is True
    assert call["reasoning_parser_kwargs"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert call["lora_request"] is engine.added[0]
    assert runtime.health().prompt_cache_entries == 1
    asyncio.run(runtime.close())


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_effective_structured_default_rejects_automatic_tools_after_adapter_resolution(
    adapter_dir: Path,
    streaming: bool,
) -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    asyncio.run(
        runtime.register_adapter(
            AdapterSpec(
                adapter_id="adapter",
                path=str(adapter_dir),
                incarnation="incarnation-1",
                structured_outputs=SCHEMA,
            )
        )
    )

    def invoke(expected_incarnation: str, structured_outputs=None) -> None:
        request = GenerationRequest(
            adapter_id="adapter",
            expected_incarnation=expected_incarnation,
            messages=[{"role": "user", "content": "weather"}],
            structured_outputs=structured_outputs,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True,
        )
        if streaming:

            async def first_event() -> None:
                await anext(runtime.stream(request))

            asyncio.run(first_event())
        else:
            asyncio.run(runtime.generate(request))

    with pytest.raises(StaleIncarnationError):
        invoke("stale-incarnation")
    with pytest.raises(
        PromptError,
        match="tools cannot be combined with logprobs or structured outputs",
    ):
        invoke("incarnation-1")
    assert _SamplingParams.created == 0
    assert engine.generate_calls == []
    assert runtime._tokenizer.template_calls == []

    engine.responses.append([_output("plain text", [1])])
    invoke("incarnation-1", {})
    assert _SamplingParams.created == 1
    assert len(engine.generate_calls) == 1
    asyncio.run(runtime.close())


def test_inactive_tools_allow_unqualified_thinking_generation(adapter_dir: Path) -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    asyncio.run(
        runtime.register_adapter(
            AdapterSpec(
                adapter_id="adapter",
                path=str(adapter_dir),
                incarnation="incarnation-1",
                thinking=True,
            )
        )
    )
    engine.responses.append([_output("plain text", [1])])

    result = asyncio.run(
        runtime.generate(
            GenerationRequest(
                adapter_id="adapter",
                expected_incarnation="incarnation-1",
                messages=[{"role": "user", "content": "weather"}],
                tools=TOOLS,
                tool_choice="none",
                parallel_tool_calls=True,
            )
        )
    )

    assert result.thinking is True
    assert "tools" not in runtime._tokenizer.template_calls[0]
    asyncio.run(runtime.close())


def test_inactive_tools_allow_effective_structured_default_and_logprobs(
    adapter_dir: Path,
) -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    asyncio.run(
        runtime.register_adapter(
            AdapterSpec(
                adapter_id="adapter",
                path=str(adapter_dir),
                incarnation="incarnation-1",
                structured_outputs=SCHEMA,
            )
        )
    )
    candidates = {1: _Logprob(-0.1, "a")}
    engine.responses.append([_output("a", [1], logprobs=[candidates])])

    asyncio.run(
        runtime.generate(
            GenerationRequest(
                adapter_id="adapter",
                expected_incarnation="incarnation-1",
                messages=[{"role": "user", "content": "weather"}],
                tools=TOOLS,
                tool_choice="none",
                parallel_tool_calls=True,
                logprobs=True,
                top_logprobs=1,
            )
        )
    )

    sampling = engine.generate_calls[0]["sampling"].kwargs
    assert sampling["structured_outputs"].kwargs == {"json": SCHEMA}
    assert sampling["logprobs"] == 1
    assert "tools" not in runtime._tokenizer.template_calls[0]
    asyncio.run(runtime.close())


def test_adapterless_structured_generation_binds_default_thinking_false() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", reasoning_parser="qwen3"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output('{"answer":"yes"}', [1])])
    request = GenerationRequest(
        messages=[{"role": "user", "content": "answer"}],
        chat_template_kwargs={"enable_thinking": True},
        structured_outputs=SCHEMA,
    )

    result = asyncio.run(runtime.generate(request))

    assert result.thinking is False
    tokenizer = runtime._tokenizer
    assert tokenizer.template_calls[0]["enable_thinking"] is False
    call = engine.generate_calls[0]
    assert call["reasoning_ended"] is True
    assert call["reasoning_parser_kwargs"] == {"chat_template_kwargs": {"enable_thinking": False}}
    asyncio.run(runtime.close())


def test_packaged_engine_threads_top_logprobs_through_buffered_and_streaming() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    candidates = {2: _Logprob(-1.0, "b"), 1: _Logprob(-0.1, "a")}
    engine.responses.append([_output("a", [1], logprobs=[candidates])])

    result = asyncio.run(
        runtime.generate(GenerationRequest(prompt="hello", logprobs=True, top_logprobs=1))
    )
    assert result.choices[0].logprobs is not None
    assert [record["token"] for record in result.choices[0].logprobs[0]["top_logprobs"]] == ["a"]

    engine.responses.append([_output("a", [1], logprobs=[candidates])])

    async def collect():
        return [
            event
            async for event in runtime.stream(
                GenerationRequest(prompt="hello", logprobs=True, top_logprobs=0)
            )
        ]

    events = asyncio.run(collect())
    delta = next(event for event in events if isinstance(event, StreamDelta))
    assert delta.logprobs is not None
    assert delta.logprobs[0]["top_logprobs"] == []
    asyncio.run(runtime.close())


def test_stream_trusts_pinned_delta_output_and_counts_chunks() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    # no delta reports a cache count, so the finished event must report cache state as unreported.
    engine.responses.append(
        [
            _output("he", [1], prompt_tokens=4, cached_tokens=None, finish_reason=None),
            _output("llo", [2, 3], prompt_tokens=4, cached_tokens=None, finish_reason=None),
            _output("!", [4], prompt_tokens=4, cached_tokens=None),
        ]
    )

    async def collect():
        return [event async for event in runtime.stream(GenerationRequest(prompt="hello"))]

    events = asyncio.run(collect())
    assert isinstance(events[0], StreamReady)
    assert [event.text for event in events if isinstance(event, StreamDelta)] == ["he", "llo", "!"]
    final = events[-1]
    assert isinstance(final, StreamFinished)
    assert final.text == "hello!"
    assert final.prompt_tokens == 4
    assert final.completion_tokens == 4
    assert final.cached_tokens == 0
    assert final.cached_tokens_reported is False
    assert engine.generate_calls[0]["sampling"].kwargs["output_kind"] == "delta"
    asyncio.run(runtime.close())


def test_stream_tool_parsers_isolate_interleaved_choices() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None

    def interleaved(index: int, text: str, token_id: int, finish_reason: str | None):
        return SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    index=index,
                    text=text,
                    token_ids=[token_id],
                    finish_reason=finish_reason,
                    logprobs=None,
                )
            ],
            prompt_token_ids=[1, 2, 3],
            num_cached_tokens=0,
        )

    engine.responses.append(
        [
            interleaved(1, "<tool_call><function=weather><parameter=city>To", 31, None),
            interleaved(0, "<tool_call><function=weather><parameter=city>Par", 30, None),
            interleaved(1, "kyo</parameter></function></tool_call>", 33, "stop"),
            interleaved(0, "is</parameter></function></tool_call>", 32, "stop"),
        ]
    )
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather"}],
        n=2,
        temperature=0.5,
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=True,
    )

    async def collect():
        return [event async for event in runtime.stream(request)]

    events = asyncio.run(collect())
    tool_deltas = [event for event in events if isinstance(event, StreamDelta) and event.tool_calls]
    final = events[-1]

    assert isinstance(final, StreamFinished)
    assert [(event.index, event.tool_calls[0].arguments) for event in tool_deltas] == [
        (1, '{"city":"Tokyo"}'),
        (0, '{"city":"Paris"}'),
    ]
    assert [choice.tool_calls[0].arguments for choice in final.choices] == [
        '{"city":"Paris"}',
        '{"city":"Tokyo"}',
    ]
    assert all("<tool_call>" not in event.text for event in events if hasattr(event, "text"))
    asyncio.run(runtime.close())


def test_stream_tool_choices_hide_raw_xml_in_terminals_and_final_choices() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(
        [
            _output(
                "I will check. <tool_call>\n<function=weather>\n",
                [1, 2],
                finish_reason=None,
            ),
            _output(
                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                [3, 4],
            ),
        ]
    )
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather"}],
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=True,
    )

    async def collect():
        return [event async for event in runtime.stream(request)]

    events = asyncio.run(collect())
    terminal = next(event for event in events if isinstance(event, StreamChoiceFinished))
    final = events[-1]
    assert isinstance(final, StreamFinished)
    assert terminal.text == "I will check. "
    assert terminal.token_ids == (1, 2, 3, 4)
    assert terminal.finish_reason == "tool_calls"
    assert final.choices[0].text == "I will check. "
    assert final.choices[0].token_ids == (1, 2, 3, 4)
    assert final.choices[0].tool_calls[0].name == "weather"
    assert final.choices[0].tool_calls[0].arguments == '{"city":"Paris"}'
    assert all("<tool_call>" not in event.text for event in events if hasattr(event, "text"))
    asyncio.run(runtime.close())


def _delta_without_prompt_metadata(text: str, token_ids: list[int], finish_reason: str | None):
    """a delta carrying no prompt or cache metadata, as vllm emits after the first one."""
    return SimpleNamespace(
        outputs=[
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=token_ids,
                finish_reason=finish_reason,
            ),
        ],
    )


def test_stream_accounting_reads_metadata_from_the_first_reporting_delta() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    # vllm reports prompt and cache metadata on the first delta only; later deltas omit it.
    engine.responses.append(
        [
            _output("he", [1], prompt_tokens=7, cached_tokens=5, finish_reason=None),
            _delta_without_prompt_metadata("llo", [2, 3], None),
            _delta_without_prompt_metadata("!", [4], "stop"),
        ]
    )

    async def collect():
        return [event async for event in runtime.stream(GenerationRequest(prompt="hello"))]

    events = asyncio.run(collect())
    final = events[-1]
    assert isinstance(final, StreamFinished)
    assert final.text == "hello!"
    assert final.finish_reason == "stop"
    assert final.prompt_tokens == 7
    assert final.cached_tokens == 5
    assert final.cached_tokens_reported is True
    assert final.completion_tokens == 4
    asyncio.run(runtime.close())


def test_stream_requires_some_delta_to_report_prompt_tokens() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(
        [
            _delta_without_prompt_metadata("he", [1], None),
            _delta_without_prompt_metadata("llo", [2], "stop"),
        ]
    )

    async def collect():
        return [event async for event in runtime.stream(GenerationRequest(prompt="hello"))]

    with pytest.raises(RuntimeNotReadyError, match="expanded prompt token count"):
        asyncio.run(collect())
    asyncio.run(runtime.close())


@pytest.mark.parametrize(
    ("model", "prompt", "expected_ids"),
    [
        ("model", {"prompt": "hello"}, None),
        ("Qwen/Qwen3.5-9B-Base", {"prompt": "hello"}, None),
        ("Qwen/Qwen3.5-9B-Base", {"messages": [{"role": "user", "content": "hi"}]}, [42]),
    ],
)
def test_stop_sequences_reach_sampling_params_in_both_paths(
    monkeypatch, model, prompt, expected_ids
):
    monkeypatch.setattr(_Tokenizer, "convert_tokens_to_ids", lambda self, token: 42, raising=False)
    monkeypatch.setattr(_Tokenizer, "unk_token_id", None, raising=False)
    runtime = VllmLoraRuntime(EngineConfig(model=model))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output("hi", [1])])
    asyncio.run(runtime.generate(GenerationRequest(**prompt, stop=["END", "STOP"])))
    assert engine.generate_calls[0]["sampling"].kwargs["stop"] == ["END", "STOP"]

    engine.responses.append([_output("hi", [1])])

    async def collect():
        return [event async for event in runtime.stream(GenerationRequest(**prompt, stop="DONE"))]

    asyncio.run(collect())
    assert engine.generate_calls[1]["sampling"].kwargs["stop"] == ["DONE"]

    # absent stop sequences must reach vllm as none, not as an empty list.
    engine.responses.append([_output("hi", [1])])
    asyncio.run(runtime.generate(GenerationRequest(**prompt)))
    assert engine.generate_calls[2]["sampling"].kwargs["stop"] is None
    for call in engine.generate_calls:
        assert call["sampling"].kwargs["stop_token_ids"] == expected_ids
    assert runtime._tokenizer.eos_token_id == 9
    asyncio.run(runtime.close())


def test_stream_preserves_repeated_prefix_delta_chunks() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(
        [
            _output("a", [1], prompt_tokens=2, finish_reason=None),
            _output("ab", [1, 2], prompt_tokens=2),
        ]
    )

    async def collect():
        return [event async for event in runtime.stream(GenerationRequest(prompt="hello"))]

    events = asyncio.run(collect())
    assert [event.text for event in events if isinstance(event, StreamDelta)] == ["a", "ab"]
    final = events[-1]
    assert isinstance(final, StreamFinished)
    assert final.text == "aab"
    assert final.completion_tokens == 3
    asyncio.run(runtime.close())


def test_stream_engine_error_occurs_before_ready_event() -> None:
    """a rejected request fails before `StreamReady`, as a caller error carrying vllm's message.

    `PromptError` rather than a bare `ValueError`: vllm rejects an over-length prompt with a plain
    `ValueError`, and an unclassified exception is answered 503 by the http layer -- telling the
    client to retry a request that cannot ever succeed.
    """

    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(ValueError("context length exceeded"))

    async def first_event():
        return await anext(runtime.stream(GenerationRequest(prompt="hello")))

    with pytest.raises(PromptError, match="context length"):
        asyncio.run(first_event())
    asyncio.run(runtime.close())


def test_generate_rejection_is_a_prompt_error_not_an_engine_failure() -> None:
    """the non-streaming path classifies a rejected request the same way the stream path does."""

    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(ValueError("This model's maximum context length is 32768 tokens"))

    with pytest.raises(PromptError, match="maximum context length"):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))
    asyncio.run(runtime.close())


def test_engine_failure_is_not_reclassified_as_a_prompt_error() -> None:
    """only `ValueError` is rewritten: an engine defect must not be blamed on the caller."""

    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append(TypeError("engine-side defect"))

    with pytest.raises(TypeError, match="engine-side defect"):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))
    assert isinstance(engine.responses, list)
    asyncio.run(runtime.close())


def test_multimodal_template_detaches_and_decodes_historical_tool_arguments(monkeypatch) -> None:
    closed: list[bool] = []

    class _Image:
        def close(self) -> None:
            closed.append(True)

    image = _Image()

    def prepare(messages, **_kwargs):
        return list(messages), [image]

    monkeypatch.setattr("flash.serve.runtime.prompt.prepare_multimodal_request", prepare)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "check the weather"},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": '{"large":9007199254740993.0,"tiny":1e-40}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": [
                {"type": "input_text", "text": "sun"},
                {"type": "text", "text": "ny"},
            ],
            "tool_call_id": "call_1",
            "name": "weather",
        },
    ]
    runtime = VllmLoraRuntime(EngineConfig(model="model", image_limit=1))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output("ok", [1])])

    result = asyncio.run(runtime.generate(GenerationRequest(messages=messages)))

    assert result.text == "ok"
    processor = runtime._processor
    template_messages = processor.template_calls[0][0]
    arguments = template_messages[1]["tool_calls"][0]["function"]["arguments"]
    assert arguments["large"] == 9007199254740993
    assert arguments["tiny"] == 1e-40
    assert template_messages[2]["content"] == "sunny"
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == (
        '{"large":9007199254740993.0,"tiny":1e-40}'
    )
    assert isinstance(messages[2]["content"], list)
    assert closed == [True]
    asyncio.run(runtime.close())


def test_multimodal_generation_closes_images(monkeypatch) -> None:
    closed: list[bool] = []

    class _Image:
        def close(self) -> None:
            closed.append(True)

    image = _Image()
    monkeypatch.setattr(
        "flash.serve.runtime.prompt.prepare_multimodal_request",
        lambda *_args, **_kwargs: (
            [{"role": "user", "content": [{"type": "image"}]}],
            [image],
        ),
    )
    runtime = VllmLoraRuntime(EngineConfig(model="model", image_limit=1))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output("ok", [1])])
    request = GenerationRequest(
        messages=[
            {
                "role": "user",
                "content": [{"type": "image", "image": "data:image/png;base64,ignored"}],
            }
        ],
        thinking=False,
    )

    result = asyncio.run(runtime.generate(request))
    assert result.text == "ok"
    assert engine.seen_images == [image]
    assert closed == [True]
    processor = runtime._processor
    assert processor.template_calls[0][1]["enable_thinking"] is False
    asyncio.run(runtime.close())


def test_engine_death_callback_receives_runtime_health_once() -> None:
    reports = []
    runtime = VllmLoraRuntime(
        EngineConfig(model="model", liveness_interval_seconds=60),
        on_engine_death=reports.append,
    )
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.errored = True

    with pytest.raises(EngineDeadError):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))
    with pytest.raises(EngineDeadError):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))

    assert len(reports) == 1
    assert reports[0].engine_dead is True
    assert reports[0].ok is False
    assert reports[0].runtime_id == runtime.runtime_id
    asyncio.run(runtime.close())


def test_engine_death_callback_retries_after_callback_failure() -> None:
    attempts = 0
    reports = []

    def notify(health) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("host unavailable")
        reports.append(health)

    runtime = VllmLoraRuntime(
        EngineConfig(model="model", liveness_interval_seconds=60),
        on_engine_death=notify,
    )
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.errored = True

    with pytest.raises(EngineDeadError):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))
    with pytest.raises(EngineDeadError):
        asyncio.run(runtime.generate(GenerationRequest(prompt="hello")))

    assert attempts == 2
    assert len(reports) == 1
    assert reports[0].runtime_id == runtime.runtime_id
    asyncio.run(runtime.close())


def test_engine_receives_the_resolved_local_tokenizer_path(monkeypatch):
    from flash.serve.runtime import hub

    monkeypatch.setattr(hub, "engine_tokenizer_path", lambda _config: "/cache/tokenizer-snapshot")
    runtime = VllmLoraRuntime(EngineConfig(model="served/model", tokenizer_model="tokenizer/model"))
    asyncio.run(runtime.start())
    assert _Engine.args.tokenizer == "/cache/tokenizer-snapshot"
    assert runtime.health().served_model == "served/model"
    asyncio.run(runtime.close())


def test_stream_cleanup_failure_still_releases_prompt_images(monkeypatch) -> None:
    from flash.serve.runtime.prompt import PreparedPrompt

    closed = []
    prompt = PreparedPrompt(
        {"prompt_token_ids": [20, 21]},
        images=(SimpleNamespace(close=lambda: closed.append(True)),),
    )

    async def prepare(*_args):
        return prompt

    async def fail_close(output_stream):
        await output_stream.aclose()
        raise RuntimeError("stream cleanup failed")

    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    monkeypatch.setattr(runtime, "_prepare_prompt", prepare)
    monkeypatch.setattr(runtime, "_close_output_stream", fail_close)

    async def run():
        await runtime.start()
        engine = _Engine.latest
        assert engine is not None
        engine.responses.append([_output("ok", [1])])
        try:
            with pytest.raises(RuntimeError, match="stream cleanup failed"):
                async for _event in runtime.stream(GenerationRequest(prompt="hello")):
                    pass
            assert closed == [True]
        finally:
            await runtime.close()

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_thinking_tools_use_answer_only_and_preserve_reasoning(
    adapter_dir, streaming, adapter, model
):
    runtime = VllmLoraRuntime(EngineConfig(model=model, tool_parser=qualified_tool_parser(model)))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    if adapter:
        asyncio.run(
            runtime.register_adapter(
                AdapterSpec(
                    adapter_id="adapter",
                    path=str(adapter_dir),
                    incarnation="incarnation-1",
                    thinking=True,
                )
            )
        )
    call = "<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>"
    text = call + "</think>" + call
    if streaming:
        engine.responses.append(
            [
                _output(c, [i + 1], finish_reason="stop" if i == len(text) - 1 else None)
                for i, c in enumerate(text)
            ]
        )
    else:
        engine.responses.append([_output(text, list(range(1, len(text) + 1)))])
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather"}],
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=True,
        thinking=not adapter,
        adapter_id="adapter" if adapter else None,
        expected_incarnation="incarnation-1" if adapter else None,
    )
    if streaming:

        async def collect():
            return [event async for event in runtime.stream(request)]

        events = asyncio.run(collect())
        result = events[-1]
        assert (
            "".join(event.text for event in events if isinstance(event, StreamDelta))
            == call + "</think>"
        )
        assert (
            sum(bool(event.tool_calls) for event in events if isinstance(event, StreamDelta)) == 1
        )
    else:
        result = asyncio.run(runtime.generate(request))
    assert result.thinking is True
    assert runtime._tokenizer.template_calls[-1]["enable_thinking"] is True
    assert result.completion_tokens == len(text)
    assert result.choices[0].text == call + "</think>"
    assert result.choices[0].finish_reason == "tool_calls"
    assert len(result.choices[0].tool_calls) == 1
    assert result.choices[0].tool_calls[0].arguments == '{"city":"Paris"}'
    asyncio.run(runtime.close())


def test_packaged_engine_threads_logprob_token_ids_through_buffered_and_streaming() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    option_ids = list(range(100, 136))
    candidates = {1: _Logprob(-0.05, "x")}
    candidates.update(
        {token_id: _Logprob(-1.0 - i, f"o{i}") for i, token_id in enumerate(option_ids)}
    )
    engine.responses.append([_output("x", [1], logprobs=[candidates])])
    request = GenerationRequest(prompt="hello", logprobs=True, logprob_token_ids=option_ids)

    result = asyncio.run(runtime.generate(request))
    sampling = engine.generate_calls[0]["sampling"].kwargs
    # top-k stays unset: vllm sizes candidate output from the id list, past max_logprobs=20.
    assert sampling["logprobs"] is None
    assert sampling["logprob_token_ids"] == option_ids
    assert result.choices[0].logprobs is not None
    top = result.choices[0].logprobs[0]["top_logprobs"]
    assert [record["token"] for record in top] == ["x", *[f"o{i}" for i in range(36)]]

    engine.responses.append([_output("x", [1], logprobs=[candidates])])

    async def collect():
        return [event async for event in runtime.stream(request)]

    events = asyncio.run(collect())
    assert engine.generate_calls[1]["sampling"].kwargs["logprob_token_ids"] == option_ids
    delta = next(event for event in events if isinstance(event, StreamDelta))
    assert delta.logprobs is not None
    assert len(delta.logprobs[0]["top_logprobs"]) == 37
    asyncio.run(runtime.close())


def test_gdn_prefill_backend_defaults_to_triton_and_honors_engine_args(monkeypatch) -> None:
    # FlashInfer's Hopper GDN prefill kernel deadlocked production engines (2026-12-01).
    for engine_args, expected in (
        ({}, "triton"),
        ({"gdn_prefill_backend": "flashinfer"}, "flashinfer"),
        ({"additional_config": {"gdn_prefill_backend": "cutedsl", "other": 1}}, "cutedsl"),
    ):
        runtime = VllmLoraRuntime(EngineConfig(model="model", engine_args=engine_args))
        asyncio.run(runtime.start())
        assert _Engine.args is not None
        assert _Engine.args.gdn_prefill_backend == expected
        if "additional_config" in engine_args:
            # other additional_config entries survive; the dedicated arg carries the backend.
            assert _Engine.args.additional_config == {"other": 1}
        asyncio.run(runtime.close())

    # auto passes nothing, leaving vLLM's own selection.
    runtime = VllmLoraRuntime(
        EngineConfig(model="model", engine_args={"gdn_prefill_backend": "auto"})
    )
    asyncio.run(runtime.start())
    assert _Engine.args.gdn_prefill_backend is None
    asyncio.run(runtime.close())


def test_gdn_prefill_backend_invalid_engine_arg_is_rejected() -> None:
    with pytest.raises(RuntimeConfigurationError, match="gdn_prefill_backend must be one of"):
        EngineConfig(model="model", engine_args={"gdn_prefill_backend": "fast"})
    with pytest.raises(RuntimeConfigurationError, match="gdn_prefill_backend must be one of"):
        EngineConfig(
            model="model", engine_args={"additional_config": {"gdn_prefill_backend": "fast"}}
        )


FORCED_TOOLS = [
    TOOLS[0],
    {
        "type": "function",
        "function": {
            "name": "search-web",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
FORCED_CALL = (
    "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
    "</tool_call>"
)


def _run_tool_request(runtime: VllmLoraRuntime, request: GenerationRequest, streaming: bool):
    if not streaming:
        return asyncio.run(runtime.generate(request))

    async def collect():
        return [event async for event in runtime.stream(request)]

    final = asyncio.run(collect())[-1]
    assert isinstance(final, StreamFinished)
    return final


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    ("tool_choice", "alternatives"),
    [
        ("required", "weather|search-web"),
        ({"type": "function", "function": {"name": "weather"}}, "weather"),
    ],
    ids=["required", "named"],
)
def test_forced_tool_choice_constrains_the_answer_to_open_a_declared_call(
    streaming, tool_choice, alternatives
) -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output(FORCED_CALL, [1, 2])])
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather in paris?"}],
        tools=FORCED_TOOLS,
        tool_choice=tool_choice,
        parallel_tool_calls=True,
    )

    result = _run_tool_request(runtime, request, streaming)

    call = engine.generate_calls[0]
    regex = call["sampling"].kwargs["structured_outputs"].kwargs["regex"]
    # the engine attaches the forcing spec: required fixes the opening and leaves the rest free,
    # a named choice spells out whole calls to that function (tested in test_serving_tool_choice).
    if "|" in alternatives:
        assert regex == rf"\s*<tool_call>\n<function=({alternatives})>\n[\s\S]*"
    else:
        assert f"<function={alternatives}>" in regex
        assert not regex.endswith(r"[\s\S]*")
    assert re.fullmatch(regex, FORCED_CALL)
    assert re.fullmatch(regex, "\n\n" + FORCED_CALL + "\n" + FORCED_CALL)
    assert not re.fullmatch(regex, "Sure. " + FORCED_CALL)
    assert not re.fullmatch(regex, "<tool_call>\n<function=undeclared>\n")
    assert call["reasoning_ended"] is True
    # the declared tools still reach the template, so the model sees every declaration.
    assert len(runtime._tokenizer.template_calls[0]["tools"]) == 2
    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].tool_calls[0].name == "weather"
    assert result.choices[0].tool_calls[0].arguments == '{"city":"Paris"}'
    asyncio.run(runtime.close())


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    ("tool_choice", "names"),
    [
        ("required", ["weather", "search-web"]),
        ({"type": "function", "function": {"name": "weather"}}, ["weather"]),
    ],
    ids=["required", "named"],
)
def test_named_tool_choice_never_returns_another_tools_call(streaming, tool_choice, names) -> None:
    """even if the text holds a call to another declared tool, a named choice returns none of it."""
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    stray = (
        "<tool_call>\n<function=search-web>\n<parameter=query>\nq\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    engine.responses.append([_output(FORCED_CALL + "\n" + stray, [1, 2])])
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather in paris?"}],
        tools=FORCED_TOOLS,
        tool_choice=tool_choice,
        parallel_tool_calls=True,
    )

    result = _run_tool_request(runtime, request, streaming)

    returned = [call.name for call in result.choices[0].tool_calls]
    if tool_choice == "required":
        assert returned == names
    else:
        # the grammar no longer admits this text; if it appears anyway the stray call names a tool
        # the parser was not given, so the answer fails closed as content, never as that call.
        assert returned == []
        assert "search-web" in result.choices[0].text
    asyncio.run(runtime.close())


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_forced_tool_choice_with_thinking_defers_the_constraint_past_reasoning(streaming) -> None:
    runtime = VllmLoraRuntime(
        EngineConfig(model="model", tool_parser="qwen3_coder", reasoning_parser="qwen3")
    )
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    engine.responses.append([_output("let me look.</think>\n\n" + FORCED_CALL, [1, 2, 3])])
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather in paris?"}],
        tools=FORCED_TOOLS,
        tool_choice="required",
        parallel_tool_calls=True,
        thinking=True,
    )

    result = _run_tool_request(runtime, request, streaming)

    call = engine.generate_calls[0]
    assert "regex" in call["sampling"].kwargs["structured_outputs"].kwargs
    # vllm's reasoning parser starts enforcing the grammar only after `</think>`.
    assert call["reasoning_ended"] is False
    assert call["reasoning_parser_kwargs"]["chat_template_kwargs"]["enable_thinking"] is True
    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].tool_calls[0].name == "weather"
    asyncio.run(runtime.close())


def test_forced_tool_choice_with_thinking_requires_a_reasoning_parser() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    request = GenerationRequest(
        messages=[{"role": "user", "content": "weather in paris?"}],
        tools=FORCED_TOOLS,
        tool_choice={"type": "function", "function": {"name": "search-web"}},
        parallel_tool_calls=True,
        thinking=True,
    )
    with pytest.raises(PromptError, match="tool_choice with thinking requires a configured"):
        asyncio.run(runtime.generate(request))
    assert _Engine.latest is not None
    assert _Engine.latest.generate_calls == []
    asyncio.run(runtime.close())


def test_forced_tool_choice_still_rejects_an_adapter_structured_default(adapter_dir) -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    asyncio.run(
        runtime.register_adapter(
            AdapterSpec(
                adapter_id="adapter",
                path=str(adapter_dir),
                incarnation="incarnation-1",
                structured_outputs=SCHEMA,
            )
        )
    )
    request = GenerationRequest(
        adapter_id="adapter",
        expected_incarnation="incarnation-1",
        messages=[{"role": "user", "content": "weather in paris?"}],
        tools=FORCED_TOOLS,
        tool_choice="required",
        parallel_tool_calls=True,
    )
    with pytest.raises(PromptError, match="tools cannot be combined"):
        asyncio.run(runtime.generate(request))
    asyncio.run(runtime.close())


def test_auto_and_none_tool_choice_add_no_constraint() -> None:
    runtime = VllmLoraRuntime(EngineConfig(model="model", tool_parser="qwen3_coder"))
    asyncio.run(runtime.start())
    engine = _Engine.latest
    assert engine is not None
    for choice in ("auto", "none"):
        engine.responses.append([_output("plain text", [1])])
        asyncio.run(
            runtime.generate(
                GenerationRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    tools=FORCED_TOOLS,
                    tool_choice=choice,
                    parallel_tool_calls=True,
                )
            )
        )
    assert [call["sampling"].kwargs["structured_outputs"] for call in engine.generate_calls] == [
        None,
        None,
    ]
    assert "tools" in runtime._tokenizer.template_calls[0]
    assert "tools" not in runtime._tokenizer.template_calls[1]
    asyncio.run(runtime.close())
