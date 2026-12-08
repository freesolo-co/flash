"""Image warmup: boot sends image requests through the engine's own prompt preparation."""

from types import SimpleNamespace

import pytest

from flash.serving.src.engine.warmup import warmup_images


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Engine:
    def __init__(self):
        self.calls, self.aborted = [], []

    async def generate(self, prompt, params, request_id):
        self.calls.append((prompt, params, request_id))
        yield SimpleNamespace(finished=True)

    async def abort(self, request_id):
        self.aborted.append(request_id)


class Owner:
    base_model = "Qwen/Qwen3.5-9B-Base"

    def __init__(self, fail=False):
        self.engine, self.prepared, self.closed, self.fail = Engine(), [], [], fail

    async def _prepare_prompt_input(self, payload, thinking_default):
        if self.fail:
            raise RuntimeError("processor broken")
        self.prepared.append((payload, thinking_default))
        return {"prompt": "rendered", "multi_modal_data": {"image": "img"}}

    def _close_prompt_images(self, prompt_input):
        self.closed.append(prompt_input)


@pytest.mark.anyio
async def test_image_warmup_runs_the_prompt_preparation_path_and_the_engine():
    owner = Owner()
    assert await warmup_images(owner) is True
    assert len(owner.prepared) == len(owner.engine.calls) == len(owner.closed) == 2
    payload, thinking = owner.prepared[0]
    assert thinking is False
    blocks = payload.messages[0]["content"]
    assert blocks[0]["type"] == "image_url"
    assert blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert all(rid.startswith("startup-image-") for _, _, rid in owner.engine.calls)
    assert owner.engine.aborted == []


@pytest.mark.anyio
async def test_a_failed_image_warmup_does_not_block_text_serving(capsys):
    owner = Owner(fail=True)
    assert await warmup_images(owner) is False
    assert "image warmup failed" in capsys.readouterr().out
