"""Exercise representative Qwen prefill/decode paths before Modal admits traffic."""

import asyncio
import time
import uuid


async def warmup(engine, tokenizer, max_sequences):
    from vllm import SamplingParams

    tokens = await asyncio.to_thread(
        tokenizer.encode,
        "Write a detailed numbered checklist. " * 2048,
        add_special_tokens=False,
    )

    async def request(index):
        request_id = "startup-" + uuid.uuid4().hex
        length = (32, 768, 2048, 4096)[index % 4]
        prompt = {"prompt_token_ids": tokens[:length], "cache_salt": request_id}
        stream = engine.generate(
            prompt,
            SamplingParams(temperature=0, max_tokens=32, ignore_eos=True),
            request_id,
        )
        finished = False
        try:
            async for output in stream:
                finished = output.finished
            if not finished:
                raise RuntimeError("Qwen startup generation did not finish")
        finally:
            await stream.aclose()
            if not finished:
                await engine.abort(request_id)

    # Cover intermediate decode batches too: jumping straight from four to a larger
    # cap leaves the first eight/sixteen-request burst paying for lazy kernel compilation.
    batch_sizes = [1]
    while batch_sizes[-1] < max_sequences:
        batch_sizes.append(min(max_sequences, batch_sizes[-1] * 2))
    for concurrency in batch_sizes:
        async with asyncio.TaskGroup() as group:
            for index in range(concurrency):
                group.create_task(request(index))


def _warmup_png(width=1280, height=800):
    """A screenshot-sized PNG data URL for the image warmup."""
    import base64
    import io

    from PIL import Image

    image = Image.new("RGB", (width, height), (245, 245, 245))
    for x in range(0, width, 64):  # some structure, so the encoder sees a non-blank image
        image.paste((40, 90, 200), (x, 0, x + 8, height))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


async def warmup_images(owner, requests=2):
    """Send image requests through the engine's own prompt preparation before admitting traffic.

    The text warmup never touches the multimodal processor or the vision encoder. On 2026-12-08 the
    first image requests after boot spent ~21.7 s in prompt preparation (9B Base, H100; second wave
    0.3 s), matching the ~27 s first waves of cold 27B/35B replicas on 2026-12-07. Best effort: a
    failure is logged and text serving still starts.
    """
    from vllm import SamplingParams

    from flash.serving.src.io.schemas import GenerateRequest

    url = await asyncio.to_thread(_warmup_png)

    async def request():
        payload = GenerateRequest.model_validate(
            {
                "model_id": owner.base_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                            {"type": "text", "text": "Describe this image."},
                        ],
                    }
                ],
                "max_tokens": 4,
            }
        )
        prompt_input = await owner._prepare_prompt_input(payload, False)
        request_id = "startup-image-" + uuid.uuid4().hex
        stream = owner.engine.generate(
            prompt_input,
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
            request_id,
        )
        finished = False
        try:
            async for output in stream:
                finished = output.finished
        finally:
            await stream.aclose()
            owner._close_prompt_images(prompt_input)
            if not finished:
                await owner.engine.abort(request_id)

    started = time.monotonic()
    try:
        async with asyncio.timeout(300):
            async with asyncio.TaskGroup() as group:
                for _ in range(requests):
                    group.create_task(request())
    except Exception as exc:  # best effort: text-only serving must still start
        print(f"serving: image warmup failed for {owner.base_model}: {exc!r}", flush=True)
        return False
    elapsed = time.monotonic() - started
    print(f"serving: image warmup for {owner.base_model} took {elapsed:.1f}s", flush=True)
    return True
