"""A real pool worker (tiny random Qwen3 on CPU, HF sampler) served over HTTP in a thread."""

from __future__ import annotations

import asyncio
import copy
import socket
import threading
import time
from types import SimpleNamespace

import torch

from flash.pool import auth
from flash.pool.engine import PoolEngine
from flash.pool.lora import LoraRegistry, linear_targets
from flash.pool.sampler import HfSampler
from flash.pool.scheduler import PoolScheduler
from flash.pool.server import create_app
from flash.pool.tenant import Pager
from flash.pool.usage import UsageLedger

KEY = "k" * 48
WORKER = "worker-test"
MODEL = "test/tiny-qwen3"
VOCAB = 96


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [2 + (ord(c) % (VOCAB - 2)) for c in text]

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(chr(97 + t % 26) for t in tokens)

    def save_pretrained(self, path):
        pass


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config).float()


def tiny_hybrid_model():
    """A tiny Qwen3.5 (Gated DeltaNet + full attention) text model; torch kernels on CPU."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return Qwen3_5ForCausalLM(config).float()


def build_scheduler(tmp_path, *, gpu_bytes=1 << 30, cpu_bytes=1 << 30, model=None):
    model = model if model is not None else tiny_model()
    registry = LoraRegistry(model, linear_targets(model))
    engine = PoolEngine(
        model,
        TinyTokenizer(),
        registry,
        model_id=MODEL,
        revision="r1",
        language_prefix=None,
        workdir=tmp_path,
        max_tokens=128,
        max_batch=16,
        max_lora_rank=16,
        pack_tokens=4096,
    )
    pager = Pager(
        device="cpu", gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes, directory=tmp_path / "paged"
    )
    ledger = UsageLedger(tmp_path / "usage.sqlite3")
    return PoolScheduler(engine, pager, ledger, worker_id=WORKER, max_sessions=8)


class Served:
    """uvicorn on 127.0.0.1:<free port> in a background thread."""

    def __init__(self, scheduler):
        import uvicorn

        self.scheduler = scheduler

        async def start():
            sampler = HfSampler(
                scheduler.engine,
                scheduler.run_compute,
                lambda tenant: scheduler.pager.admit([tenant], scheduler.all_tenants()),
            )
            await scheduler.start(sampler)
            self.loop = asyncio.get_running_loop()

        app = create_app(scheduler, key=KEY, on_startup=start)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("pool test server did not start")
            time.sleep(0.02)
        self.url = f"http://127.0.0.1:{self.port}"

    def admin(self):
        from flash.client.http import ApiClient

        return ApiClient(self.url, auth.admin_token(WORKER, key=KEY), timeout=60)

    def create(self, session_id, org_id="org-1", **spec):
        body = {"session_id": session_id, "org_id": org_id, "base_model": MODEL, "lora_rank": 4}
        return self.admin()._request("POST", "/v1/pool/sessions", {**body, **spec})

    def client(self, session_id, org_id="org-1", **kwargs):
        from flash.pool.client import PoolClient

        return PoolClient(
            self.url, auth.session_token(session_id, org_id, key=KEY), session_id, **kwargs
        )

    def compute(self, function, *args):
        """Run on the scheduler's compute thread (where tenant state may be touched)."""
        future = asyncio.run_coroutine_threadsafe(
            self.scheduler.run_compute(function, *args), self.loop
        )
        return future.result(60)

    def hold(self):
        """Block the clock (hold the cycle lock) so later submissions share one cycle."""
        lock, loop = self.scheduler._lock, self.loop

        class Hold:
            def __enter__(self):
                asyncio.run_coroutine_threadsafe(lock.acquire(), loop).result(30)

            def __exit__(self, *exc):
                loop.call_soon_threadsafe(lock.release)

        return Hold()

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)


def sft_batch(seed, rows=2, length=12):
    from flash.custom.types import Datum

    generator = torch.Generator().manual_seed(seed)
    batch = []
    for _ in range(rows):
        tokens = torch.randint(2, VOCAB, (length,), generator=generator).tolist()
        batch.append(Datum(tokens, weights=[1.0] * (length - 1)))
    return batch


def snapshot(tenant):
    return SimpleNamespace(
        params=[p.detach().clone() for p in tenant.parameters()],
        optimizer=copy.deepcopy(tenant.optimizer.state_dict()),
    )
