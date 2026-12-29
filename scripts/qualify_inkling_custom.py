"""Offline Inkling managed custom qualification: python -m scripts.qualify_inkling_custom SNAPSHOT."""

import filecmp
import json
import multiprocessing
import os
import secrets
import shutil
import socket
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import uvicorn
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

from flash.artifacts import api
from flash.client.http import ApiError
from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.custom import worker
from flash.custom.client import TrainingClient
from flash.custom.managed import latest_run_checkpoint, session_tls, session_token
from flash.custom.server import create_app
from flash.custom.types import Datum
from flash.engine.support.checkpoint_transport import restore_directory
from flash.engine.worker.io import heartbeat as heartbeat_io
from flash.engine.worker.perf.lifecycle import RetriableInfraError
from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
from flash.schema import spec_from_dict

REPO = "local/inkling-qualification"


class LocalBlobs:
    """Only replace the Azure blob transport; use Flash's real manifests and checksums."""

    def __init__(self, root):
        self.root = root.resolve()
        self.metadata = {}

    def get_container_properties(self):
        return SimpleNamespace(public_access=None)

    def get_blob_client(self, name):
        path = self.root / name
        assert path.resolve().is_relative_to(self.root)

        def upload_blob(data, *, overwrite=False, metadata=None, etag=None, **kwargs):
            if path.exists() and not overwrite:
                raise ResourceExistsError("blob already exists")
            if etag:
                assert self.metadata[name][0] == etag
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as file:
                if hasattr(data, "read"):
                    shutil.copyfileobj(data, file)
                else:
                    file.write(data)
            self.metadata[name] = (secrets.token_hex(8), metadata or {})

        def properties():
            if not path.exists():
                raise ResourceNotFoundError("missing blob")
            etag, metadata = self.metadata[name]
            return SimpleNamespace(size=path.stat().st_size, metadata=metadata, etag=etag)

        def chunks():
            with path.open("rb") as file:
                yield from iter(lambda: file.read(1024 * 1024), b"")

        def download_blob():
            props = properties()
            return SimpleNamespace(size=props.size, properties=props, chunks=chunks)

        return SimpleNamespace(
            upload_blob=upload_blob, download_blob=download_blob, get_blob_properties=properties
        )


@contextmanager
def local_runtime(snapshot, root, *, store=None):
    import huggingface_hub as hub

    cache = root / "hub"
    pinned = cache / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / INKLING_REVISION
    pinned.parent.mkdir(parents=True)
    pinned.symlink_to(snapshot.resolve(), target_is_directory=True)
    download = hub.snapshot_download

    def offline_snapshot(*, repo_id, revision, **kwargs):
        assert (repo_id, revision) == (INKLING_ID, INKLING_REVISION)
        assert not kwargs.get("force_download")
        return download(repo_id=repo_id, revision=revision, cache_dir=cache, local_files_only=True)

    blobs = LocalBlobs(root / "blobs") if store is None else store
    env = {
        "HF_HUB_OFFLINE": "1",
        "FLASH_WEIGHT_CACHE_DIR": str(cache),
        "FLASH_WEIGHT_CACHE_COMMIT": INKLING_REVISION,
    }
    with (
        patch.dict(os.environ, env),
        patch.object(hub.constants, "HF_HUB_CACHE", str(cache)),
        patch.object(hub.constants, "HF_HUB_OFFLINE", True),
        patch.object(hub, "snapshot_download", offline_snapshot),
        patch.object(api, "open_container", lambda token: nullcontext(blobs)),
        patch.object(api, "_destination", lambda repo, revision, cache: root / "cache" / revision),
    ):
        if store is None:
            api.ArtifactStore().create_repo(REPO)
        yield blobs


def make_spec(run_id, optimizer, rank):
    spec = spec_from_dict(
        {
            "model": INKLING_ID,
            "algorithm": "custom",
            "environment": {"id": "local/qualification/custom"},
            "custom": {"file": "algorithm.py", "optimizer": optimizer},
            "train": {"max_steps": 2, "lora_rank": rank, "lora_alpha": 2 * rank},
            "gpu": {"spot": True},
        }
    )
    assert spec.gpu.spot
    assert spec.train.save_every is None
    return replace(
        spec,
        run_id=run_id,
        model_revision=INKLING_REVISION,
        train=replace(spec.train, hf_repo=REPO),
    )


@contextmanager
def loopback(session, token, tls, work):
    ready = threading.Event()

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    for name in ("cert", "key"):
        path = work / name
        path.write_text(tls[name])
        path.chmod(0o600)
    server = Server(
        uvicorn.Config(
            create_app(session, token),
            ssl_certfile=str(work / "cert"),
            ssl_keyfile=str(work / "key"),
            log_config=None,
            access_log=False,
            ws="none",
        )
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"https://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            if not ready.wait(10) or not server.started:
                raise RuntimeError("loopback TLS server did not start")
            try:
                TrainingClient(url, api_key="wrong", tls_cert=tls["cert"])
            except ApiError as error:
                if error.status != 401:
                    raise
            else:
                raise AssertionError("invalid session token accepted")
            assert session.attached_at is None
            yield TrainingClient(url, api_key=token, tls_cert=tls["cert"])
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def ranking_step(client, spec):
    step = client.step + 1
    prompt = [15, 23, 13, 34, 54, 45, 52, 11, 18, 97]
    sampled = client.sample(prompt, max_tokens=2, temperature=0.8)["sequences"][0]["tokens"]
    assert sampled
    row = Datum(prompt + sampled, target_positions=[3, 8], target_tokens=[[22, 32], [18, 95]])

    def objective(_, scores):
        return -scores[0].log_softmax(-1)[:, 0].mean(), {}

    previous = client.forward([row], top_k=3)["outputs"][0]
    assert len(previous["top_logprobs"][0]) == 3
    result = client.forward_backward_custom([row], objective)
    torch.testing.assert_close(
        result["outputs"][0]["logprobs"], previous["logprobs"], rtol=1e-5, atol=1e-5
    )
    update = client.optim_step(
        learning_rate=1e-5, algorithm_state={"objective": "ranking", "completed": step}
    )
    assert update["checkpoint_ref"] == f"{spec.run_id}/step-{step}"
    assert update["metrics"]["grad_norm"] > 0
    return sampled


def attempt(spec, attempt_id, *, interrupted, key, root):
    config = WorkerConfig(
        spec=spec,
        hf_repo=REPO,
        run_id=spec.run_id,
        run_mode="custom",
        phase=spec.phase,
        attempt=attempt_id,
    )
    context = WorkerContext(config)
    work = root / f"{spec.run_id}-{attempt_id}"
    work.mkdir(mode=0o700)
    with patch.dict(os.environ, FREESOLO_INTERNAL_KEY=key):
        tls = session_tls(spec.run_id, attempt_id)
        token = session_token(spec.run_id, attempt_id)
    env = {
        "FLASH_CUSTOM_SESSION_TOKEN": token,
        "FLASH_CUSTOM_TLS_CERT": tls["cert"],
        "FLASH_CUSTOM_TLS_KEY": tls["key"],
    }
    events = []
    sampled = []

    def heartbeat(stage, **fields):
        events.append((stage, fields.get("step"), fields.get("controller_attached")))

    def serve(session, secret, cap, *, tick, tls):
        assert cap > 0
        with loopback(session, secret, tls, work) as client:
            status = client.status()
            assert status["model"] == INKLING_ID
            assert status["model_revision"] == INKLING_REVISION
            assert status["images"] is False
            assert status["optimizer"] == spec.custom.get("optimizer", "adamw")
            assert client.step == attempt_id
            if attempt_id:
                assert client.restored_state == {"objective": "ranking", "completed": 1}
            tick()
            while client.step < (1 if interrupted else spec.train.max_steps):
                sampled.append(ranking_step(client, spec))
            if not interrupted:
                client.close()
        return "ended"

    with (
        patch.dict(os.environ, env),
        patch.object(worker, "serve_session", serve),
        patch.object(worker, "heartbeat", heartbeat),
        patch.object(heartbeat_io, "heartbeat", heartbeat),
    ):
        os.environ.pop("FREESOLO_INTERNAL_KEY", None)
        try:
            worker.run(context=context, workdir=work)
        except RetriableInfraError as error:
            if not interrupted or "custom controller disconnected" not in str(error):
                raise
        else:
            assert not interrupted
        finally:
            context.close()
    assert ("custom_waiting", attempt_id, False) in events
    assert ("custom_step", 1 if interrupted else 2, True) in events
    assert (("done", 2, True) in events) == (not interrupted)
    latest = latest_run_checkpoint(spec)
    assert latest["step"] == (1 if interrupted else 2)
    files = api.ArtifactStore().list_repo_files(REPO)
    for name in ("DONE", "metrics.json", "adapter/adapter_model.safetensors"):
        assert (f"{spec.phase}/{spec.run_id}/{name}" in files) == (not interrupted)
    shutil.rmtree(work)
    return sampled


def checkpoint(spec, step, root):
    prefix = f"{spec.phase}/{spec.run_id}"
    path = f"{prefix}/checkpoints/step-{step}"
    api.download_snapshot(
        repo_id=REPO,
        local_dir=root,
        allow_patterns=[f"{path}/**", f"{prefix}/metrics.json", f"{prefix}/adapter/*"],
    )
    directory = root / path
    restore_directory(str(directory))
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["format"] == "flash-custom-v1"
    assert metadata["model"] == INKLING_ID
    assert metadata["model_revision"] == INKLING_REVISION
    assert json.loads((directory / "algorithm.json").read_text())["completed"] == step
    provenance = json.loads((directory / "adapter/base_model_provenance.json").read_text())
    assert provenance["resolved_commit"] == INKLING_REVISION
    assert (directory / "adapter/tokenizer.json").is_file()
    if step == 2:
        assert json.loads((root / prefix / "metrics.json").read_text())["steps"] == 2
        config = json.loads((root / prefix / "adapter/adapter_config.json").read_text())
        assert config["revision"] == INKLING_REVISION
        assert config["base_model_name_or_path"] == INKLING_ID
        weights = "adapter/adapter_model.safetensors"
        assert filecmp.cmp(root / prefix / weights, directory / weights, shallow=False)
    return metadata["parameter_sha256"], directory / "state.pt"


def checked_state(path):
    from safetensors.torch import load_file

    state = torch.load(path, map_location="cpu", weights_only=True)
    # PEFT omits the adapter name on disk. Check every exported tensor against the trained state.
    trained = {k.replace(".default.weight", ".weight"): v for k, v in state["parameters"].items()}
    exported = load_file(path.parent / "adapter/adapter_model.safetensors")
    torch.testing.assert_close(exported, trained, rtol=0, atol=0)
    return state


def _run_attempt(snapshot, blobs, spec, number, interrupt, key):
    with tempfile.TemporaryDirectory() as tmp, local_runtime(snapshot, Path(tmp), store=blobs):
        samples = attempt(spec, number, interrupted=interrupt, key=key, root=Path(tmp))
        return samples, blobs.metadata


def qualify(snapshot, *, optimizer="adamw", rank=16):
    if not __debug__:
        raise RuntimeError("qualification requires assertions enabled")
    key = secrets.token_hex(32)
    reference = make_spec("reference", optimizer, rank)
    resume = make_spec("resume", optimizer, rank)
    with tempfile.TemporaryDirectory() as tmp, local_runtime(snapshot, Path(tmp)) as blobs:
        root = Path(tmp)
        samples = []
        for spec, number, interrupt in (
            (reference, 0, False),
            (resume, 0, True),
            (resume, 1, False),
        ):
            # A replacement has no previous CUDA context, model or download cache. Only the
            # simulated storage transport (disk contents and blob metadata) survives an attempt.
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                rows, blobs.metadata = pool.submit(
                    _run_attempt, snapshot, blobs, spec, number, interrupt, key
                ).result()
            samples.extend(rows)
        assert len(samples) == 4
        assert samples[:2] == samples[2:]
        first, _ = checkpoint(resume, 1, root)
        expected, baseline = checkpoint(reference, 2, root)
        actual, replay = checkpoint(resume, 2, root)
        assert first != actual
        assert actual == expected
        a, b = checked_state(baseline), checked_state(replay)
        # Muon is composite. Its param groups include strings that torch.testing cannot compare.
        groups = []
        for state in (a, b):
            parts = state["optimizer"].get("parts", {"adamw": state["optimizer"]})
            assert parts[optimizer]["state"]
            groups.append({name: part.pop("param_groups") for name, part in parts.items()})
        assert groups[0] == groups[1]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        print(
            f"Managed Inkling custom {optimizer} passed: TLS, Spot recovery, samples, optimizer, RNG, adapter {actual}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        raise SystemExit("usage: python -m scripts.qualify_inkling_custom SNAPSHOT")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for real-model qualification")
    qualify(Path(sys.argv[1]))
