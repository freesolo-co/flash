"""A Spot reclaim notice (SIGTERM) leads to one emergency SFT checkpoint, then a preemption requeue."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child import preemption
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.providers._lifecycle.bootstrapping import bootstrap
from flash.providers._lifecycle.bootstrapping import preemption as bootstrap_preemption
from tests.test_verl_child_plugins import _import_recipe, _modules


@pytest.fixture(autouse=True)
def _clean_signal_state():
    previous = signal.getsignal(signal.SIGTERM)
    preemption._received.clear()
    yield
    signal.signal(signal.SIGTERM, previous)
    preemption._received.clear()


@pytest.fixture
def notice(monkeypatch, tmp_path):
    path = str(tmp_path / "notice.json")
    monkeypatch.setenv(preemption.NOTICE_ENV, path)
    return path


def _read(path):
    return json.loads(Path(path).read_text())


def _sigterm_self():
    os.kill(os.getpid(), signal.SIGTERM)
    deadline = time.monotonic() + 5
    while not preemption._received.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)


class _NativeCheckpoint:
    """verl's CheckpointHandler: records saves; ``during_save`` fires mid-save."""

    def __init__(self, **kwargs):
        self.saved = []
        self.during_save = None

    def save_checkpoint(self, step):
        if self.during_save is not None:
            self.during_save(step)
        self.saved.append(step)
        return step


def _sft_modules(monkeypatch):
    _modules(
        monkeypatch,
        {
            "torch.utils.data": {"DistributedSampler": object},
            "torchdata.stateful_dataloader": {"StatefulDataLoader": object},
            "verl.trainer.sft_trainer": {"SFTTrainer": object},
            "verl.utils.checkpoint": {"CheckpointHandler": _NativeCheckpoint},
            "verl.utils.dataset.dataset_utils": {"SFTTensorCollator": object},
            "verl.utils.tracking": {"Tracking": object},
            "verl.utils.tensordict_utils": {},
            "omegaconf": {"OmegaConf": object},
            "tensordict": {"NonTensorData": object},
        },
    )
    _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.tracking")
    loop = _import_recipe(monkeypatch, "flash.engine.worker.train.sft.child.loop")
    return loop, _import_recipe(monkeypatch, "flash.engine.worker.train.sft.child.trainer")


@pytest.mark.parametrize(
    ("case", "expected_trained", "expected_saved"),
    [
        ({"signal_at": 3}, [1, 2, 3], [3]),
        ({"notice_window": 20}, [1], [1]),  # published by another process
        ({"notice_window": -1}, [1], []),  # expired: keep the previous checkpoint
        ({"signal_in_save": 2, "save_at_steps": (2, 10)}, [1, 2], [2]),  # no second save
        ({"signal_at": 3, "save_at_steps": (2, 10)}, [1, 2, 3], [2]),  # 2 unpublished
        ({"signal_at": 3, "save_at_steps": (2, 10), "published": (2,)}, [1, 2, 3], [2, 3]),
    ],
)
def test_ranks_save_at_the_step_boundary_and_exit(
    notice, monkeypatch, tmp_path, case, expected_trained, expected_saved
):
    monkeypatch.delenv("FLASH_SPOT_CHECKPOINT_SECONDS", raising=False)
    loop, recipe = _sft_modules(monkeypatch)
    if "notice_window" in case:
        preemption.write_notice(notice, source="bootstrap", save_window_s=case["notice_window"])
    published_dir = tmp_path / "published"
    published_dir.mkdir()
    for step in case.get("published", ()):
        (published_dir / f"step-{step}").touch()
    handler = recipe.FlashCheckpointHandler(
        runtime=RuntimeOptions(
            "sft",
            10,
            "ready",
            save_at_steps=case.get("save_at_steps", (10,)),
            checkpoint_published_dir=str(published_dir),
        )
    )
    handler.during_save = lambda step: step == case.get("signal_in_save") and _sigterm_self()
    trained = []

    def train_batch(_trainer, batch, step):
        trained.append(step)
        if step == case.get("signal_at"):
            _sigterm_self()  # the reclaim lands while this optimizer step runs

    monkeypatch.setattr(loop, "_train_batch", train_batch)
    trainer = SimpleNamespace(
        engine=SimpleNamespace(
            is_mp_src_rank_with_outputs=lambda: False, get_data_parallel_rank=lambda: 0
        ),
        config=SimpleNamespace(trainer=SimpleNamespace(total_epochs=1)),
        resume_global_step=0,
        total_training_steps=10,
        steps_per_epoch=10,
        train_sampler=SimpleNamespace(set_epoch=lambda epoch: None),
        train_dataloader=list(range(10)),
        save_freq=1,
        ckpt_handler=handler,
    )
    with (
        preemption.sigterm_records_notice(preemption.notice_path(), source="trainer_rank"),
        pytest.raises(SystemExit) as stopped,
    ):
        loop.fit_sft(trainer)
    assert stopped.value.code == preemption.EMERGENCY_EXIT_CODE
    assert trained == expected_trained, "no step may start after the notice"
    assert handler.saved == expected_saved
    if "signal_at" in case:
        assert _read(notice)["source"] == "trainer_rank"


def test_notice_is_published_once_and_whole_and_sigterm_only_records_it(notice, tmp_path):
    previous = signal.getsignal(signal.SIGTERM)
    with preemption.sigterm_records_notice(None, source="worker"):
        assert signal.getsignal(signal.SIGTERM) is previous  # nothing armed without a path
    with preemption.sigterm_records_notice(notice, source="worker"):
        _sigterm_self()
        assert preemption.received()
    assert signal.getsignal(signal.SIGTERM) is previous
    preemption.write_notice(notice, source="trainer_rank")
    value = _read(notice)
    assert value["source"] == "worker"
    assert value["save_by"] == pytest.approx(
        value["received_at"] + preemption.DEFAULT_SAVE_WINDOW_S
    )
    assert os.listdir(tmp_path) == ["notice.json"], "the temporary file must not linger"


def test_data_workers_ignore_sigterm_only_on_spot(notice, monkeypatch):
    _loop, recipe = _sft_modules(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        sys.modules["torch"],
        "Generator",
        lambda: SimpleNamespace(manual_seed=lambda seed: seed),
        raising=False,
    )
    monkeypatch.setattr(recipe, "StatefulDataLoader", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(recipe, "DistributedSampler", lambda *a, **k: None)
    monkeypatch.setattr(recipe, "SFTTensorCollator", lambda mode: None)
    owner = SimpleNamespace(
        engine=SimpleNamespace(get_data_parallel_size=lambda: 1, get_data_parallel_rank=lambda: 0),
        config=SimpleNamespace(
            data=SimpleNamespace(train_batch_size=2, num_workers=4, pad_mode="right")
        ),
        train_dataset=[],
        runtime=SimpleNamespace(seed=1),
    )
    recipe.FlashSFTTrainer._build_dataloader(owner)
    assert captured["generator"] == owner.runtime.seed
    assert captured["worker_init_fn"] is preemption.ignore_sigterm_in_data_worker
    monkeypatch.delenv(preemption.NOTICE_ENV)
    recipe.FlashSFTTrainer._build_dataloader(owner)
    assert captured["worker_init_fn"] is None


def _spot_context(worker_context, monkeypatch, *, spot=True):
    spec = SimpleNamespace(gpu=SimpleNamespace(spot=spot), model="org/model", model_revision="r")
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, spec=spec))
    return worker_context


def test_worker_parent_reports_preemption_only_on_spot_notice(notice, worker_context, monkeypatch):
    from flash.engine.worker.perf import RetriableInfraError
    from flash.engine.worker.train.entry import sft_train

    def child_fails(context, *, signal_first=False):
        with sft_train._spot_preemption_guard(context=context):
            if signal_first:
                _sigterm_self()  # the parent keeps running to upload the emergency save
            raise RuntimeError("verl SFT subprocess exited with status 1")

    spot = _spot_context(worker_context, monkeypatch)
    env = sft_train._build_verl_child_env(wandb_enabled=False, context=spot)
    assert env[preemption.NOTICE_ENV] == notice
    with pytest.raises(RuntimeError) as raised:
        child_fails(spot)
    assert type(raised.value) is RuntimeError
    with pytest.raises(RetriableInfraError, match="spot preemption notice") as raised:
        child_fails(spot, signal_first=True)
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert _read(notice)["source"] == "worker"

    on_demand = _spot_context(worker_context, monkeypatch, spot=False)
    env = sft_train._build_verl_child_env(wandb_enabled=False, context=on_demand)
    assert preemption.NOTICE_ENV not in env
    with pytest.raises(RuntimeError) as raised:
        child_fails(on_demand)
    assert type(raised.value) is RuntimeError


def test_watcher_persists_the_emergency_step_without_adapter_export(
    notice, worker_context, monkeypatch, tmp_path
):
    import flash.engine.worker.io.artifacts as worker
    from flash.engine.worker.train.entry import sft_train

    local_dir = tmp_path / "checkpoints"
    (local_dir / "global_step_7" / "actor").mkdir(parents=True)
    (local_dir / "global_step_7" / "actor" / "model.pt").write_bytes(b"lora")
    (local_dir / "latest_checkpointed_iteration.txt").write_text("7")
    uploaded, exported = [], []

    def upload(step, checkpoint, **kwargs):
        uploaded.append((step, Path(checkpoint, "actor", "model.pt").read_bytes()))
        return worker.PublicationResult(resume=worker.ArtifactCommit("c", "r"))

    monkeypatch.setattr(worker, "upload_resume_checkpoint", upload)
    monkeypatch.setattr(sft_train, "_export_checkpoint_adapter", lambda *a, **k: exported.append(a))
    preemption.write_notice(notice, source="bootstrap")
    watcher = sft_train._VerlCheckpointWatcher(
        local_dir=str(local_dir),
        export_root=str(tmp_path / "exports"),
        python_bin=sys.executable,
        model_id="org/model",
        model_revision="rev",
        required_steps=(),
        final_step=10,
        context=_spot_context(worker_context, monkeypatch),
    )
    watcher.start()
    watcher.stop(require_complete=False)
    assert uploaded == [(7, b"lora")]
    assert exported == []


def test_resume_selects_emergency_checkpoint_only_once_committed(
    worker_context, monkeypatch, tmp_path, request
):
    import flash.engine.worker.io.artifacts as worker
    import flash.engine.worker.io.heartbeat as heartbeat
    from flash.artifacts import api
    from tests.test_azure_artifacts import MemoryContainer

    container = MemoryContainer()
    monkeypatch.setattr(api, "open_container", lambda token=None: contextlib.nullcontext(container))
    run = f"flash-emergency-{os.getpid()}"
    resume_root = Path("/tmp/resume/sft", run)
    shutil.rmtree(resume_root, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(resume_root, ignore_errors=True))
    config = replace(
        worker_context.config, hf_repo="Freesolo-Co/flashrun-test", phase="sft", run_id=run
    )
    monkeypatch.setattr(worker_context, "config", config)
    monkeypatch.setattr(worker, "artifact_api", api.ArtifactStore)
    monkeypatch.setattr(heartbeat, "heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_report_publication", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_sleep_with_artifact_deadline", lambda *a, **k: False)

    def upload(step):
        path = tmp_path / f"global_step_{step}"
        path.mkdir(exist_ok=True)
        (path / "model.pt").write_bytes(f"state-{step}".encode())
        return worker.upload_resume_checkpoint(step, str(path), context=worker_context).resume

    assert upload(5)
    container.fail_object = True  # the VM dies mid-upload of the emergency step
    assert upload(7) is None
    assert worker.resume_checkpoint(context=worker_context).endswith("checkpoint-5")
    container.fail_object = False  # the emergency upload finished inside the grace
    assert upload(7)
    resumed = worker.resume_checkpoint(context=worker_context)
    assert Path(resumed, "model.pt").read_bytes() == b"state-7"


# bootstrap: the container's PID 1 opens the grace and still reports a preemption

_WORKER = """
import os, sys, time
notice, saved = sys.argv[1], sys.argv[2]
while not os.path.exists(notice):
    time.sleep(0.05)
time.sleep(0.3)  # save + upload the emergency checkpoint
open(saved, "w").write("ok")
"""


@pytest.mark.parametrize("spot", [True, False])
def test_bootstrap_grace_on_real_sigterm(monkeypatch, tmp_path, spot):
    from flash.providers._lifecycle.instances.poll_instance import SIGNAL_INTERRUPTION

    monkeypatch.setattr(bootstrap, "_code_dir", lambda payload: str(tmp_path))
    monkeypatch.setattr(bootstrap, "_start_console_uploader", lambda *a: (object(), object()))
    monkeypatch.setattr(bootstrap, "_stop_upload_process", lambda *a: True)
    monkeypatch.setattr(bootstrap, "_upload_console_tail_bounded", lambda *a: True)
    monkeypatch.chdir(tmp_path)
    notice, saved = str(tmp_path / "notice.json"), tmp_path / "saved"
    start = bootstrap._bootstrap_processes.start_process_group
    monkeypatch.setattr(
        bootstrap._bootstrap_processes,
        "start_process_group",
        lambda args, **kw: start(
            [sys.executable, "-c", _WORKER, notice, str(saved)], **{**kw, "env": dict(os.environ)}
        ),
    )
    monkeypatch.setattr(bootstrap, "_PREEMPTION", bootstrap_preemption.PreemptionGrace(notice))
    payload = {"job_spec_json": json.dumps({"gpu": {"spot": spot}})}
    env = {}
    bootstrap._PREEMPTION.arm(payload, env)
    signal.signal(signal.SIGTERM, bootstrap._interrupt_worker)
    # Docker and systemd can both deliver a SIGTERM: on Spot the second must not cut the grace.
    delays = (0.5, 0.6) if spot else (0.5,)
    timers = [threading.Timer(t, os.kill, (os.getpid(), signal.SIGTERM)) for t in delays]
    for timer in timers:
        timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(bootstrap.WorkerInterrupted) as raised:
            bootstrap.run_mode(payload, env, "sft", time.time() + 300)
    finally:
        for timer in timers:
            timer.cancel()
    elapsed = time.monotonic() - started
    # the marker text the Nebius poller maps to job_preempted (tests/test_nebius_spot.py)
    assert SIGNAL_INTERRUPTION in str(raised.value)
    if spot:
        assert env[preemption.NOTICE_ENV] == notice
        assert saved.read_text() == "ok", "the worker must not be killed before its save lands"
        value = _read(notice)
        assert value["source"] == "bootstrap"
        assert value["save_by"] == pytest.approx(
            value["received_at"] + bootstrap_preemption.SAVE_WINDOW_S
        )
        assert elapsed < bootstrap_preemption.WORKER_GRACE_S
    else:
        assert preemption.NOTICE_ENV not in env
        assert not os.path.exists(notice)
        assert not saved.exists()
        assert elapsed < 15


def test_stale_notice_is_cleared_and_only_the_first_signal_counts(tmp_path):
    path = tmp_path / "notice.json"
    path.write_text("{}")
    grace = bootstrap_preemption.PreemptionGrace(str(path))
    grace.arm({"job_spec_json": json.dumps({"gpu": {"spot": True}})}, {})
    assert grace.armed
    assert not path.exists(), "a stale notice would stop the new attempt at its first step"
    assert grace.teardown_deadline(10**12) == 10**12
    assert grace.on_signal()
    assert not grace.on_signal()
    assert grace.teardown_deadline(10**12) == grace.received_at + bootstrap_preemption.TEARDOWN_BY_S


def test_launcher_and_capsule_ship_the_grace():
    from flash.providers.nebius import bootstrap as nebius_bootstrap
    from flash.runtime_capsule.profiles import get_profile

    assert "'--stop-timeout','60'" in nebius_bootstrap.WORKER
    compile(nebius_bootstrap.WORKER, "launch", "exec")
    assert "bootstrap_preemption.py" in dict(get_profile("instance-bootstrap").sources).values()


def test_real_sigterm_reaches_emergency_exit(tmp_path):
    rank = tmp_path / "rank.py"
    rank.write_text(
        "import sys, time\n"
        "from flash.engine.worker.train.core.child import preemption\n"
        "with preemption.sigterm_records_notice(preemption.notice_path(), source='trainer_rank'):\n"
        "    print('ready', flush=True)\n"
        "    for step in range(1, 200):\n"
        "        time.sleep(0.05)\n"
        "        if preemption.requested():\n"
        "            print(f'emergency {step}', flush=True)\n"
        "            sys.exit(preemption.EMERGENCY_EXIT_CODE)\n"
    )
    env = {
        **os.environ,
        preemption.NOTICE_ENV: str(tmp_path / "notice.json"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    proc = subprocess.Popen([sys.executable, str(rank)], env=env, stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == preemption.EMERGENCY_EXIT_CODE
    assert out.startswith("emergency ")


@pytest.mark.parametrize("shutdown", [True, False])
def test_rank_with_sigterm_ignoring_data_workers_exits_after_fit(tmp_path, shutdown):
    """Persistent workers that ignore SIGTERM hang the rank's exit unless shut down first."""
    pytest.importorskip("torch")
    rank = tmp_path / "rank.py"
    rank.write_text(
        "import sys\n"
        "from torch.utils.data import DataLoader\n"
        "from flash.engine.worker.train.core.child import preemption\n"
        "loader = DataLoader(list(range(64)), batch_size=4, num_workers=2,\n"
        "    persistent_workers=True, prefetch_factor=2, multiprocessing_context='fork',\n"
        "    worker_init_fn=preemption.ignore_sigterm_in_data_worker)\n"
        "def fit():\n"
        "    for step, _ in enumerate(loader, 1):\n"
        "        if step == 3:\n"
        "            return  # fit_sft returns from inside the loop on its last step\n"
        "try:\n"
        "    fit()\n"
        "finally:\n"
        "    if sys.argv[1] == 'shutdown':\n"
        "        preemption.shutdown_data_workers(loader)\n"
        "print('fit returned', flush=True)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    proc = subprocess.Popen(
        [sys.executable, str(rank), "shutdown" if shutdown else "none"],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=30 if shutdown else 10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        assert not shutdown, "the rank must exit once its data workers are shut down"
        return
    assert shutdown, "without the shutdown the rank's exit is expected to hang"
    assert proc.returncode == 0
    assert out.strip() == "fit returned"


def test_data_worker_shutdown_is_a_no_op_without_worker_processes():
    """num_workers=0 keeps a single-process iterator with no _shutdown_workers."""
    torchdata = pytest.importorskip("torchdata.stateful_dataloader")
    from flash.engine.worker.train.core.child import preemption

    loader = torchdata.StatefulDataLoader(list(range(8)), batch_size=4, num_workers=0)
    assert len(list(loader)) == 2
    preemption.shutdown_data_workers(loader)
    preemption.shutdown_data_workers(object())
