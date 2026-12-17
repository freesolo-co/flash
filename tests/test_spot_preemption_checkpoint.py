"""A Spot reclaim notice (SIGTERM) leads to one emergency SFT checkpoint, then a preemption requeue."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child import preemption
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.providers._lifecycle.bootstrapping import bootstrap
from flash.providers._lifecycle.bootstrapping import preemption as bootstrap_preemption


@pytest.fixture(autouse=True)
def _clean_signal_state():
    previous = signal.getsignal(signal.SIGTERM)
    preemption._reset_for_tests()
    yield
    signal.signal(signal.SIGTERM, previous)
    preemption._reset_for_tests()


@pytest.fixture
def notice(monkeypatch, tmp_path):
    path = str(tmp_path / "notice.json")
    monkeypatch.setenv(preemption.NOTICE_ENV, path)
    return path


def _sigterm_self():
    os.kill(os.getpid(), signal.SIGTERM)
    deadline = time.monotonic() + 5
    while not preemption._received.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)


def _stub_modules(monkeypatch, values):
    for name, attrs in values.items():
        for depth in range(1, len(name.split("."))):
            package = ".".join(name.split(".")[:depth])
            if package not in sys.modules:
                module = types.ModuleType(package)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, package, module)
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


def _fresh_import(monkeypatch, name):
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _NativeCheckpoint:
    """verl's CheckpointHandler: records saves; a hook can fire mid-save."""

    def __init__(self, **kwargs):
        self.saved = []
        self.during_save = None

    def save_checkpoint(self, step):
        if self.during_save is not None:
            self.during_save(step)
        self.saved.append(step)  # the write completes after the signal arrived
        return step


def _sft_modules(monkeypatch):
    _stub_modules(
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
    _fresh_import(monkeypatch, "flash.engine.worker.train.core.child.tracking")
    loop = _fresh_import(monkeypatch, "flash.engine.worker.train.sft.child.loop")
    trainer = _fresh_import(monkeypatch, "flash.engine.worker.train.sft.child.trainer")
    return loop, trainer


def _run_fit(monkeypatch, tmp_path, *, signal_at=None, save_at_steps=(10,), published=()):
    monkeypatch.delenv("FLASH_SPOT_CHECKPOINT_SECONDS", raising=False)
    loop, recipe = _sft_modules(monkeypatch)
    published_dir = tmp_path / "published"
    published_dir.mkdir(exist_ok=True)
    for step in published:
        (published_dir / f"step-{step}").touch()
    handler = recipe.FlashCheckpointHandler(
        runtime=RuntimeOptions(
            "sft",
            10,
            "ready",
            save_at_steps=save_at_steps,
            checkpoint_published_dir=str(published_dir),
        )
    )
    trained = []

    def train_batch(_trainer, batch, step):
        trained.append(step)
        if step == signal_at:
            _sigterm_self()  # the reclaim lands while this optimizer step is running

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
    return stopped.value.code, trained, handler


def test_notice_is_published_once_and_whole(tmp_path):
    path = str(tmp_path / "notice.json")
    assert preemption.write_notice(path, source="worker", save_window_s=5)
    assert not preemption.write_notice(path, source="trainer_rank")
    value = preemption.read_notice(path)
    assert value["source"] == "worker"
    assert value["save_by"] == pytest.approx(value["received_at"] + 5)
    assert os.listdir(tmp_path) == ["notice.json"], "the temporary file must not linger"


def test_sigterm_records_notice_instead_of_killing_and_restores_handler(notice):
    previous = signal.getsignal(signal.SIGTERM)
    with preemption.sigterm_records_notice(notice, source="worker"):
        _sigterm_self()
        assert preemption.received()
    assert preemption.read_notice(notice)["source"] == "worker"
    assert signal.getsignal(signal.SIGTERM) is previous


def test_without_notice_path_nothing_is_armed(monkeypatch):
    monkeypatch.delenv(preemption.NOTICE_ENV, raising=False)
    previous = signal.getsignal(signal.SIGTERM)
    with preemption.sigterm_records_notice(preemption.notice_path(), source="worker"):
        assert signal.getsignal(signal.SIGTERM) is previous
    assert preemption.requested(distributed=True) is False


def test_sigterm_during_training_step_saves_that_step_and_stops(notice, monkeypatch, tmp_path):
    code, trained, handler = _run_fit(monkeypatch, tmp_path, signal_at=3)
    assert code == preemption.EMERGENCY_EXIT_CODE
    assert trained == [1, 2, 3], "no step may start after the notice"
    assert handler.saved == [3]
    assert handler.last_saved_step == 3
    assert preemption.read_notice(notice)["source"] == "trainer_rank"


def test_notice_file_from_another_process_is_honoured(notice, monkeypatch, tmp_path):
    preemption.write_notice(notice, source="bootstrap")
    code, trained, handler = _run_fit(monkeypatch, tmp_path)
    assert code == preemption.EMERGENCY_EXIT_CODE
    assert trained == [1]
    assert handler.saved == [1]


def test_sigterm_during_a_save_lets_it_finish_without_a_second_save(notice, monkeypatch, tmp_path):
    monkeypatch.setattr(
        _NativeCheckpoint,
        "__init__",
        lambda self, **kw: (
            setattr(self, "saved", [])
            or setattr(self, "during_save", lambda step: step == 2 and _sigterm_self())
        ),
    )
    code, trained, handler = _run_fit(monkeypatch, tmp_path, save_at_steps=(2, 10))
    assert code == preemption.EMERGENCY_EXIT_CODE
    assert trained == [1, 2]
    # the interrupted save ran to completion and is the emergency checkpoint; nothing re-saved
    assert handler.saved == [2]


def test_expired_notice_keeps_the_previous_checkpoint(notice, monkeypatch, tmp_path):
    preemption.write_notice(notice, source="bootstrap", save_window_s=-1)
    code, trained, handler = _run_fit(monkeypatch, tmp_path)
    assert code == preemption.EMERGENCY_EXIT_CODE
    assert trained == [1]
    assert handler.saved == []


@pytest.mark.parametrize(("published", "saved"), [((), [2]), ((2,), [2, 3])])
def test_emergency_save_never_rotates_away_an_unpublished_required_step(
    notice, monkeypatch, tmp_path, published, saved
):
    code, _trained, handler = _run_fit(
        monkeypatch, tmp_path, signal_at=3, save_at_steps=(2, 10), published=published
    )
    assert code == preemption.EMERGENCY_EXIT_CODE
    assert handler.saved == saved


def test_data_workers_ignore_sigterm_only_on_spot(notice, monkeypatch):
    _loop, recipe = _sft_modules(monkeypatch)
    captured = {}

    class Loader:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(recipe, "StatefulDataLoader", Loader)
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
    assert captured["worker_init_fn"] is preemption.ignore_sigterm_in_data_worker
    monkeypatch.delenv(preemption.NOTICE_ENV)
    recipe.FlashSFTTrainer._build_dataloader(owner)
    assert captured["worker_init_fn"] is None


def _spot_context(worker_context, monkeypatch, *, spot=True):
    spec = SimpleNamespace(gpu=SimpleNamespace(spot=spot), model="org/model", model_revision="r")
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, spec=spec))
    return worker_context


def test_worker_survives_sigterm_and_reports_preemption(notice, worker_context, monkeypatch):
    from flash.engine.worker.perf import RetriableInfraError
    from flash.engine.worker.train.entry import sft_train

    context = _spot_context(worker_context, monkeypatch)

    def child_exits_after_notice():
        with sft_train._spot_preemption_guard(context=context):
            _sigterm_self()  # the parent keeps running to upload the emergency save
            raise RuntimeError("verl SFT subprocess exited with status 1")

    with pytest.raises(RetriableInfraError, match="spot preemption notice") as raised:
        child_exits_after_notice()
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert preemption.read_notice(notice)["source"] == "worker"


def test_worker_failure_without_notice_is_unchanged(notice, worker_context, monkeypatch):
    from flash.engine.worker.train.entry import sft_train

    def child_fails(context):
        with sft_train._spot_preemption_guard(context=context):
            raise RuntimeError("exited with status 1")

    with pytest.raises(RuntimeError, match="exited with status 1") as raised:
        child_fails(_spot_context(worker_context, monkeypatch))
    assert type(raised.value) is RuntimeError
    preemption.write_notice(notice, source="bootstrap")
    with pytest.raises(RuntimeError, match="exited with status 1") as raised:
        child_fails(_spot_context(worker_context, monkeypatch, spot=False))
    assert type(raised.value) is RuntimeError


def test_spot_child_env_carries_the_notice_path(notice, worker_context, monkeypatch):
    from flash.engine.worker.train.entry import sft_train

    env = sft_train._build_verl_child_env(
        wandb_enabled=False, context=_spot_context(worker_context, monkeypatch)
    )
    assert env[preemption.NOTICE_ENV] == notice
    env = sft_train._build_verl_child_env(
        wandb_enabled=False, context=_spot_context(worker_context, monkeypatch, spot=False)
    )
    assert preemption.NOTICE_ENV not in env


def test_watcher_persists_the_emergency_step_for_resume(
    notice, worker_context, monkeypatch, tmp_path
):
    """The emergency save is uploaded as resume state first, without the slow adapter export."""
    import flash.engine.worker.io.artifacts as worker
    from flash.engine.worker.train.entry import sft_train

    publication = worker

    context = _spot_context(worker_context, monkeypatch)
    local_dir = tmp_path / "checkpoints"
    (local_dir / "global_step_7" / "actor").mkdir(parents=True)
    (local_dir / "global_step_7" / "actor" / "model.pt").write_bytes(b"lora")
    (local_dir / "latest_checkpointed_iteration.txt").write_text("7")
    uploaded = []

    def upload(step, checkpoint, **kwargs):
        uploaded.append((step, Path(checkpoint, "actor", "model.pt").read_bytes()))
        return publication.PublicationResult(resume=publication.ArtifactCommit("c", "r"))

    monkeypatch.setattr(worker, "upload_resume_checkpoint", upload)
    exported = []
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
        context=context,
    )
    watcher.start()
    watcher.stop(require_complete=False)
    assert uploaded == [(7, b"lora")]
    assert exported == []


def test_resume_selects_emergency_checkpoint_only_once_committed(
    worker_context, monkeypatch, tmp_path, request
):
    """An upload cut off by the VM's death never commits; the previous checkpoint stays current."""
    import flash.engine.worker.io.artifacts as worker
    import flash.engine.worker.io.heartbeat as heartbeat
    from flash.artifacts import api
    from tests.test_azure_artifacts import MemoryContainer

    container = MemoryContainer()

    class Opened:
        def __init__(self, token=None):
            pass

        def __enter__(self):
            return container

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(api, "open_container", Opened)
    run = f"flash-emergency-{os.getpid()}"
    resume_root = Path("/tmp/resume/sft", run)
    shutil.rmtree(resume_root, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(resume_root, ignore_errors=True))
    monkeypatch.setattr(
        worker_context,
        "config",
        replace(
            worker_context.config, hf_repo="Freesolo-Co/flashrun-test", phase="sft", run_id=run
        ),
    )
    monkeypatch.setattr(worker, "artifact_api", api.ArtifactStore)
    monkeypatch.setattr(heartbeat, "heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_report_publication", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_sleep_with_artifact_deadline", lambda *a, **k: False)

    def checkpoint(step):
        path = tmp_path / f"global_step_{step}"
        path.mkdir(exist_ok=True)
        (path / "model.pt").write_bytes(f"state-{step}".encode())
        return str(path)

    assert worker.upload_resume_checkpoint(5, checkpoint(5), context=worker_context).resume
    container.fail_object = True  # the VM dies mid-upload of the emergency step
    assert worker.upload_resume_checkpoint(7, checkpoint(7), context=worker_context).resume is None
    resumed = worker.resume_checkpoint(context=worker_context)
    assert resumed.endswith("checkpoint-5")
    container.fail_object = False  # the emergency upload finished inside the grace
    assert worker.upload_resume_checkpoint(7, checkpoint(7), context=worker_context).resume
    resumed = worker.resume_checkpoint(context=worker_context)
    assert resumed.endswith("checkpoint-7")
    assert Path(resumed, "model.pt").read_bytes() == b"state-7"


# --------------------------------------------------------------------------------------------
# bootstrap: the container's PID 1 opens the grace and still reports a preemption
# --------------------------------------------------------------------------------------------

_WORKER = """
import os, sys, time
notice, saved = sys.argv[1], sys.argv[2]
print("worker training", flush=True)
while not os.path.exists(notice):
    time.sleep(0.05)
time.sleep(0.3)  # save + upload the emergency checkpoint
open(saved, "w").write("ok")
"""


def _bootstrap_run(monkeypatch, tmp_path, *, spot, signals=1):
    monkeypatch.setattr(bootstrap, "_code_dir", lambda payload: str(tmp_path))
    monkeypatch.setattr(bootstrap, "_start_console_uploader", lambda *a: (object(), object()))
    monkeypatch.setattr(bootstrap, "_stop_upload_process", lambda *a: True)
    monkeypatch.setattr(bootstrap, "_upload_console_tail_bounded", lambda *a: True)
    monkeypatch.chdir(tmp_path)
    notice = str(tmp_path / "notice.json")
    saved = tmp_path / "saved"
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
    timers = [
        threading.Timer(0.5 + 0.1 * index, os.kill, (os.getpid(), signal.SIGTERM))
        for index in range(signals)
    ]
    for timer in timers:
        timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(bootstrap.WorkerInterrupted) as raised:
            bootstrap.run_mode(payload, env, "sft", time.time() + 300)
    finally:
        for timer in timers:
            timer.cancel()
    return raised.value, env, notice, saved, time.monotonic() - started


def test_spot_bootstrap_lets_worker_finish_its_emergency_checkpoint(monkeypatch, tmp_path):
    from flash.providers._lifecycle.instances.poll_instance import SIGNAL_INTERRUPTION

    error, env, notice, saved, elapsed = _bootstrap_run(monkeypatch, tmp_path, spot=True, signals=2)
    assert env[bootstrap_preemption.NOTICE_ENV] == notice
    assert saved.read_text() == "ok", "the worker must not be killed before its save lands"
    value = json.loads(Path(notice).read_text())
    assert value["source"] == "bootstrap"
    assert value["save_by"] == pytest.approx(
        value["received_at"] + bootstrap_preemption.SAVE_WINDOW_S
    )
    assert elapsed < bootstrap_preemption.WORKER_GRACE_S
    # the marker text the Nebius poller maps to job_preempted (tests/test_nebius_spot.py)
    assert SIGNAL_INTERRUPTION in str(error)


def test_on_demand_bootstrap_keeps_immediate_teardown(monkeypatch, tmp_path):
    _error, env, notice, saved, elapsed = _bootstrap_run(monkeypatch, tmp_path, spot=False)
    assert bootstrap_preemption.NOTICE_ENV not in env
    assert not os.path.exists(notice)
    assert not saved.exists()
    assert elapsed < 15


def test_arm_clears_a_stale_notice(tmp_path):
    path = tmp_path / "notice.json"
    path.write_text("{}")
    grace = bootstrap_preemption.PreemptionGrace(str(path))
    env = {}
    grace.arm({"job_spec_json": json.dumps({"gpu": {"spot": True}})}, env)
    assert grace.armed
    assert not path.exists()
    assert grace.worker_deadline() is None
    assert grace.on_signal()
    assert not grace.on_signal()
    assert grace.worker_deadline() == grace.received_at + bootstrap_preemption.WORKER_GRACE_S
    assert grace.teardown_deadline(10**12) == grace.received_at + bootstrap_preemption.TEARDOWN_BY_S


def test_bootstrap_and_trainer_agree_on_the_notice_contract():
    assert bootstrap_preemption.NOTICE_ENV == preemption.NOTICE_ENV
    assert bootstrap_preemption.SAVE_WINDOW_S <= preemption.DEFAULT_SAVE_WINDOW_S
    # torchrun SIGKILLs ranks 30 s after its own SIGTERM; Nebius stops the VM at 60 s.
    assert bootstrap_preemption.SAVE_WINDOW_S < 30
    assert bootstrap_preemption.WORKER_GRACE_S < bootstrap_preemption.TEARDOWN_BY_S < 60


def test_nebius_launcher_lets_the_vm_clock_bound_the_container_stop():
    from flash.providers.nebius import bootstrap as nebius_bootstrap

    assert "'--stop-timeout','60'" in nebius_bootstrap.WORKER
    compile(nebius_bootstrap.WORKER, "launch", "exec")


def test_capsule_ships_the_preemption_module():
    from flash.runtime_capsule.profiles import get_profile

    members = dict(get_profile("instance-bootstrap").sources).values()
    assert "bootstrap_preemption.py" in members


def test_real_sigterm_tree_reaches_emergency_exit(tmp_path):
    """End to end in subprocesses: worker parent -> trainer rank, both signalled like a cgroup stop."""
    rank = tmp_path / "rank.py"
    rank.write_text(
        "import sys, time\n"
        "from flash.engine.worker.train.core.child import preemption\n"
        "with preemption.sigterm_records_notice(preemption.notice_path(), source='trainer_rank'):\n"
        "    print('ready', flush=True)\n"
        "    for step in range(1, 200):\n"
        "        time.sleep(0.05)\n"
        "        if preemption.requested(distributed=True):\n"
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
