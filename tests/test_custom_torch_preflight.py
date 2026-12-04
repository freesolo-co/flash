"""A controller without torch hears it before a GPU is rented, not after the model loads.

Regression: a controller environment without torch (no `freesolo-flash[custom]`) submitted, waited
for a Modal GPU and model load, then died in `make_dpo_loss` with a bare ModuleNotFoundError.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_warns_without_torch(monkeypatch, capsys):
    from flash.custom import controller

    monkeypatch.setattr(controller.importlib.util, "find_spec", lambda name: None)
    controller._warn_without_torch()
    err = capsys.readouterr().err
    assert "torch is not installed" in err
    assert "pip install 'freesolo-flash[custom]'" in err


def test_silent_with_torch(monkeypatch, capsys):
    from flash.custom import controller

    monkeypatch.setattr(controller.importlib.util, "find_spec", lambda name: object())
    controller._warn_without_torch()
    assert capsys.readouterr().err == ""


def test_warning_comes_before_the_run_is_submitted(tmp_path, monkeypatch):
    from flash.cli.commands.ops.train import cmd_train
    from flash.custom import controller

    (tmp_path / "algorithm.py").write_text("def main(client):\n    pass\n")
    config = tmp_path / "run.toml"
    config.write_text(
        'project = "11111111-1111-4111-8111-111111111111"\n'
        'model = "Qwen/Qwen3.5-9B"\nalgorithm = "custom"\n'
        '[environment]\nid = "acme/support/answers"\n[custom]\nfile = "algorithm.py"\n'
    )
    api = Mock(timeout=60)
    api.create_run.return_value = {"run_id": "new-custom-run"}
    api.health.return_value = {"capabilities": ["custom_training_v1"]}
    order: list[str] = []
    monkeypatch.setattr(controller, "_warn_without_torch", lambda: order.append("warn"))
    submit = controller.submit_custom

    def recording_submit(*args, **kwargs):
        order.append("submit")
        return submit(*args, **kwargs)

    monkeypatch.setattr(controller, "submit_custom", recording_submit)
    monkeypatch.setattr(controller, "client_from_config", lambda: api)
    monkeypatch.setattr(controller, "connect", lambda *a, **k: Mock())
    monkeypatch.setattr("flash.cli.commands.ops.runs._follow_run", lambda *a: 0)
    args = SimpleNamespace(
        config=str(config),
        cost=False,
        dry_run=False,
        background=False,
        overrides=[],
        extra_configs=[],
    )
    assert cmd_train(args) == 0
    assert order == ["warn", "submit"]


def test_starter_loss_without_torch_says_how_to_install(monkeypatch):
    from flash.custom.starter import make_dpo_loss

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"freesolo-flash\[custom\]"):
        make_dpo_loss([[0.0]], [1])
