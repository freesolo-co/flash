import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts import benchmark_gdn_packing as bench


def test_cpu_smoke_checks_both_paths_without_timing(monkeypatch, capsys):
    calls = []
    repeat = torch.repeat_interleave

    def track(*args, **kwargs):
        calls.append(kwargs.get("output_size"))
        return repeat(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", track)
    monkeypatch.setattr(bench, "_measure", lambda *_: pytest.fail("timed CPU smoke"))
    with torch.device("meta"):
        bench.main(["--cpu-smoke"])
    report = json.loads(capsys.readouterr().out)
    assert report["device"] == "cpu"
    assert set(report["cases"]) == {"short", "long", "ragged"}
    assert calls == [16384, None] * 3
    for case in report["cases"].values():
        assert case["parity"]
        assert "per_call" not in case


def test_mismatch_aborts_before_reporting(monkeypatch, capsys):
    monkeypatch.setattr(bench, "_gdn_seq_idx", lambda *inputs: bench._parent(*inputs) + 1)
    with pytest.raises(AssertionError):
        bench.main(["--cpu-smoke"])
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "argv", [[], ["--warmup", "0"], ["--repetitions", "1"], ["--iterations", "0"]]
)
def test_no_implicit_cpu_timing_or_empty_samples(monkeypatch, argv, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        bench.main(argv)
    assert exc.value.code == 2
    assert ("require positive" if argv else "CUDA required") in capsys.readouterr().err


def test_warmup_and_alternating_synchronized_batches(monkeypatch):
    calls = []
    events = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            events.append(self)

        def record(self):
            self.ready = False

        def synchronize(self):
            self.ready = True
            calls.append("|")

        def elapsed_time(self, end):
            assert [self, end] == events
            assert end.ready
            return 0.5

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(bench, "_parent", lambda: calls.append("a"))
    monkeypatch.setattr(bench, "_gdn_seq_idx", lambda: calls.append("b"))
    result = bench._measure((), SimpleNamespace(warmup=1, repetitions=2, iterations=2))
    assert "".join(calls) == "ab|aa|bb|bb|aa|"
    for metrics in result.values():
        assert metrics["device_us"] == {"median": 250, "samples": [250, 250]}
        assert len(metrics["wall_us"]["samples"]) == 2
