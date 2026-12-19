import json
import sys
from argparse import Namespace

import pytest

from scripts import bench_spot_serve as bench
from scripts import compare_spot_serve as gate


@pytest.fixture
def runtime(monkeypatch):
    clock = Namespace(seconds=0, hits=4096)
    cuda = Namespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda: "synthetic",
        mem_get_info=lambda: (10, 100),
    )
    torch = Namespace(cuda=cuda, __version__="test", version=Namespace(cuda="13.0"))

    class Model:
        def __init__(self, enable_prefix_caching, **kwargs):
            self.enabled = enable_prefix_caching
            self.seen = set()
            cache = Namespace(
                enable_prefix_caching=self.enabled,
                block_size=128,
                num_gpu_blocks=2048,
                mamba_cache_mode="align",
            )
            self.llm_engine = Namespace(vllm_config=Namespace(cache_config=cache))

        def generate(self, prompts, sampling_params, use_tqdm, lora_request=None):
            outputs = []
            for prompt in prompts:
                row = prompt["prompt_token_ids"]
                prefix = tuple(row[:4096])
                hits = clock.hits if self.enabled and prefix in self.seen else 0
                out = Namespace(finish_reason="length", token_ids=row[: sampling_params.max_tokens])
                outputs.append(
                    Namespace(
                        finished=True,
                        prompt_token_ids=row,
                        outputs=[out],
                        num_cached_tokens=hits,
                        lora_request=lora_request,
                    )
                )
                self.seen.add(prefix)
            clock.seconds += 1 if hits else 2
            return outputs

    vllm = Namespace(LLM=Model, SamplingParams=Namespace, __version__="0.23.0")
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(bench, "time", Namespace(perf_counter=lambda: clock.seconds))
    monkeypatch.setattr(bench, "os", Namespace(environ={}))
    return clock


@pytest.fixture
def runs(runtime):
    return [
        bench.run(
            Namespace(
                arm=arm,
                model=next(iter(bench.REVISIONS)),
                cpu_smoke=False,
                seed=42,
                batches=[1, 2],
                repeats=2,
            )
        )
        for arm in ("baseline", "candidate")
    ]


def test_serving_requires_same_trained_adapter(runtime, tmp_path, monkeypatch):
    def request(name, index, path):
        assert path == str(tmp_path.resolve() / "adapter")
        return Namespace(lora_int_id=index)

    monkeypatch.setitem(sys.modules, "vllm.lora.request", Namespace(LoRARequest=request))
    identity = {"config_sha256": "a" * 64, "weights_sha256": "b" * 64}
    monkeypatch.setattr(bench, "checkpoint_identity", lambda *_: dict(identity))
    args = Namespace(
        model=next(iter(bench.REVISIONS)),
        arm="baseline",
        checkpoint=tmp_path,
        cpu_smoke=False,
        seed=42,
        batches=[1],
        repeats=2,
    )
    baseline = bench.run(args)
    args.arm = "candidate"
    assert gate.compare(baseline, bench.run(args))["adapter"] == identity
    identity["weights_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="workload arguments differ"):
        gate.compare(baseline, bench.run(args))


def test_missing_warm_cache_hit_identifies_failing_request(runtime):
    runtime.hits = 0
    args = Namespace(
        arm="candidate",
        model=next(iter(bench.REVISIONS)),
        cpu_smoke=False,
        seed=42,
        batches=[1],
        repeats=2,
    )
    with pytest.raises(RuntimeError, match=r"candidate shared_prefix batch=1 sample=0: request 0"):
        bench.run(args)


def test_partial_cache_hits_are_measured_not_assumed(runs):
    for sample in runs[1]["cases"][-1]["samples"]:
        sample.update(cached_tokens=6144, cached_tokens_by_request=[2048, 4096])
    assert gate.compare(*runs)["cases"][-1]["cached_tokens_per_request"] == 3072


def test_paired_accounting_uses_measured_time(runs):
    runs[1]["cases"][0]["samples"][1].update(seconds=1, output_tokens_s=999999)
    result = gate.compare(*runs, limit=0)
    assert result["ok"]
    assert len(result["cases"]) == 6
    first, last = result["cases"][0], result["cases"][-1]
    assert first["candidate_output_tokens_s"] == pytest.approx(256 / 3)
    assert first["speedup"] == pytest.approx(4 / 3)
    assert first["cached_tokens_per_request"] == 0
    assert last["speedup"] == 2
    assert last["cached_tokens_per_request"] == 4096


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("ok",), False),
        (("args", "arm"), "baseline"),
        (("args", "cpu_smoke"), True),
        (("args", "batches"), [1, 1]),
        (("args", "seed"), 43),
        (("engine", "settings", "enable_prefix_caching"), False),
        (("engine", "settings", "revision"), "main"),
        (("engine", "settings", "max_model_len"), 1024),
        (("engine", "cache", "enable_prefix_caching"), False),
        (("engine", "cache", "block_size"), 0),
        (("cases", -1, "samples", 0, "cached_tokens_by_request"), [4096, 0]),
        (("engine", "gpu"), "other"),
        (("engine", "vllm"), "other"),
        (("engine", "torch"), "other"),
        (("cases",), []),
        (("cases", 1, "batch"), 1),
        (("cases", 1, "samples"), []),
        (("cases", 0, "samples", 0, "cached_tokens"), 1),
        (("cases", -1, "samples", 0, "cached_tokens"), 0),
        (("cases", -1, "samples", 0, "cached_tokens"), 8193),
        (("cases", -1, "samples", 0, "seconds"), float("inf")),
        (("cases", -1, "samples", 0, "seconds"), True),
        (("cases", -1, "samples", 0, "seconds"), 0),
        (("cases", -1, "samples", 0, "output_tokens"), 64),
        (("cases", -1, "samples", 0, "completion_sha256"), "bad"),
        (("cases", -1, "samples", 0, "prompt_sha256"), "b" * 64),
    ],
)
def test_rejects_incomparable_or_incomplete_data(runs, path, value):
    field = runs[1]
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(
        ValueError, match=r"expected|invalid|incomplete|unexpected|differ|match|unsupported"
    ):
        gate.compare(*runs)


def test_does_not_accept_same_duplicate_in_both_runs(runs):
    for run in runs:
        run["cases"][0]["samples"][1] = run["cases"][0]["samples"][0]
    with pytest.raises(ValueError, match="prompt"):
        gate.compare(*runs)


def test_cli_distinguishes_drift_regression_and_bad_input(runs, tmp_path, capsys):
    paths = [tmp_path / "base.json", tmp_path / "candidate.json"]

    def call(limit):
        for path, run in zip(paths, runs, strict=True):
            path.write_text(json.dumps(run), encoding="utf-8")
        return gate.main([*map(str, paths), "--max-slowdown-pct", limit])

    sample = runs[1]["cases"][0]["samples"][1]
    sample["seconds"] = 3
    assert call("25") == 0
    capsys.readouterr()
    assert call("24") == 1
    assert json.loads(capsys.readouterr().out)["cases"][0]["regression"]
    sample["completion_sha256"] = "a" * 64
    assert call("25") == 1
    first = json.loads(capsys.readouterr().out)["cases"][0]
    assert first["completion_mismatch_samples"] == [2]
    assert first["speedup"] is None
    with pytest.raises(SystemExit) as exc:
        call("nan")
    assert exc.value.code == 2
