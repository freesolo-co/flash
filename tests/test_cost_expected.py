"""Expected charge vs cap, checked against measured runs. No network.

Every case is a real metered run from the 2026-12-03 training perf A/B (baseline arms, flags off,
so `main` behaviour) or the matching prod probes (T2). ``billable_s`` is the worker meter
(``training_timing.billable_train_s``); the charge is that x the rented card's rate, so comparing
seconds on the rented shape compares dollars without pinning today's rate card into the test.

SFT ``train_tokens`` are not in the run records; they are the profile token counts that reproduce
each run's recorded quote to the cent (9B 40 steps -> 906k, consistent with 35B-A3B 15 steps ->
340k = 906k x 15/40). The two prod SFT probes trained a tiny dataset whose quote barely depends on
tokens, so they use a nominal 50k.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from flash.cost import RunConfig, estimate_cost
from flash.cost import analytical as A
from flash.cost import expected as E

Q4, Q9, Q27, Q35 = (
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-35B-A3B",
)

# label, model, method, steps, rented gpu, sft train_tokens, metered billable seconds, old quote $
MEASURED = [
    ("sft9-base", Q9, "sft", 40, "H100", 906_341, 282.736, 0.53),
    ("sft9-base2", Q9, "sft", 40, "H100", 906_341, 268.514, 0.53),
    ("sft4-base", Q4, "sft", 40, "H100", 827_314, 214.465, 0.41),
    ("sft35-base", Q35, "sft", 15, "H200", 340_175, 226.096, 0.83),
    ("sft9-l40s", Q9, "sft", 40, "L40S", 878_777, 543.283, 0.32),
    ("sft4-l40s", Q4, "sft", 40, "L40S", 837_453, 388.048, 0.24),
    ("t2-modal-sft", Q9, "sft", 60, "L40S", 50_000, 256.499, 0.21),
    ("grpo9-base", Q9, "grpo", 15, "H100", None, 2632.669, 5.94),
    ("grpo9-base2", Q9, "grpo", 15, "H100", None, 2647.554, 5.94),
    ("grpo4-base", Q4, "grpo", 15, "H100", None, 2990.999, 5.21),
    ("grpo27-base", Q27, "grpo", 10, "B200", None, 3402.581, 8.54),
    ("t8-cold-a", Q9, "grpo", 3, "H100", None, 707.478, 1.30),
    ("t8-cold-b", Q9, "grpo", 3, "H100", None, 755.031, 1.30),
]

# L40S sft quotes were recorded before the measured L40S sft throughput cap (facts.py); that fix
# deliberately raised their cap, which before it under-ran both metered L40S runs.
# modal list $/GPU-hour when the MEASURED quotes were recorded (the table #1989 replaced); the
# quoting rate adds a fixed per-hour cpu/memory charge on top.
RECORDED_MODAL_LIST_RATES = {"L40S": 1.9512, "H100": 3.9492, "H200": 4.5396, "B200": 6.2496}

L40S_SFT_REPRICED = {"sft9-l40s", "sft4-l40s", "t2-modal-sft"}


def _config(model, method, steps, tokens):
    if method == "grpo":
        return RunConfig(model, "grpo", steps, completion_len=384, seq_len=1024, lora_rank=32)
    return RunConfig(
        model, "sft", steps, seq_len=1024, batch_size=32, lora_rank=32, train_tokens=tokens
    )


def _on_rented(config, gpu):
    # price the shape the run actually rented, so the comparison isolates the time model.
    rented = SimpleNamespace(gpu=gpu, provider="modal", gpu_count=1, hourly_usd=1.0, min_vram_gb=0)
    return estimate_cost(config, allocation=rented)


Q08B, Q9B = "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-9B-Base"
_DEV_GRPO = {"seq_len": 768, "group_size": 8, "completion_len": 384, "lora_rank": 16}
_DEV_SFT = {"seq_len": 1024, "train_tokens": 298_088, "lora_rank": 16}
_AB_GRPO = {"seq_len": 1024, "completion_len": 384, "lora_rank": 32}

# what the expected figure is fitted to: the shipped training code (sft and rl token budgets,
# rollout log-probs reused as old_log_prob). first the single-attempt dev-plane runs of 2026-12-04
# (short-answer logic env), then the 2026-12-03 A/B arms that ran shipped flags (sft_tok; rl_tok
# alone or all four rl flags). label, model, method, steps, rented gpu, cards, provider, RunConfig
# kwargs, metered billable seconds. docs/billing-calibration.md, "Expected charge refit 2026-12-04".
BRANCH_MEASURED = [
    ("dev-grpo-4b-spot", Q4, "grpo", 30, "H100", 1, "spot", dict(_DEV_GRPO, batch_size=4), 409.454),
    (
        "dev-grpo-9bb-modal-16",
        Q9B,
        "grpo",
        30,
        "RTX Pro 6000",
        1,
        "modal",
        dict(_DEV_GRPO, batch_size=2),
        390.624,
    ),
    (
        "dev-grpo-9bb-modal-64",
        Q9B,
        "grpo",
        30,
        "RTX Pro 6000",
        1,
        "modal",
        dict(_DEV_GRPO, batch_size=8),
        522.983,
    ),
    (
        "dev-grpo-9bb-spot-64",
        Q9B,
        "grpo",
        30,
        "H100",
        1,
        "spot",
        dict(_DEV_GRPO, batch_size=8),
        464.766,
    ),
    (
        "dev-grpo-9bb-spot-16",
        Q9B,
        "grpo",
        30,
        "H100",
        1,
        "spot",
        dict(_DEV_GRPO, batch_size=2),
        369.010,
    ),
    (
        "dev-grpo-35b-modal",
        Q35,
        "grpo",
        30,
        "H200",
        2,
        "modal",
        dict(_DEV_GRPO, batch_size=4),
        755.002,
    ),
    (
        "dev-grpo-27b-modal",
        Q27,
        "grpo",
        30,
        "B200",
        1,
        "modal",
        dict(_DEV_GRPO, batch_size=4),
        672.187,
    ),
    (
        "dev-grpo-27b-spot",
        Q27,
        "grpo",
        30,
        "B200",
        1,
        "spot",
        dict(_DEV_GRPO, batch_size=4),
        632.055,
    ),
    (
        "dev-sft-08bb-modal",
        Q08B,
        "sft",
        144,
        "H100",
        1,
        "modal",
        dict(_DEV_SFT, batch_size=8),
        135.666,
    ),
    (
        "dev-sft-08bb-spot",
        Q08B,
        "sft",
        144,
        "H200",
        1,
        "spot",
        dict(_DEV_SFT, batch_size=8),
        142.732,
    ),
    ("dev-sft-4b-modal", Q4, "sft", 144, "H100", 1, "modal", dict(_DEV_SFT, batch_size=8), 186.046),
    (
        "dev-sft-9bb-modal-72",
        Q9B,
        "sft",
        72,
        "H100",
        1,
        "modal",
        dict(_DEV_SFT, batch_size=16),
        199.298,
    ),
    (
        "dev-sft-9bb-modal-288",
        Q9B,
        "sft",
        288,
        "H100",
        1,
        "modal",
        dict(_DEV_SFT, batch_size=4),
        236.848,
    ),
    (
        "dev-sft-9bb-spot-72",
        Q9B,
        "sft",
        72,
        "H200",
        1,
        "spot",
        dict(_DEV_SFT, batch_size=16),
        164.693,
    ),
    (
        "dev-sft-9bb-spot-288",
        Q9B,
        "sft",
        288,
        "H200",
        1,
        "spot",
        dict(_DEV_SFT, batch_size=4),
        187.324,
    ),
    (
        "dev-sft-35b-modal",
        Q35,
        "sft",
        144,
        "H200",
        1,
        "modal",
        dict(_DEV_SFT, batch_size=8),
        278.229,
    ),
    (
        "dev-sft-27b-modal",
        Q27,
        "sft",
        144,
        "H100",
        1,
        "modal",
        dict(_DEV_SFT, batch_size=8),
        327.253,
    ),
    ("dev-sft-27b-spot", Q27, "sft", 144, "H200", 1, "spot", dict(_DEV_SFT, batch_size=8), 285.880),
    (
        "ab-sft9-tok4",
        Q9,
        "sft",
        40,
        "H100",
        1,
        "modal",
        {"seq_len": 1024, "batch_size": 32, "train_tokens": 906_341, "lora_rank": 32},
        235.859,
    ),
    (
        "ab-sft9-tok4-r2",
        Q9,
        "sft",
        40,
        "H100",
        1,
        "modal",
        {"seq_len": 1024, "batch_size": 32, "train_tokens": 906_341, "lora_rank": 32},
        224.002,
    ),
    (
        "ab-sft4-tok4",
        Q4,
        "sft",
        40,
        "H100",
        1,
        "modal",
        {"seq_len": 1024, "batch_size": 32, "train_tokens": 827_314, "lora_rank": 32},
        189.988,
    ),
    (
        "ab-sft35-tok4",
        Q35,
        "sft",
        15,
        "H200",
        1,
        "modal",
        {"seq_len": 1024, "batch_size": 32, "train_tokens": 340_175, "lora_rank": 32},
        158.97,
    ),
    ("ab-grpo9-tok4", Q9, "grpo", 15, "H100", 1, "modal", _AB_GRPO, 2214.853),
    ("ab-grpo9-all", Q9, "grpo", 15, "H100", 1, "modal", _AB_GRPO, 1791.811),
    ("ab-grpo4-tok4", Q4, "grpo", 15, "H100", 1, "modal", _AB_GRPO, 1584.519),
    ("ab-grpo4-all", Q4, "grpo", 15, "H100", 1, "modal", _AB_GRPO, 1483.194),
    ("ab-grpo27-all", Q27, "grpo", 10, "B200", 1, "modal", _AB_GRPO, 1466.287),
]


def _branch_estimate(case):
    _, model, method, steps, gpu, cards, provider, kwargs, _ = case
    rented = SimpleNamespace(
        gpu=gpu, provider=provider, gpu_count=cards, hourly_usd=1.0, min_vram_gb=0
    )
    return estimate_cost(RunConfig(model, method, steps, **kwargs), allocation=rented)


@pytest.mark.parametrize("case", BRANCH_MEASURED, ids=[case[0] for case in BRANCH_MEASURED])
def test_expected_lands_within_forty_percent_of_the_metered_charge(case):
    est = _branch_estimate(case)
    assert est.expected_train_seconds is not None
    ratio = est.expected_train_seconds / case[-1]
    assert 0.6 <= ratio <= 1.4, f"{case[0]}: expected/actual {ratio:.2f}"


def test_expected_is_centred_on_the_metered_charge():
    import statistics

    ratios = [_branch_estimate(c).expected_train_seconds / c[-1] for c in BRANCH_MEASURED]
    assert 0.9 <= statistics.median(ratios) <= 1.1
    assert statistics.mean(abs(r - 1) for r in ratios) < 0.2


@pytest.mark.parametrize("case", BRANCH_MEASURED, ids=[case[0] for case in BRANCH_MEASURED])
def test_cap_bounds_the_shipped_code_metered_charge(case):
    est = _branch_estimate(case)
    assert est.train_seconds >= case[-1], f"{case[0]}: cap {est.train_seconds:.0f}s"
    assert est.expected_train_seconds <= est.train_seconds


@pytest.mark.parametrize("case", MEASURED, ids=[case[0] for case in MEASURED])
def test_cap_bounds_the_metered_charge(case):
    label, model, method, steps, gpu, tokens, billable_s, _ = case
    est = _on_rented(_config(model, method, steps, tokens), gpu)
    assert est.train_seconds >= billable_s, f"{label}: cap {est.train_seconds:.0f}s"


@pytest.mark.parametrize("case", MEASURED, ids=[case[0] for case in MEASURED])
def test_cap_is_the_unchanged_quote_and_expected_never_exceeds_it(case):
    label, model, method, steps, gpu, tokens, _, old_quote = case
    config = _config(model, method, steps, tokens)
    est = _on_rented(config, gpu)
    assert est.expected_usd <= est.total_usd
    assert est.expected_train_seconds <= est.train_seconds
    # the recorded quote is the offline planned quote on the same (pinned or chosen) class at the
    # modal rate card; the cap must still be exactly that number.
    # recorded quotes were priced at the modal rate card in effect on 2026-12-03 (before #1989
    # refreshed it), so compare in that card's dollars: the check is about the time model.
    from flash.providers.core.base import get_gpu_info
    from flash.providers.core.registry import get_provider

    # the quoting rate is the gpu list price plus a fixed cpu/memory add-on; swap in the old list price.
    rate = (
        get_provider("modal").hourly_rate(gpu)
        - get_gpu_info(gpu).hourly_usd
        + RECORDED_MODAL_LIST_RATES[gpu]
    )
    if label in L40S_SFT_REPRICED:
        assert est.train_seconds / 3600 * rate > old_quote
        return
    assert est.train_seconds / 3600 * rate == pytest.approx(old_quote, abs=0.006)


def test_short_answer_grpo_stays_capped_and_is_overestimated():
    """Prod T2 9B GRPO (12 steps, unpinned -> RTX Pro 6000): metered $0.842 against $4.37 quoted.

    Its steps ran 64 s where the identical-looking A/B config ran 169 s on a faster card: the
    completions were far below the cap. A fitted completion fraction cannot see that, so expected
    still reads high here -- this pins the known limit rather than hiding it.
    """
    config = RunConfig(Q9, "grpo", 12, completion_len=384, seq_len=1024, lora_rank=32)
    est = _on_rented(config, "RTX Pro 6000")
    billable_s = 864.624
    assert est.train_seconds >= billable_s
    assert est.expected_train_seconds < 0.7 * est.train_seconds
    assert est.expected_train_seconds > 1.2 * billable_s


def test_spot_expected_uses_the_planned_class_tariff_not_the_costliest():
    from flash.providers.nebius.pricing import hourly_rate, quote_rate

    config = RunConfig(Q9, "grpo", 12, completion_len=384, seq_len=1024, provider="spot")
    est = estimate_cost(config)
    assert est.gpu_hourly_usd == pytest.approx(quote_rate())
    expected_rate = est.expected_usd / (est.expected_train_seconds / 3600) / est.gpu_count
    assert expected_rate == pytest.approx(min(quote_rate(), hourly_rate(est.gpu)))
    # prod T2 spot 9B GRPO: $0.2415 metered on RTX Pro 6000; the cap still bounds it.
    assert est.total_usd >= 0.2415


def test_grpo_expected_step_drops_the_caps_per_completion_floor():
    config = RunConfig(Q9, "grpo", 10, completion_len=384, seq_len=1024)
    capped = A.sharded_step_seconds(config, "H100", 1)
    expected = E._expected_rollout_step_seconds(config, "H100", 1)
    n = config.normalized()
    floor = A.step_floor_seconds("H100", n.batch_size * n.group_size)
    assert E.GRPO_EXPECTED_COMPLETION_FRACTION * (capped - floor) < expected < capped


def test_multi_card_grpo_expected_keeps_token_work():
    # the cap shards part of the floor across cards; subtracting the whole single-card floor
    # clamped token work to zero, so 64/128/384-token limits all quoted the same step.
    steps = [
        E._expected_rollout_step_seconds(
            RunConfig(Q4, "grpo", 10, completion_len=length, seq_len=1024, batch_size=64),
            "H100",
            2,
        )
        for length in (64, 128, 384)
    ]
    assert steps[0] < steps[1] < steps[2]


def test_grpo_expected_step_never_exceeds_the_capped_step():
    for completion_len in (8, 64, 384, 4096):
        config = RunConfig(Q27, "grpo", 10, completion_len=completion_len, seq_len=1024)
        capped = A.sharded_step_seconds(config, "B200", 1)
        assert E._expected_rollout_step_seconds(config, "B200", 1) <= capped


# custom DPO sessions on the dev plane, 2026-12-04 (30 steps): model, metered session seconds.
CUSTOM_MEASURED = [
    (Q08B, 311.0),
    (Q08B, 237.0),
    (Q4, 246.0),
    (Q4, 272.0),
    (Q9B, 305.0),
    (Q9B, 272.0),
    (Q35, 801.0),
    (Q27, 411.0),
    (Q27, 452.0),
]


def test_custom_expected_session_tracks_measured_sessions():
    import statistics

    ratios = [E.expected_custom_session_seconds(m, 30) / s for m, s in CUSTOM_MEASURED]
    assert all(0.6 <= r <= 1.4 for r in ratios), ratios
    assert 0.9 <= statistics.median(ratios) <= 1.1


def test_custom_estimate_carries_expected_clamped_to_the_cap():
    from flash.custom import billing

    spec = SimpleNamespace(
        model=Q9B,
        model_revision="",
        custom={"max_wall_seconds": 3600},
        train=SimpleNamespace(max_steps=30),
    )
    rented = SimpleNamespace(
        gpu="H100", provider="modal", gpu_count=1, hourly_usd=4.0, min_vram_gb=0
    )
    est = billing.estimate(spec, allocation=rented)
    assert est.total_usd == pytest.approx(4.0)
    assert 0 < est.expected_usd < est.total_usd
    assert est.expected_train_seconds == pytest.approx(E.expected_custom_session_seconds(Q9B, 30))
    spec.train.max_steps = 100_000
    est = billing.estimate(spec, allocation=rented)
    assert est.expected_train_seconds == 3600
    assert est.expected_usd == pytest.approx(est.total_usd)


def test_sft_expected_uses_measured_first_update():
    config = _config(Q9, "sft", 40, 906_341)
    est = _on_rented(config, "H100")
    gap = est.train_seconds - est.expected_train_seconds
    cap_first_update = A.first_update_seconds(config)
    # the cap's one-time term minus the measured one, less the extra per-step floor.
    assert gap == pytest.approx(
        cap_first_update
        - E.SFT_EXPECTED_FIRST_UPDATE_S
        - 40 * (E.SFT_EXPECTED_STEP_FLOOR_SECONDS - A.SFT_STEP_FLOOR_SECONDS)
    )


def test_expected_respects_the_wall_cap():
    capped = estimate_cost(RunConfig(Q9, "grpo", 100_000))
    assert capped.wall_capped
    assert capped.expected_train_seconds <= capped.train_seconds
    assert capped.expected_usd <= capped.total_usd


def test_breakdown_shows_expected_beside_the_cap():
    text = estimate_cost(RunConfig(Q9, "grpo", 15, completion_len=384)).breakdown()
    assert "Expected   : $" in text
    assert "TOTAL      : $" in text
    assert "final charge is metered" in text


def test_status_record_carries_expected_and_tolerates_its_absence():
    from flash.runner.lifecycle.state import RunStatus, _status_storage_dict
    from flash.runner.lifecycle.status import _run_status_from_json

    status = RunStatus(
        run_id="flash-1-abcdef01",
        state="queued",
        spec={},
        estimated_cost_usd=5.94,
        expected_cost_usd=3.76,
    )
    stored = _status_storage_dict(status)
    assert _run_status_from_json(stored).expected_cost_usd == 3.76
    stored.pop("expected_cost_usd")
    legacy = _run_status_from_json(stored)
    assert legacy.expected_cost_usd is None
    assert legacy.estimated_cost_usd == 5.94


def test_cli_shows_expected_beside_the_held_total(monkeypatch, capsys):
    from flash.cli.commands.ops import train
    from flash.cli.ui import render

    spec = SimpleNamespace(model=Q9, algorithm="grpo")
    for styled in (False, True):
        monkeypatch.setattr(render, "styled", lambda styled=styled: styled)
        train._print_server_cost({"estimated_cost_usd": 5.94, "expected_cost_usd": 3.76}, spec)
        out = capsys.readouterr().out
        assert "EXPECTED" in out
        assert "$3.76" in out
        assert "TOTAL" in out
        assert "$5.94" in out
        assert "final charge is metered" in out
        # an older server reports only the cap, rendered exactly as before.
        train._print_server_cost({"estimated_cost_usd": 5.94}, spec)
        out = capsys.readouterr().out
        assert "EXPECTED" not in out
        assert "final charge is metered" not in out
        assert "$5.94" in out


def test_live_run_cost_prefers_the_expected_figure():
    from flash.cli.ui.cost import run_cost

    live = {"state": "running", "cost_usd": 0.0, "estimated_cost_usd": 5.94}
    assert run_cost(live) == (5.94, True)
    assert run_cost({**live, "expected_cost_usd": 3.76}) == (3.76, True)
    # a settled charge always wins.
    assert run_cost({**live, "state": "done", "cost_usd": 3.24, "expected_cost_usd": 3.76}) == (
        3.24,
        False,
    )
