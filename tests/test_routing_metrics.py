"""The routing round's metrics JSON: a pure function of scored held-out requests."""

import pytest

from flash.routing.metrics import (
    MODE_TARGETS,
    NEVER_TAU,
    TAU_GRID,
    CandidateOutcome,
    EvalRow,
    compute_metrics,
    operating_point,
)


def _row(current_usd, **candidates):
    return EvalRow(
        current_usd=current_usd,
        candidates={
            model: CandidateOutcome(acceptable=ok, usd=usd, p=p)
            for model, (ok, usd, p) in candidates.items()
        },
    )


def _metrics(rows, order=("small", "mid"), acceptance=None):
    return compute_metrics(
        rows,
        current="big",
        candidates=list(order),
        acceptance={"small": (3, 4), "mid": (1, 2)} if acceptance is None else acceptance,
        judge="judge-model",
    )


def test_operating_point_routes_to_first_candidate_cheapest_first_above_tau():
    rows = [
        _row(1.0, small=(True, 0.1, 0.9), mid=(True, 0.5, 0.95)),
        _row(1.0, small=(False, 0.1, 0.3), mid=(True, 0.5, 0.8)),
        _row(1.0, small=(False, 0.1, 0.2), mid=(False, 0.5, 0.1)),
        _row(1.0, small=(True, 0.1, 0.6)),
    ]
    point = operating_point(rows, current="big", order=["small", "mid"], tau=0.5)
    # row1 -> small (ok), row2 -> mid (ok), row3 -> big, row4 -> small (ok)
    assert point == {
        "tau": 0.5,
        "quality": 1.0,
        "usd_per_1k_requests": pytest.approx((0.1 + 0.5 + 1.0 + 0.1) / 4 * 1000),
        "share": {"big": 0.25, "small": 0.5, "mid": 0.25},
    }
    strict = operating_point(rows, current="big", order=["small", "mid"], tau=0.85)
    assert strict["share"] == {"big": 0.75, "small": 0.25, "mid": 0.0}
    loose = operating_point(rows, current="big", order=["small", "mid"], tau=0.0)
    # everything goes to small: rows 2 and 3 are unacceptable there
    assert loose["quality"] == 0.5
    assert loose["share"] == {"big": 0.0, "small": 1.0, "mid": 0.0}


def test_metrics_shape_matches_the_contract():
    rows = [_row(2.0, small=(True, 0.2, 0.9), mid=(True, 1.0, 0.9)) for _ in range(10)]
    metrics = _metrics(rows)
    assert set(metrics) == {
        "baseline",
        "curve",
        "modes",
        "oracle",
        "candidates",
        "thresholds",
        "judge",
        "n_eval",
    }
    assert metrics["baseline"] == {"model": "big", "quality": 1.0, "usd_per_1k_requests": 2000.0}
    assert [point["tau"] for point in metrics["curve"]] == list(TAU_GRID)
    for point in metrics["curve"]:
        assert set(point) == {"tau", "quality", "usd_per_1k_requests", "share"}
        assert set(point["share"]) == {"big", "small", "mid"}
        assert sum(point["share"].values()) == pytest.approx(1.0)
    assert set(metrics["modes"]) == set(MODE_TARGETS)
    for mode in metrics["modes"].values():
        assert set(mode) == {"tau", "quality", "usd_per_1k_requests", "share"}
    assert metrics["oracle"] == {"quality": 1.0, "usd_per_1k_requests": 200.0}
    assert metrics["candidates"] == [
        {"model": "small", "acceptable_rate": 0.75, "n_judged": 4},
        {"model": "mid", "acceptable_rate": 0.5, "n_judged": 2},
    ]
    assert metrics["thresholds"] == {
        mode: {"small": point["tau"], "mid": point["tau"]}
        for mode, point in metrics["modes"].items()
    }
    assert metrics["judge"] == "judge-model"
    assert metrics["n_eval"] == 10


def test_modes_pick_the_cheapest_point_meeting_each_quality_target():
    # 100 requests; the scorer is informative: acceptable rows score high.
    rows = []
    for index in range(100):
        ok = index >= 6  # 94 acceptable on small
        p = 0.9 if ok else 0.1
        if index in (6, 7, 8, 9):  # four acceptable rows the scorer is unsure about
            p = 0.4
        if index in (0, 1, 2):  # three unacceptable rows the scorer wrongly likes
            p = 0.7
        rows.append(_row(1.0, small=(ok, 0.1, p)))
    metrics = _metrics(rows, order=("small",), acceptance={"small": (94, 100)})
    modes = metrics["modes"]
    # quality >= 0.99 forbids the 3 wrong-but-liked rows: tau above 0.7. Every such tau costs the
    # same, and the tie goes to the strictest threshold.
    assert modes["quality"]["tau"] == 0.9
    assert modes["quality"]["quality"] == 1.0
    # >= 0.97 (and >= 0.93) allow the 3 mistakes (quality .97): tau just above 0.4 or below
    assert modes["balanced"]["quality"] >= 0.97
    assert modes["balanced"]["usd_per_1k_requests"] < modes["quality"]["usd_per_1k_requests"]
    assert modes["save"]["usd_per_1k_requests"] <= modes["balanced"]["usd_per_1k_requests"]
    assert modes["save"]["quality"] >= 0.93
    for mode, target in MODE_TARGETS.items():
        point = modes[mode]
        cheaper = [
            p
            for p in metrics["curve"]
            if p["quality"] >= target and p["usd_per_1k_requests"] < point["usd_per_1k_requests"]
        ]
        assert cheaper == []


def test_a_target_no_threshold_meets_falls_back_to_never_routing():
    rows = [_row(1.0, small=(False, 0.1, 1.0)) for _ in range(5)]
    metrics = _metrics(rows, order=("small",), acceptance={"small": (0, 5)})
    for mode in metrics["modes"].values():
        assert mode["tau"] == NEVER_TAU
        assert mode["quality"] == 1.0
        assert mode["share"] == {"big": 1.0, "small": 0.0}
    assert metrics["thresholds"]["save"] == {"small": NEVER_TAU}
    assert metrics["oracle"]["usd_per_1k_requests"] == 1000.0


def test_candidates_missing_on_a_row_are_never_routed_to():
    rows = [_row(1.0), _row(1.0, small=(True, 0.1, 1.0))]
    point = operating_point(rows, current="big", order=["small"], tau=0.0)
    assert point["share"] == {"big": 0.5, "small": 0.5}
    assert point["quality"] == 1.0


def test_unjudged_candidates_report_zero_rate_and_metrics_need_rows():
    rows = [_row(1.0, small=(True, 0.1, 0.5))]
    metrics = _metrics(rows, order=("small",), acceptance={})
    assert metrics["candidates"] == [{"model": "small", "acceptable_rate": 0.0, "n_judged": 0}]
    with pytest.raises(ValueError, match="at least one"):
        _metrics([])


def test_oracle_takes_the_cheapest_acceptable_answer_per_request():
    rows = [
        _row(1.0, small=(False, 0.1, 0), mid=(True, 0.4, 0)),
        _row(1.0, small=(True, 0.1, 0), mid=(True, 0.4, 0)),
        _row(0.05, small=(True, 0.1, 0)),  # current is cheaper than any candidate
    ]
    assert _metrics(rows)["oracle"] == {
        "quality": 1.0,
        "usd_per_1k_requests": pytest.approx((0.4 + 0.1 + 0.05) / 3 * 1000),
    }
