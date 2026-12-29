"""The quality/cost metrics of one routing round, computed from scored held-out requests.

Pure: no I/O. The result is the ``metrics`` JSON the backend stores verbatim and the console
renders. For every eval request each candidate has a judge verdict (``acceptable``: at least as
good as the current model's logged answer), an estimated cost, and the scorer's probability ``p``.
Routing at a threshold ``tau`` sends a request to the first candidate, cheapest first, whose
``p >= tau`` and otherwise to the current model. Quality is the fraction of requests whose routed
answer is acceptable; the current model counts as acceptable by definition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Minimum quality each mode keeps on the eval set while minimizing cost.
MODE_TARGETS = {"save": 0.93, "balanced": 0.97, "quality": 0.99}
TAU_GRID = tuple(round(step * 0.02, 2) for step in range(51))
# A threshold no probability reaches: the operating point that never routes away from current.
NEVER_TAU = 1.01
_EPS = 1e-9


@dataclass(frozen=True)
class CandidateOutcome:
    acceptable: bool
    usd: float
    p: float


@dataclass(frozen=True)
class EvalRow:
    """One held-out request: the current model's cost and each scored candidate's outcome.

    A candidate missing from ``candidates`` (its replay or score failed) is never routed to.
    """

    current_usd: float
    candidates: Mapping[str, CandidateOutcome]


def _route(row: EvalRow, order: Sequence[str], tau: float) -> str | None:
    for model in order:
        outcome = row.candidates.get(model)
        if outcome is not None and outcome.p >= tau:
            return model
    return None


def operating_point(
    rows: Sequence[EvalRow], *, current: str, order: Sequence[str], tau: float
) -> dict:
    """Quality, $/1k requests and traffic share of routing ``rows`` at shared threshold ``tau``."""
    counts = dict.fromkeys([current, *order], 0)
    good = 0
    usd = 0.0
    for row in rows:
        model = _route(row, order, tau)
        if model is None:
            counts[current] += 1
            good += 1
            usd += row.current_usd
        else:
            outcome = row.candidates[model]
            counts[model] += 1
            good += int(outcome.acceptable)
            usd += outcome.usd
    total = len(rows)
    return {
        "tau": tau,
        "quality": round(good / total, 6),
        "usd_per_1k_requests": round(usd / total * 1000, 6),
        "share": {model: round(count / total, 6) for model, count in counts.items()},
    }


def _pick_mode(points: Sequence[dict], target: float) -> dict:
    eligible = [point for point in points if point["quality"] >= target - _EPS]
    # Cheapest first; at equal cost the higher quality, then the stricter threshold.
    return min(eligible, key=lambda p: (p["usd_per_1k_requests"], -p["quality"], -p["tau"]))


def _oracle(rows: Sequence[EvalRow]) -> dict:
    usd = 0.0
    for row in rows:
        acceptable = [o.usd for o in row.candidates.values() if o.acceptable]
        usd += min([row.current_usd, *acceptable])
    return {"quality": 1.0, "usd_per_1k_requests": round(usd / len(rows) * 1000, 6)}


def compute_metrics(
    rows: Sequence[EvalRow],
    *,
    current: str,
    candidates: Sequence[str],
    acceptance: Mapping[str, tuple[int, int]],
    judge: str,
    taus: Sequence[float] = TAU_GRID,
) -> dict:
    """The round's ``metrics`` JSON.

    ``candidates`` is the routing order (cheapest first). ``acceptance`` maps each candidate to
    ``(acceptable, judged)`` counts over every judged request of the round. The modes share one
    threshold across candidates.
    """
    if not rows:
        raise ValueError("metrics need at least one scored eval request")
    order = list(candidates)
    curve = [
        operating_point(rows, current=current, order=order, tau=tau) for tau in sorted(set(taus))
    ]
    never = operating_point(rows, current=current, order=order, tau=NEVER_TAU)
    modes = {}
    for mode, target in MODE_TARGETS.items():
        point = _pick_mode([*curve, never], target)
        modes[mode] = {
            key: point[key] for key in ("tau", "quality", "usd_per_1k_requests", "share")
        }
    baseline_usd = sum(row.current_usd for row in rows) / len(rows) * 1000
    return {
        "baseline": {
            "model": current,
            "quality": 1.0,
            "usd_per_1k_requests": round(baseline_usd, 6),
        },
        "curve": curve,
        "modes": modes,
        "oracle": _oracle(rows),
        "candidates": [
            {
                "model": model,
                "acceptable_rate": round(good / judged, 6) if judged else 0.0,
                "n_judged": judged,
            }
            for model in order
            for good, judged in [acceptance.get(model, (0, 0))]
        ],
        "thresholds": {mode: dict.fromkeys(order, point["tau"]) for mode, point in modes.items()},
        "judge": judge,
        "n_eval": len(rows),
    }
