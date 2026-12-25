"""Pick the model that answers one router request.

With routing off or no scorer, the router's current model answers. Otherwise the candidates are
scored cheapest first and the first whose P(Y) reaches its threshold for the router's mode answers.
Any scorer failure, or the whole decision taking longer than ``SCORER_TIMEOUT_SECONDS``, falls back
to the current model: scoring never fails a request.
"""

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from flash.routing.prompt import scorer_messages, supports_text_routing
from flash.serving.src.routing.config import ModelRef, RouterConfig

logger = logging.getLogger(__name__)
SCORER_TIMEOUT_SECONDS = 1.5
SCORER_TOP_LOGPROBS = 20
POSITIVE_LABEL = "Y"
NEGATIVE_LABEL = "N"

# (scorer checkpoint id, chat messages) -> the scorer's OpenAI chat completion body.
ScoreCall = Callable[[str, list[dict[str, str]]], Awaitable[dict[str, Any]]]


@dataclass
class RoutingDecision:
    target: ModelRef
    reason: str
    mode: str
    round_id: str | None
    p: dict[str, float] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "p": dict(self.p),
            "mode": self.mode,
            "round_id": self.round_id,
            "reason": self.reason,
        }


def yes_probability(completion: dict[str, Any]) -> float:
    """P(Y) / (P(Y) + P(N)) over the first generated position's top logprobs."""
    choices = completion.get("choices") or []
    content = ((choices[0].get("logprobs") or {}).get("content") or []) if choices else []
    if not content:
        raise ValueError("scorer returned no logprobs")
    mass = {POSITIVE_LABEL: 0.0, NEGATIVE_LABEL: 0.0}
    for entry in content[0].get("top_logprobs") or []:
        token = str(entry.get("token", "")).strip()
        if token in mass:
            mass[token] += math.exp(float(entry["logprob"]))
    total = mass[POSITIVE_LABEL] + mass[NEGATIVE_LABEL]
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("scorer put no probability on Y or N")
    return mass[POSITIVE_LABEL] / total


def _scored_candidates(config: RouterConfig) -> list[ModelRef]:
    return sorted(
        (c for c in config.candidates if c.model in config.thresholds),
        key=lambda c: c.price_per_mtok,
    )


async def _first_accepted(
    config: RouterConfig, payload: dict[str, Any], score: ScoreCall, decision: RoutingDecision
) -> None:
    assert config.scorer_model is not None
    for candidate in _scored_candidates(config):
        messages = scorer_messages(candidate.model, config.current.model, payload)
        p = yes_probability(await score(config.scorer_model, messages))
        decision.p[candidate.model] = p
        if p >= config.thresholds[candidate.model]:
            decision.target = candidate
            decision.reason = "scorer_accepted"
            return


async def decide(
    config: RouterConfig,
    payload: dict[str, Any],
    score: ScoreCall,
    *,
    timeout_seconds: float | None = None,
) -> RoutingDecision:
    decision = RoutingDecision(
        target=config.current, reason="below_threshold", mode=config.mode, round_id=config.round_id
    )
    # Flag unsupported examples even during collection so they don't count toward training.
    if not supports_text_routing(payload):
        decision.reason = "unsupported_content"
        return decision
    if not config.enabled:
        decision.reason = "routing_disabled"
        return decision
    if config.scorer_model is None:
        decision.reason = "no_scorer"
        return decision
    try:
        async with asyncio.timeout(
            SCORER_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        ):
            await _first_accepted(config, payload, score, decision)
    except TimeoutError:
        decision.target, decision.reason = config.current, "scorer_timeout"
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("router_scorer_failed router=%s kind=%s", config.id, type(exc).__name__)
        decision.target, decision.reason = config.current, "scorer_error"
    return decision
