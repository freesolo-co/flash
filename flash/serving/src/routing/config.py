"""Router ids and the serving view of a router's configuration (backend internal resolve)."""

import math
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

ROUTER_PREFIX = "router/"
FREESOLO_PROVIDER = "freesolo"
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


def router_slug(model_id: object) -> str | None:
    """The slug of a ``router/<slug>`` model id, or None for any other model id."""
    if not isinstance(model_id, str) or not model_id.startswith(ROUTER_PREFIX):
        return None
    slug = model_id[len(ROUTER_PREFIX) :]
    # A run named "router" still owns its permanent checkpoint ids. The backend
    # also reserves noncanonical numeric step suffixes (e.g. step-01).
    if slug == "final" or re.fullmatch(r"step-[0-9]+", slug):
        return None
    return slug if _SLUG_RE.fullmatch(slug) else None


def is_router_model_id(model_id: object) -> bool:
    return router_slug(model_id) is not None


def _price(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float) and math.isfinite(value) and value >= 0:
        return float(value)
    raise ValueError("model price must be a non-negative number or null")


@dataclass(frozen=True)
class ModelRef:
    provider: str
    model: str
    input_usd_per_mtok: float | None = None
    output_usd_per_mtok: float | None = None

    @classmethod
    def from_json(cls, value: Any) -> "ModelRef":
        if not isinstance(value, dict):
            raise ValueError("model ref must be an object")
        provider, model = value.get("provider"), value.get("model")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("model ref provider is required")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model ref model is required")
        return cls(
            provider=provider.strip().lower(),
            model=model.strip(),
            input_usd_per_mtok=_price(value.get("input_usd_per_mtok")),
            output_usd_per_mtok=_price(value.get("output_usd_per_mtok")),
        )

    @property
    def is_freesolo(self) -> bool:
        return self.provider == FREESOLO_PROVIDER

    @property
    def label(self) -> str:
        """The ``X-Freesolo-Routed-Model`` value: ``<provider>:<model>``."""
        # Model ids are user-supplied and can contain Unicode or control characters.
        return f"{quote(self.provider)}:{quote(self.model, safe='/:@+')}"

    @property
    def price_per_mtok(self) -> float:
        """Ordering key for "cheapest first"; an unpriced model sorts last."""
        if self.input_usd_per_mtok is None and self.output_usd_per_mtok is None:
            return math.inf
        return (self.input_usd_per_mtok or 0.0) + (self.output_usd_per_mtok or 0.0)

    def cost_micro_usd(
        self, prompt_tokens: int | None, completion_tokens: int | None
    ) -> int | None:
        """Estimated cost: tokens x USD per million tokens is exactly micro-USD."""
        if prompt_tokens is None or completion_tokens is None:
            return None
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return round(
            prompt_tokens * self.input_usd_per_mtok + completion_tokens * self.output_usd_per_mtok
        )


@dataclass(frozen=True)
class RouterConfig:
    id: str
    slug: str
    org_id: str
    current: ModelRef
    candidates: tuple[ModelRef, ...] = ()
    enabled: bool = False
    mode: str = "balanced"
    scorer_model: str | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    round_id: str | None = None

    @classmethod
    def from_json(cls, body: Any, *, org_id: str) -> "RouterConfig":
        if not isinstance(body, dict):
            raise ValueError("router config must be an object")
        router_id, slug = body.get("id"), body.get("slug")
        if not isinstance(router_id, str) or not router_id:
            raise ValueError("router id is required")
        if not isinstance(slug, str) or not slug:
            raise ValueError("router slug is required")
        candidates = body.get("candidates") or []
        if not isinstance(candidates, list):
            raise ValueError("router candidates must be a list")
        thresholds = body.get("thresholds") or {}
        if not isinstance(thresholds, dict):
            raise ValueError("router thresholds must be an object")
        scorer_model = body.get("scorer_model")
        round_id = body.get("round_id")
        mode = body.get("mode")
        return cls(
            id=router_id,
            slug=slug,
            org_id=org_id,
            current=ModelRef.from_json(body.get("current")),
            candidates=tuple(ModelRef.from_json(candidate) for candidate in candidates),
            enabled=body.get("enabled") is True,
            mode=mode if isinstance(mode, str) and mode else "balanced",
            scorer_model=scorer_model if isinstance(scorer_model, str) and scorer_model else None,
            thresholds={
                str(model): float(tau)
                for model, tau in thresholds.items()
                if isinstance(tau, int | float) and not isinstance(tau, bool) and math.isfinite(tau)
            },
            round_id=str(round_id) if round_id else None,
        )
