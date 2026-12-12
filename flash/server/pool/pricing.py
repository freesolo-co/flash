"""Per-token Flash Pool prices: derived from Flash's calibrated cost model, overridable by config.

Users pay for tokens only; idle warm capacity is ours. A default price is the GPU time the
calibrated analytical model (``flash.cost.analytical``) needs for one million tokens of that kind
on the reference Spot card, at Flash's catalog Spot rate, times ``FLASH_POOL_PRICE_MARGIN``:

* ``train``    forward+backward, 6 FLOPs/token/param at ``MFU_SFT_TRAIN`` (MoE: total params at
  ``MFU_SFT_TRAIN_MOE``), the same constants that quote managed SFT runs.
* ``prefill``  a forward pass, 2 FLOPs/token/param at the same MFU.
* ``sample``   decode, 2 FLOPs/token/param at ``MFU_DECODE`` (the batched-vLLM rollout fit).
* ``cached_prefill`` 20% of ``prefill`` (the discount Tinker gives).

The margin covers what the model does not: warm workers waiting for tenants, small multi-tenant
batches far below the calibrated MFU, and Spot preemption rework. Every price is in USD per 1M
tokens and is rounded up to $0.0001. ``FLASH_POOL_PRICES`` (JSON ``{model: {kind: price}}``)
overrides any of them.

Tinker list prices for comparison (USD per 1M, prefill / cached / sample / train)::

    Qwen3.5-9B        0.30  0.06  0.807  1.463
    Qwen3.5-4B        0.10  0.02  0.50   0.737
    Qwen3.6-35B-A3B   0.45  0.09  1.335  1.177
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from decimal import ROUND_UP, Decimal, InvalidOperation

KINDS = ("prefill", "cached_prefill", "sample", "train")
PRICES_ENV = "FLASH_POOL_PRICES"
MARGIN_ENV = "FLASH_POOL_PRICE_MARGIN"
DEFAULT_MARGIN = Decimal("5")
REFERENCE_GPU = "H100"
CACHED_PREFILL_FRACTION = Decimal("0.2")
_QUANTUM = Decimal("0.0001")
_MILLION = Decimal(1_000_000)

TINKER_REFERENCE = {
    "Qwen/Qwen3.5-9B": {
        "prefill": "0.30",
        "cached_prefill": "0.06",
        "sample": "0.807",
        "train": "1.463",
    },
    "Qwen/Qwen3.5-4B": {
        "prefill": "0.10",
        "cached_prefill": "0.02",
        "sample": "0.50",
        "train": "0.737",
    },
    "Qwen/Qwen3.6-35B-A3B": {
        "prefill": "0.45",
        "cached_prefill": "0.09",
        "sample": "1.335",
        "train": "1.177",
    },
}


class PricingError(ValueError):
    """A model that cannot be priced is not offered."""


@dataclass(frozen=True)
class ModelPrice:
    base_model: str
    prefill: Decimal
    cached_prefill: Decimal
    sample: Decimal
    train: Decimal
    source: str  # "derived" or "configured"

    def per_million(self, kind: str) -> Decimal:
        if kind not in KINDS:
            raise PricingError(f"unknown usage kind {kind!r}")
        return getattr(self, kind)

    def cost_usd(self, kind: str, tokens: int) -> Decimal:
        """Exact dollars for ``tokens`` of ``kind`` (no rounding; settlement rounds to cents)."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise PricingError("token counts must be non-negative integers")
        return self.per_million(kind) * tokens / _MILLION

    def as_dict(self) -> dict[str, str]:
        return {kind: str(self.per_million(kind)) for kind in KINDS}


def margin() -> Decimal:
    raw = os.environ.get(MARGIN_ENV, "").strip()
    if not raw:
        return DEFAULT_MARGIN
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise PricingError(f"{MARGIN_ENV} must be a number") from None
    if not value.is_finite() or value <= 0:
        raise PricingError(f"{MARGIN_ENV} must be positive")
    return value


def _round_up(value: Decimal) -> Decimal:
    return value.quantize(_QUANTUM, rounding=ROUND_UP)


def reference_rate_usd() -> Decimal:
    """Flash's catalog Spot rate for the reference card: stable, unlike the 3-day market tariff."""
    from flash.providers.nebius.pricing import SPOT_GPUS

    return SPOT_GPUS[REFERENCE_GPU].hourly_usd


def derived_price(base_model: str, *, rate_usd: Decimal | None = None) -> ModelPrice:
    """The cost-model price for ``base_model`` (see the module docstring)."""
    from flash.cost import analytical
    from flash.cost.facts import active_params_b, effective_sft_tflops, total_params_b

    try:
        moe = analytical._is_moe(base_model)
        params = (total_params_b(base_model) if moe else active_params_b(base_model)) * 1e9
    except ValueError as exc:
        raise PricingError(f"no cost model for {base_model!r}") from exc
    peak = effective_sft_tflops(REFERENCE_GPU) * 1e12
    dense_mfu = analytical.MFU_SFT_TRAIN_MOE if moe else analytical.MFU_SFT_TRAIN
    rate = reference_rate_usd() if rate_usd is None else rate_usd
    scale = margin() * rate

    def per_million(flops_per_token: float, mfu: float) -> Decimal:
        seconds = flops_per_token * params * 1_000_000 / (peak * mfu)
        return Decimal(repr(seconds)) / 3600 * scale

    prefill = per_million(2.0, dense_mfu)
    return ModelPrice(
        base_model,
        prefill=_round_up(prefill),
        cached_prefill=_round_up(prefill * CACHED_PREFILL_FRACTION),
        sample=_round_up(per_million(2.0, analytical.MFU_DECODE)),
        train=_round_up(per_million(analytical.SFT_FLOPS_PER_TOKEN_PER_PARAM, dense_mfu)),
        source="derived",
    )


def _overrides() -> dict:
    raw = os.environ.get(PRICES_ENV, "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        raise PricingError(f"{PRICES_ENV} must be a JSON object") from None
    if not isinstance(data, dict):
        raise PricingError(f"{PRICES_ENV} must be a JSON object")
    return data


def _decimal_price(value: object, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PricingError(f"{where} must be a number")
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        raise PricingError(f"{where} must be a number") from None
    if not price.is_finite() or price < 0:
        raise PricingError(f"{where} must be a non-negative number")
    return price


def price_for(base_model: str) -> ModelPrice:
    """The live price for ``base_model``: configured kinds override the derived ones."""
    override = _overrides().get(base_model)
    if override is None:
        return derived_price(base_model)
    if not isinstance(override, dict) or set(override) - set(KINDS):
        raise PricingError(f"{PRICES_ENV}[{base_model!r}] must map {', '.join(KINDS)} to prices")
    values = {
        kind: _decimal_price(override[kind], f"{PRICES_ENV}[{base_model!r}].{kind}")
        for kind in override
    }
    if set(values) != set(KINDS):
        derived = derived_price(base_model)
        values = {**{kind: derived.per_million(kind) for kind in KINDS}, **values}
    return ModelPrice(base_model, **values, source="configured")


def price_version(price: ModelPrice) -> str:
    """A short digest naming exactly these prices, recorded on every usage row and charge."""
    payload = json.dumps([price.base_model, price.as_dict()], sort_keys=True).encode()
    return "pp1-" + hashlib.sha256(payload).hexdigest()[:16]
