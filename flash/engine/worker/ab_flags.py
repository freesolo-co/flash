"""Per-run A/B experiment flags for performance work.

A run opts in by declaring ``[environment] secrets = ["FLASH_AB_FLAGS"]`` and submitting with
``FLASH_AB_FLAGS`` set in the shell, e.g. ``FLASH_AB_FLAGS="rl_tok=4,rl_kv_full"``. Unset (every
production run) means every helper here returns its "off" value, so behaviour is unchanged.

Format: comma-separated ``name`` (boolean on) or ``name=value`` entries.
"""

from __future__ import annotations

import os

ENV_KEY = "FLASH_AB_FLAGS"


def _parse(raw: str) -> dict[str, str]:
    flags: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, value = part.partition("=")
        flags[name.strip().lower()] = value.strip() or "1"
    return flags


def flags() -> dict[str, str]:
    return _parse(os.environ.get(ENV_KEY, ""))


def enabled(name: str) -> bool:
    return flags().get(name.lower(), "0").lower() not in ("0", "false", "off", "")


def number(name: str, default: float) -> float:
    value = flags().get(name.lower())
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def announce(tag: str) -> None:
    """Print active flags once per phase so every arm's log records what it ran with."""
    active = flags()
    if active:
        print(f"[ab-flags] {tag}: {active}", flush=True)
