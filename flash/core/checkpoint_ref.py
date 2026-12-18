"""Canonical permanent checkpoint identities (`<run_id>/final`, `<run_id>/step-N`).

A dependency-free leaf: serving imports it, so it must stay out of the training config graph that
``flash.schema`` pulls in (see ``flash/serving/app/modal_sources.py``).
"""

from __future__ import annotations

import re

RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_CHECKPOINT_REF_RE = re.compile(
    rf"^(?P<run_id>{RUN_ID_PATTERN})/(?:(?P<final>final)|step-(?P<step>0|[1-9][0-9]{{0,17}}))$"
)


def parse_checkpoint_ref(text: str) -> tuple[str, int | None] | None:
    """parse `<run_id>/final` or `<run_id>/step-N` into its canonical components."""
    if not isinstance(text, str):
        return None
    match = _CHECKPOINT_REF_RE.fullmatch(text)
    if match is None:
        return None
    step = match.group("step")
    return match.group("run_id"), int(step) if step is not None else None


def format_checkpoint_ref(run_id: str, step: int | None = None) -> str:
    """format and validate one canonical permanent checkpoint identity."""
    if not isinstance(run_id, str) or re.fullmatch(RUN_ID_PATTERN, run_id) is None:
        raise ValueError("invalid run_id for checkpoint identity")
    if step is None:
        checkpoint_id = f"{run_id}/final"
    else:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("checkpoint step must be a non-negative integer")
        checkpoint_id = f"{run_id}/step-{step}"
    if parse_checkpoint_ref(checkpoint_id) is None:
        raise ValueError("invalid checkpoint identity components")
    return checkpoint_id
