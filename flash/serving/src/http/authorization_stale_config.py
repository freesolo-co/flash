"""Deploy-time configuration for the router's authorization stale-if-error window.

Standard library only: ``modal_app`` parses this at import time on the deploy runner, which
installs just Modal, python-dotenv and httpx. The runtime fallback lives in
``authorization_stale``, which imports FastAPI through the authorization transport.
"""

import math
from collections.abc import Mapping

STALE_IF_ERROR_ENV = "FLASH_SERVING_AUTH_STALE_IF_ERROR_SECONDS"
DEFAULT_STALE_IF_ERROR_SECONDS = 120.0
MAX_STALE_IF_ERROR_SECONDS = 300.0


def stale_if_error_seconds(environ: Mapping[str, str]) -> float:
    """The configured window; empty keeps the default, 0 disables, anything invalid raises."""
    raw = (environ.get(STALE_IF_ERROR_ENV) or "").strip()
    if not raw:
        return DEFAULT_STALE_IF_ERROR_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and 0 <= value <= MAX_STALE_IF_ERROR_SECONDS):
        raise ValueError(
            f"{STALE_IF_ERROR_ENV}={raw!r} is invalid: expected seconds in "
            f"[0, {MAX_STALE_IF_ERROR_SECONDS:g}]"
        )
    return value
