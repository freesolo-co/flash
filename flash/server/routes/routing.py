"""Routing training rounds, dispatched by the Freesolo backend; see
flash.server.domain.ops.routing_rounds."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends

from flash.server.domain.ops import routing_rounds
from flash.server.platform.deps import require_key

router = APIRouter()


@router.post("/v1/routing/rounds", status_code=202)
def submit_routing_round(
    payload: Annotated[dict, Body()],
    key: Annotated[dict, Depends(require_key)],
):
    # Sync handler: the round is only persisted here; the lease holder's runner executes it.
    return routing_rounds.submit(payload, key)
