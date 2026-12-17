"""Relative-judge proxy for GRPO workers; see flash.server.domain.ops.judge."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request

from flash.server.domain.ops import judge

router = APIRouter()


@router.post("/v1/runs/{run_id}/judge")
async def relative_judge(
    run_id: str,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
):
    body = await request.body()
    if len(body) > judge.MAX_BODY_BYTES:
        raise HTTPException(413, "judge request too large")
    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(400, "body must be JSON") from None
    try:
        # the River call blocks for seconds, so it runs off the event loop.
        return await asyncio.to_thread(judge.complete, run_id, authorization, payload)
    except judge.JudgeError as exc:
        raise HTTPException(exc.status, exc.detail) from None
