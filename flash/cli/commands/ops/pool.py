"""`flash pool`: list pooled models with token prices, list and close warm training sessions."""

from __future__ import annotations

import json
import time

from flash.cli.ui import render


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _when(epoch) -> str:
    if not isinstance(epoch, (int, float)):
        return "-"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch))


def cmd_pool_models(args) -> int:
    from flash.pool.broker import list_models

    models = list_models()
    if getattr(args, "json", False):
        _print_json(models)
        return 0
    if not models:
        print(render.empty("pool models", "Flash Pool", "no pooled models on this plane"))
        return 0
    rows = []
    for model in models:
        prices = model.get("prices_usd_per_1m_tokens") or {}
        warm = f"{model.get('warm_workers', 0)}/{model.get('max_workers', 0)}"
        rows.append(
            [
                model.get("base_model"),
                warm,
                prices.get("prefill", "-"),
                prices.get("cached_prefill", "-"),
                prices.get("sample", "-"),
                prices.get("train", "-"),
            ]
        )
    print(render.header("pool models", "warm LoRA training; USD per 1M tokens"))
    print(
        render._format_table(
            ["model", "warm", "prefill", "cached", "sample", "train"],
            rows,
            ["l", "r", "r", "r", "r", "r"],
        )
    )
    return 0


def cmd_pool_sessions(args) -> int:
    from flash.pool.broker import list_sessions

    sessions = list_sessions(include_closed=getattr(args, "all", False))
    if getattr(args, "json", False):
        _print_json(sessions)
        return 0
    if not sessions:
        print(render.empty("pool sessions", "Flash Pool", "no open pool sessions"))
        return 0
    rows = [
        [
            s.get("session_id"),
            s.get("base_model"),
            s.get("state"),
            s.get("lora_rank"),
            _when(s.get("last_activity_at")),
            _when(s.get("expires_at")) if s.get("state") == "active" else "-",
        ]
        for s in sessions
    ]
    print(render.header("pool sessions"))
    print(
        render._format_table(
            ["session", "model", "state", "rank", "last activity", "idle close at"], rows
        )
    )
    return 0


def cmd_pool_close(args) -> int:
    from flash.pool.broker import close_session

    result = close_session(args.session_id, save=not args.no_save)
    if getattr(args, "json", False):
        _print_json(result)
        return 0
    checkpoint = result.get("checkpoint")
    print(
        render.ok(
            f"closed {args.session_id}" + (f"; checkpoint {checkpoint}" if checkpoint else "")
        )
    )
    if result.get("notice"):
        print(render.warn(str(result["notice"])))
    return 0
