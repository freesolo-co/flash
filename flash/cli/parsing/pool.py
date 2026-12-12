"""`flash pool` parser registration: pooled models and warm training sessions."""

from __future__ import annotations

import argparse

from flash.cli.commands.ops.pool import cmd_pool_close, cmd_pool_models, cmd_pool_sessions


def _add_pool_commands(sub: argparse._SubParsersAction) -> None:
    pool = sub.add_parser("pool", help="warm multi-tenant LoRA training sessions (Flash Pool)")
    pool_sub = pool.add_subparsers(dest="pool_cmd", required=True)

    models = pool_sub.add_parser("models", help="list pooled models and their token prices")
    models.add_argument("--json", action="store_true", help="print raw JSON")
    models.set_defaults(func=cmd_pool_models)

    sessions = pool_sub.add_parser("sessions", help="list your org's pool sessions")
    sessions.add_argument("--all", action="store_true", help="include closed sessions")
    sessions.add_argument("--json", action="store_true", help="print raw JSON")
    sessions.set_defaults(func=cmd_pool_sessions)
    sessions_sub = sessions.add_subparsers(dest="pool_sessions_cmd", required=False)

    listing = sessions_sub.add_parser("list", help="list your org's pool sessions")
    listing.add_argument("--all", action="store_true", help="include closed sessions")
    listing.add_argument("--json", action="store_true", help="print raw JSON")
    listing.set_defaults(func=cmd_pool_sessions)

    close = sessions_sub.add_parser("close", help="close a session (saves a checkpoint first)")
    close.add_argument("session_id")
    close.add_argument("--no-save", action="store_true", help="close without saving a checkpoint")
    close.add_argument("--json", action="store_true", help="print raw JSON")
    close.set_defaults(func=cmd_pool_close)
