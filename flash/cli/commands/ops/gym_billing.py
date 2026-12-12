"""`flash credits`, `gym start --dry-run`, and `gym deploy`: what a run costs before it is
started, and serving the checkpoint it delivered after.

A gym run is billed when the worker claims it, a few seconds after `gym start`, so an agent
checks the price and its credits first: `flash credits` reads them, and `gym start --dry-run`
runs every check `gym start` would (project, environment, model, prompt, files) and prices the
run without queueing it, charging, uploading, or taking the account's free run.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from flash._internal.channel import CLI_NAME
from flash.cli.ui import render
from flash.cli.ui.render import _format_key_value_pairs, _format_table, header
from flash.client import ClientError
from flash.client.gym import (
    MAX_UPLOAD_FILES,
    check_gym_file,
    deploy_gym_run,
    gym_credits,
    gym_deployment,
    quote_gym_run,
)

BILLING_HINT = "add credits, or a card with auto-topup, in Billing settings on gym.freesolo.co"


def dollars(cents: Any) -> str:
    return f"${int(cents or 0) / 100:,.2f}"


def _funding(org_credits: dict[str, Any]) -> str:
    """The balance, and the auto-topup that can bridge a shortfall when a card is on file."""
    text = f"{dollars(org_credits.get('balanceCents'))} balance"
    if org_credits.get("autoTopupEnabled") and org_credits.get("hasCard"):
        text += f", auto-topup {dollars(org_credits.get('autoTopupAmountCents'))} on card"
    elif org_credits.get("hasCard"):
        text += ", card on file (auto-topup off)"
    return text


def check_files(files: list[str] | None) -> list[dict[str, Any]]:
    """Every --file a run would upload, checked locally (nothing is uploaded)."""
    files = files or []
    if len(files) > MAX_UPLOAD_FILES:
        raise ClientError(f"at most {MAX_UPLOAD_FILES} --file uploads per run")
    checked = []
    for file_path in files:
        path, size = check_gym_file(file_path)
        checked.append({"name": path.name, "size": size})
    return checked


def _quote_pairs(result: dict[str, Any], files: list[dict]) -> list[tuple[str, str | None]]:
    quote = result["quote"]
    org_credits = quote.get("credits") or {}
    if quote.get("freeRun"):
        price = f"free run (list price {dollars(quote.get('listPriceCents'))})"
    else:
        price = dollars(quote.get("priceCents"))
    environment = result.get("environment") or {}
    return [
        ("would start", "yes" if quote.get("affordable") else "no: not enough credits"),
        ("price", price),
        ("credits", _funding(org_credits)),
        ("environment", environment.get("slug") if isinstance(environment, dict) else None),
        ("files", ", ".join(f"{f['name']} ({f['size']} B)" for f in files) or None),
    ]


def dry_run(request: dict[str, Any], files: list[str] | None, api_key: str, args) -> int:
    """`gym start --dry-run`: exit 0 when the run would start, 1 when it would be refused."""
    checked = check_files(files)
    result = quote_gym_run(request, api_key)
    quote = result["quote"]
    affordable = bool(quote.get("affordable"))
    if getattr(args, "json", False):
        print(json.dumps({**result, "files": checked}, indent=2))
    elif render.styled():
        print(header("gym start --dry-run", "checked and priced; nothing queued or charged"))
        print(_format_key_value_pairs(_quote_pairs(result, checked)))
        if not affordable:
            print(render.arrow(BILLING_HINT))
    else:
        org_credits = quote.get("credits") or {}
        print(f"would_start={'yes' if affordable else 'no'}")
        print(f"price_cents={int(quote.get('priceCents') or 0)}")
        print(f"free_run={'yes' if quote.get('freeRun') else 'no'}")
        print(f"balance_cents={int(org_credits.get('balanceCents') or 0)}")
    if not affordable and not render.styled():
        print(f"error: the run would be refused: {BILLING_HINT}", file=sys.stderr)
    return 0 if affordable else 1


def cmd_credits(args) -> int:
    """`flash credits`: the org's one prepaid balance (gym runs, training and serving all draw
    from it), the free gym run, and what a gym run on each base model costs."""
    from flash.cli.commands.ops.gym import _api_key

    org_credits = gym_credits(_api_key("credits"))
    prices = org_credits.get("jobPriceCents") or {}
    if getattr(args, "json", False):
        print(json.dumps(org_credits, indent=2))
        return 0
    if not render.styled():
        print(f"balance_cents={int(org_credits.get('balanceCents') or 0)}")
        print(f"card={'yes' if org_credits.get('hasCard') else 'no'}")
        print(f"auto_topup={'yes' if org_credits.get('autoTopupEnabled') else 'no'}")
        print(f"auto_topup_cents={int(org_credits.get('autoTopupAmountCents') or 0)}")
        print(f"free_run={'yes' if org_credits.get('freeRunAvailable') else 'no'}")
        for model, cents in prices.items():
            print(f"price_cents\t{model}\t{int(cents)}")
        return 0
    print(header("credits", "your organization's prepaid balance"))
    pairs: list[tuple[str, str | None]] = [
        ("credits", _funding(org_credits)),
        (
            "free run",
            "available: your next gym run is free"
            if org_credits.get("freeRunAvailable")
            else "not available",
        ),
    ]
    print(_format_key_value_pairs(pairs))
    rows = [[model, dollars(cents)] for model, cents in prices.items()]
    if rows:
        print(_format_table(["BASE MODEL", "PRICE PER RUN"], rows))
    return 0


def delivered_checkpoint(job: dict[str, Any]) -> str | None:
    """The checkpoint a finished run delivered (its result's ``checkpoint_id``), if any."""
    result = job.get("result")
    checkpoint = result.get("checkpoint_id") if isinstance(result, dict) else None
    return checkpoint if isinstance(checkpoint, str) and checkpoint else None


# deployment states that will not change on their own: `--wait` stops on these.
_SETTLED_STATES = frozenset({"ready", "failed", "dry_run", "undeployed"})
DEPLOY_POLL_SECONDS = 5.0


# a poll needs a positive http timeout, even with almost no budget left.
_MIN_POLL_TIMEOUT_SECONDS = 1.0


def _await_deployment(job_id: str, api_key: str, result: dict[str, Any], timeout: float):
    """Poll until the deployment settles or ``timeout`` runs out; every sleep and every read
    stays inside the budget, so `--wait 1` cannot turn into a minute."""
    deadline = time.monotonic() + timeout
    while str(result["deployment"].get("state") or "") not in _SETTLED_STATES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(DEPLOY_POLL_SECONDS, remaining))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        result = gym_deployment(job_id, api_key, timeout=max(remaining, _MIN_POLL_TIMEOUT_SECONDS))
    return result


def _print_deployment(result: dict[str, Any], args) -> None:
    deployment = result["deployment"]
    state = str(deployment.get("state") or "")
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
    elif render.styled():
        pairs: list[tuple[str, str | None]] = [
            ("checkpoint", result["checkpointId"]),
            ("state", render.badge(state) if state else None),
            ("base url", deployment.get("openai_base_url")),
            ("model", result["checkpointId"]),
        ]
        print(header("gym deploy", "the checkpoint this gym run delivered"))
        print(_format_key_value_pairs(pairs))
    else:
        url = deployment.get("openai_base_url") or ""
        print(f"{result['checkpointId']}\t{state}\t{url}")


def cmd_gym_deploy(args) -> int:
    """Deploy the checkpoint a gym run delivered (the job page's "use the model")."""
    from flash.cli.commands.ops.gym import _api_key

    api_key = _api_key()
    result = deploy_gym_run(args.job_id, api_key, dry_run=bool(args.dry_run))
    wait = getattr(args, "wait", None)
    if wait is not None and not args.dry_run:
        result = _await_deployment(args.job_id, api_key, result, wait)
    _print_deployment(result, args)
    state = str(result["deployment"].get("state") or "")
    if state == "failed":
        print(
            f"error: deploying {result['checkpointId']} failed; retry `{CLI_NAME} gym deploy "
            f"{args.job_id}`",
            file=sys.stderr,
        )
        return 1
    if wait is not None and not args.dry_run and state != "ready":
        print(f"error: {result['checkpointId']} is not ready yet (state: {state})", file=sys.stderr)
        return 1
    if not args.dry_run and render.styled() and not getattr(args, "json", False):
        print(render.arrow("serving is billed per token; call it with the model id above"))
    return 0


def deploy_hint(job: dict[str, Any]) -> str | None:
    """`gym status`'s next step for a run that delivered a checkpoint."""
    if delivered_checkpoint(job) is None:
        return None
    return f"serve it: {CLI_NAME} gym deploy {job.get('jobId')}"
