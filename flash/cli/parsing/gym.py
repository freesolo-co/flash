"""`flash gym` parser registration: gym runs (Freesolo Agent Training jobs)."""

from __future__ import annotations

import argparse

from flash._internal.channel import CLI_NAME
from flash.cli.commands.ops.gym import (
    GYM_BASE_MODELS,
    cmd_gym_list,
    cmd_gym_logs,
    cmd_gym_message,
    cmd_gym_messages,
    cmd_gym_resume,
    cmd_gym_secrets_set,
    cmd_gym_start,
    cmd_gym_status,
    cmd_gym_stop,
)
from flash.cli.commands.ops.gym_billing import cmd_credits, cmd_gym_deploy
from flash.cli.parsing.models import DEPLOYMENT_TIMEOUT_SECONDS, _wait_seconds


def _json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print the full job as JSON")


def _job_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", metavar="RUN_ID", help="the gym run's id")


def _add_gym_commands(sub: argparse._SubParsersAction) -> None:
    """`gym start/list/status/stop/resume/message/messages/logs/deploy/secrets`."""
    gym = sub.add_parser(
        "gym",
        help="start and manage gym runs (Agent Training jobs)",
        description=(
            "A gym run is an Agent Training job: a researcher agent trains a model for your task "
            "within a fixed GPU-hour budget and delivers the checkpoint it chose. It runs in an "
            f"Agent Training project (`{CLI_NAME} projects create NAME --agent`)."
        ),
    )
    gym_sub = gym.add_subparsers(dest="gym_cmd", required=True)

    _add_start(gym_sub)

    listing = gym_sub.add_parser("list", help="list gym runs, newest first")
    listing.add_argument("--project", help="only this project's runs")
    listing.add_argument("--limit", type=int, default=50, help="most runs to show (1-200)")
    _json_flag(listing)
    listing.set_defaults(func=cmd_gym_list)

    status = gym_sub.add_parser("status", help="show a gym run's status and result")
    _job_id(status)
    _json_flag(status)
    status.set_defaults(func=cmd_gym_status)

    stop = gym_sub.add_parser("stop", help="stop a queued or running gym run")
    _job_id(stop)
    _json_flag(stop)
    stop.set_defaults(func=cmd_gym_stop)

    resume = gym_sub.add_parser("resume", help="continue a stopped, failed or blocked gym run")
    _job_id(resume)
    resume.add_argument("--message", help="what the agent should do next")
    _json_flag(resume)
    resume.set_defaults(func=cmd_gym_resume)

    message = gym_sub.add_parser("message", help="steer a queued or running gym run")
    _job_id(message)
    message.add_argument("text", nargs="+", help="the message for the agent")
    _json_flag(message)
    message.set_defaults(func=cmd_gym_message)

    messages = gym_sub.add_parser(
        "messages",
        help="read a gym run's chat: the agent's replies and questions",
        description=(
            "the run's chat thread, oldest first. The agent answers every message here and asks "
            f"here when it needs a decision (answer with `{CLI_NAME} gym message`). Piped, each "
            "message is one JSON line"
        ),
    )
    _job_id(messages)
    messages.add_argument(
        "-f", "--follow", action="store_true", help="keep printing new messages until the run ends"
    )
    _json_flag(messages)
    messages.set_defaults(func=cmd_gym_messages)

    logs = gym_sub.add_parser("logs", help="print a gym run's activity log")
    _job_id(logs)
    logs.add_argument("--limit", type=int, default=200, help="newest rows to show (max 200)")
    logs.add_argument(
        "-f", "--follow", action="store_true", help="keep printing new activity until the run ends"
    )
    _json_flag(logs)
    logs.set_defaults(func=cmd_gym_logs)

    _add_billing(gym_sub)

    secrets = gym_sub.add_parser("secrets", help="manage an Agent Training project's secrets")
    secrets_sub = secrets.add_subparsers(dest="gym_secrets_cmd", required=True)
    secrets_set = secrets_sub.add_parser(
        "set",
        help="store secrets every later gym run in the project gets as environment variables",
    )
    secrets_set.add_argument("--project", required=True, help="Agent Training project UUID")
    secrets_set.add_argument(
        "pairs",
        nargs="+",
        metavar="KEY[=VALUE]",
        help="a bare KEY copies the value from this shell, keeping it out of process listings",
    )
    secrets_set.set_defaults(func=cmd_gym_secrets_set)


def _add_start(gym_sub: argparse._SubParsersAction) -> None:
    """`gym start`: its task, starting points, data, model, and how to watch it."""
    start = gym_sub.add_parser(
        "start",
        help="start a gym run",
        description=(
            "queue a gym run in an Agent Training project. Prints the run id when piped, so "
            f"`RUN=$({CLI_NAME} gym start ...)` keeps hold of it. The run is billed to the "
            "key's organization"
        ),
    )
    start.add_argument("--project", required=True, help="Agent Training project UUID")
    prompt = start.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="what the model should learn to do (20-8000 chars)")
    prompt.add_argument(
        "--prompt-file", dest="prompt_file", help="read the task prompt from a file ('-' = stdin)"
    )
    start.add_argument("--name", help="a name for the run")
    start.add_argument(
        "--env",
        metavar="SLUG",
        help="an environment pushed to this project (`env push`), as <org>/<project>/<name>",
    )
    start.add_argument("--repo", help="a GitHub repository URL the agent starts from")
    start.add_argument(
        "--base-model",
        dest="base_model",
        choices=GYM_BASE_MODELS,
        metavar="MODEL",
        help=f"the model to post-train: {', '.join(GYM_BASE_MODELS)} (default: Qwen/Qwen3.5-9B)",
    )
    start.add_argument(
        "--file",
        action="append",
        metavar="PATH",
        help="a data file for the agent (up to 500 MB each, 20 per run); repeatable",
    )
    start.add_argument(
        "--thinking", action="store_true", help="train and serve the model reasoning first"
    )
    start.add_argument(
        "--include-traces",
        dest="include_traces",
        action="store_true",
        help="give the agent this project's recorded traces",
    )
    start.add_argument(
        "--env-var",
        dest="env_var",
        action="append",
        metavar="KEY[=VALUE]",
        help=(
            "an environment variable for this run only, e.g. an API key the task's judge or "
            "simulated user needs; repeatable. A bare KEY copies it from this shell, which keeps "
            "secrets out of process listings. Project secrets (`gym secrets set`) apply to every run"
        ),
    )
    start.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="after starting, print the run id and then its chat until the run ends",
    )
    start.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help=(
            "check everything and show the price and your credits, without starting, charging, "
            "uploading, or using the free run; exits 1 when the run would be refused"
        ),
    )
    _json_flag(start)
    start.set_defaults(func=cmd_gym_start)


def _add_billing(gym_sub: argparse._SubParsersAction) -> None:
    """`gym deploy`: serve the checkpoint a run delivered."""
    deploy = gym_sub.add_parser(
        "deploy",
        help="deploy the checkpoint a gym run delivered",
        description=(
            "deploy the checkpoint the run delivered (its result's checkpoint_id), as the "
            "job page's 'use the model' does. Serving is billed per token"
        ),
    )
    _job_id(deploy)
    deploy.add_argument(
        "--dry-run", dest="dry_run", action="store_true", help="check it can deploy; deploy nothing"
    )
    _json_flag(deploy)
    deploy.add_argument(
        "--wait",
        nargs="?",
        type=_wait_seconds,
        const=float(DEPLOYMENT_TIMEOUT_SECONDS),
        default=None,
        metavar="SECONDS",
        help=f"block until the deployment is ready or failed (default {DEPLOYMENT_TIMEOUT_SECONDS}s)",
    )
    deploy.set_defaults(func=cmd_gym_deploy)


def _add_credits_command(sub: argparse._SubParsersAction) -> None:
    """`flash credits`: the organization's one prepaid balance."""
    credits_parser = sub.add_parser(
        "credits",
        help="show your organization's credits, the free gym run, and gym run prices",
        description=(
            "the organization's prepaid credit balance, which gym runs, training runs and "
            "serving all draw from, with its card and auto-topup; plus whether your free gym "
            f"run is available and what a gym run costs per base model. To price one run, use "
            f"`{CLI_NAME} gym start ... --dry-run`"
        ),
    )
    credits_parser.add_argument(
        "--json", action="store_true", help="print the full response as JSON"
    )
    credits_parser.set_defaults(func=cmd_credits)
