"""Bounded Nebius CLI calls; never log CLI output, request bodies or worker credentials."""

import json
import os
import subprocess
import tempfile
import time


class NebiusApiError(RuntimeError):
    """A Nebius CLI call failed. ``code`` is a gRPC status name when Nebius answered definitively.

    An empty code means the outcome is unknown (timeout, transport failure or unparsed output).
    The CLI's error text is never stored: request bodies carry runtime credentials.
    """

    def __init__(
        self, message: str = "Nebius operation failed", *, code: str = "", exhausted: str = ""
    ) -> None:
        super().__init__(message)
        self.code = code
        # the queue and requeue lines read ``reason``; only the status name is safe to show.
        self.reason = code
        # for ResourceExhausted, which limit ran out: EXHAUSTED_QUOTA or EXHAUSTED_STOCK.
        self.exhausted = exhausted


# A create Nebius refused for quota or capacity provisions nothing, so it is safe to wait and retry.
CAPACITY_CODES = frozenset({"ResourceExhausted"})
_STATUS_CODES = (
    "ResourceExhausted",
    "InvalidArgument",
    "FailedPrecondition",
    "PermissionDenied",
    "Unauthenticated",
    "NotFound",
    "AlreadyExists",
    "OutOfRange",
    "Unimplemented",
)
_CAPACITY_PHRASES = ("quota", "not enough resources", "insufficient capacity", "out of capacity")
# Nebius answers ResourceExhausted both when an account or project quota is full and when the
# region simply has no GPUs of the type in stock. Only a refusal that names a quota is a quota
# refusal: calling a stock-out "quota full" (2026-12-16: eu-south1 refused with 0 of 16 preemptible
# slots in use) sends operators chasing quota that is not the limit.
EXHAUSTED_QUOTA = "quota"
EXHAUSTED_STOCK = "stock"


def _status(stderr: bytes) -> tuple[str, str]:
    """Return ``(gRPC status name, exhaustion kind)`` from CLI error output; "" when unknown.

    Only these fixed labels leave this function; the text itself is discarded.
    """
    text = stderr.decode("utf-8", "replace")
    lowered = text.lower()
    compact = lowered.replace("_", "")
    code = next((code for code in _STATUS_CODES if code.lower() in compact), "")
    if not code and any(phrase in lowered for phrase in _CAPACITY_PHRASES):
        code = "ResourceExhausted"
    if code != "ResourceExhausted":
        return code, ""
    return code, EXHAUSTED_QUOTA if "quota" in lowered else EXHAUSTED_STOCK


def _status_code(stderr: bytes) -> str:
    """Return a definitive gRPC status name from CLI error output, or "" when unknown."""
    return _status(stderr)[0]


def call(*args, body=None, deadline_at=None, timeout_s=60, profile=""):
    """Run one ``nebius`` CLI command as ``profile`` (the CLI's default profile when empty)."""
    budget = min(timeout_s, deadline_at - time.time()) if deadline_at is not None else timeout_s
    if budget <= 0:
        raise TimeoutError("Nebius operation exceeded run deadline")
    command = [
        "nebius",
        "--format",
        "json",
        "--no-browser",
        "--timeout",
        f"{int(budget)}s",
        "--retries",
        "1",
        *(["--profile", profile] if profile else []),
        *args,
    ]
    # Payloads contain runtime credentials: never pass them in argv or log CLI stderr.
    try:
        with tempfile.TemporaryDirectory(prefix="flash-nebius-") as directory:
            if body is not None:
                path = os.path.join(directory, "request.json")
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(body, stream)
                os.chmod(path, 0o600)
                command += ["--file", path]
            result = subprocess.run(command, capture_output=True, timeout=budget, check=True)
            return json.loads(result.stdout) if result.stdout.strip() else {}
    except subprocess.CalledProcessError as error:
        # The CLI exited after Nebius answered: keep only a definitive status name, if any.
        code, exhausted = _status(error.stderr or b"")
        raise NebiusApiError("Nebius operation failed", code=code, exhausted=exhausted) from None
    except (OSError, subprocess.SubprocessError, ValueError):
        raise NebiusApiError("Nebius operation failed or timed out") from None


def items(*args, deadline_at=None, profile=""):
    """Every item a Nebius ``list --all`` call returns, validated as a list of objects."""
    data = call(*args, "--all", deadline_at=deadline_at, profile=profile)
    rows = data.get("items", []) if isinstance(data, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise NebiusApiError("Nebius returned an invalid list")
    return rows
