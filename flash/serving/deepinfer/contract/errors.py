"""Identifiable backend failures shared with the hosted router's stream error mapper."""

# DeepSeek scales to zero; a cold start (weights + exhaustive warmup) takes 15-21 minutes.
STARTING_RETRY_AFTER_SECONDS = 120
STARTING_MESSAGE = (
    "DeepSeek is starting (it scales to zero; the first start takes about 20 minutes). Retry later."
)


class DeepInferError(RuntimeError):
    def __init__(self, status_code: int, message: str, *, retry_after: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        # seconds for a Retry-After header; set only when a later retry is expected to succeed.
        self.retry_after = retry_after


def starting_error() -> DeepInferError:
    """The pool has no ready replica yet: a cold start is under way, not a rejection."""
    return DeepInferError(503, STARTING_MESSAGE, retry_after=STARTING_RETRY_AFTER_SECONDS)
