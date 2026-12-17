"""Continue a stream on another engine after its worker failed or was preempted mid-generation.

The router forwards every engine event and keeps the completion token ids and visible text it
sent. When the worker hands the generation back (``migrate``, a draining Spot VM) or dies after
output started, the same request runs on another replica with ``resume`` = those tokens and text:
the engine appends them to the prompt, generates the rest, reports usage as one generation and
never repeats what the client already has. The client sees one response with a pause.
"""

# Resumes per client stream; a third failure is reported as before.
MAX_STREAM_RESUMES = 2
# How long a resume waits for another pool replica before giving up.
RESUME_WAIT_SECONDS = 60.0


class ModalResumeError(RuntimeError):
    """The Modal engine could not take the resumed generation."""


class StreamProgress:
    def __init__(self):
        self.started = False  # an event reached the client
        self.token_ids = []
        self.text = ""
        self.resumable = True
        self.finished = False
        self.resumes = 0
        self.failure = None  # the worker failure being resumed

    def forward(self, event):
        """Record ``event``; False for a resumed engine's second ``ready`` (the client has one)."""
        kind = event.get("type")
        if kind == "ready" and self.started:
            return False
        self.started = True
        if kind in {"delta", "usage_progress"}:
            if event.get("index", 0) != 0 or event.get("tool_calls"):
                self.resumable = False
            self.token_ids.extend(int(value) for value in event.get("token_ids") or [])
            if kind == "delta":
                self.text += event.get("text") or ""
        elif kind in {"choice_finished", "final", "error"}:
            self.finished = True
        return True

    def can_resume(self):
        return self.resumable and not self.finished and self.resumes < MAX_STREAM_RESUMES

    def resume(self):
        return {"token_ids": list(self.token_ids), "text": self.text}

    def request(self, body):
        return {**body, "resume": self.resume()} if self.token_ids else body
