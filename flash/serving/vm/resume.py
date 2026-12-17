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


# Usage facts of the original request that a resumed engine must not replace: its prompt-cache hit
# decides prompt billing, and its first-token and queue timings describe the request the client sent.
ORIGINAL_USAGE_FIELDS = (
    "cached_tokens",
    "cached_tokens_reported",
    "time_to_first_token_seconds",
    "queue_wait_seconds",
)


class StreamProgress:
    def __init__(self):
        self.started = False  # an event reached the client
        self.token_ids = []
        self.text = ""
        self.resumable = True
        self.finished = False
        self.resumes = 0
        self.failure = None  # the worker failure being resumed
        self.original = {}  # ORIGINAL_USAGE_FIELDS as the first engine reported them
        self.elapsed = 0.0  # inference_time_seconds the client has been reported so far
        self.elapsed_offset = 0.0  # added to a resumed engine's inference time
        self.confirmed = True  # the current engine confirmed it continues (``ready.resumed``)

    def forward(self, event):
        """The event to send to the client (usage made continuous), or None for a resumed engine's
        second ``ready`` (the client has one)."""
        kind = event.get("type")
        if not self.confirmed:
            # An engine that ignored ``resume`` (an older release) would repeat the answer.
            if kind != "ready" or event.get("resumed") != (len(self.token_ids) or None):
                raise ValueError("the resume target did not continue the generation")
            self.confirmed = True
        if kind == "ready" and self.started:
            return None
        self.started = True
        if self.resumes == 0:
            self.original.update({k: event[k] for k in ORIGINAL_USAGE_FIELDS if k in event})
        elif "inference_time_seconds" in event or any(k in event for k in ORIGINAL_USAGE_FIELDS):
            event = dict(event)
            for key in ORIGINAL_USAGE_FIELDS:
                if key in self.original:
                    event[key] = self.original[key]
                else:
                    event.pop(key, None)
            if "inference_time_seconds" in event:
                event["inference_time_seconds"] += self.elapsed_offset
        if "inference_time_seconds" in event:
            self.elapsed = event["inference_time_seconds"]
        if kind in {"delta", "usage_progress"}:
            if event.get("index", 0) != 0 or event.get("tool_calls"):
                self.resumable = False
            self.token_ids.extend(int(value) for value in event.get("token_ids") or [])
            if kind == "delta":
                self.text += event.get("text") or ""
        elif kind in {"choice_finished", "final", "error"}:
            self.finished = True
        return event

    def begin_resume(self, failure):
        self.confirmed = False
        self.failure = failure
        self.resumes += 1
        self.elapsed_offset = self.elapsed

    def can_resume(self):
        return self.resumable and not self.finished and self.resumes < MAX_STREAM_RESUMES

    def resume(self):
        return {"token_ids": list(self.token_ids), "text": self.text}

    def request(self, body):
        return {**body, "resume": self.resume()} if self.token_ids else body
