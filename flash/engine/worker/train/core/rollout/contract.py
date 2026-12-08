"""V1 request identity and token semantics shared by generation and training.

Log probabilities are natural logs of the sampled token given the preceding token
prefix, recorded during generation. V1 names raw and processed distributions
separately; an adapter must never silently translate between them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass, fields

PROTOCOL_VERSION = 1
LOGPROB_DEFINITIONS = frozenset({"raw_logprobs", "processed_logprobs"})


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"rollout {name} must be an integer >= {minimum}")
    return value


def text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"rollout {name} must be a nonempty string")
    return value


def exact_fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("rollout contract has an invalid field set")


@dataclass(frozen=True)
class PolicyIdentity:
    run_id: str
    base_revision: str
    tokenizer_digest: str
    template_digest: str
    policy_version: int
    adapter_revision: str

    def __post_init__(self):
        text(self.run_id, "run_id")
        if not isinstance(self.base_revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", self.base_revision
        ):
            raise ValueError("rollout base_revision must be an immutable commit")
        for name in ("tokenizer_digest", "template_digest"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(
                r"[0-9a-f]{64}", getattr(self, name)
            ):
                raise ValueError(f"rollout {name} must be a SHA256 digest")
        integer(self.policy_version, "policy_version")
        text(self.adapter_revision, "adapter_revision")

    @classmethod
    def decode(cls, value):
        exact_fields(value, (item.name for item in fields(cls)))
        return cls(**value)

    def encode(self):
        return asdict(self)


@dataclass(frozen=True)
class RolloutRequest:
    protocol_version: int
    policy: PolicyIdentity
    optimizer_step: int
    sample_index: int
    rollout_ordinal: int
    attempt_id: str
    turn_index: int
    request_id: str
    prompt_digest: str
    logprob_definition: str

    def __post_init__(self):
        if type(self.protocol_version) is not int or self.protocol_version != PROTOCOL_VERSION:
            raise ValueError("unsupported rollout protocol version")
        if not isinstance(self.policy, PolicyIdentity):
            raise ValueError("rollout policy must be a PolicyIdentity")
        for name in ("optimizer_step", "sample_index", "rollout_ordinal", "turn_index"):
            integer(getattr(self, name), name, 1 if name == "optimizer_step" else 0)
        for name in ("attempt_id", "request_id", "prompt_digest"):
            text(getattr(self, name), name)
        if self.logprob_definition not in LOGPROB_DEFINITIONS:
            raise ValueError("unsupported rollout logprob definition")

    @classmethod
    def decode(cls, value):
        exact_fields(value, (item.name for item in fields(cls)))
        return cls(**dict(value, policy=PolicyIdentity.decode(value["policy"])))

    def encode(self):
        return asdict(self)


def validate_tokens(token_ids, logprobs):
    for token in token_ids:
        integer(token, "token id")
    if logprobs is None or len(token_ids) != len(logprobs):
        raise ValueError("rollout logprobs must align exactly with tokens")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value > 0
        for value in logprobs
    ):
        raise ValueError("rollout logprobs must be finite nonpositive natural logs")


def token_digest(prompt, response, logprobs, mask):
    """Bind queue tensors using their transport precision (float32 logprobs)."""
    validate_tokens(response, logprobs)
    for token in prompt:
        integer(token, "prompt token id")
    if len(mask) != len(response) or any(type(x) is not int or x not in (0, 1) for x in mask):
        raise ValueError("rollout loss mask must be token aligned and binary")
    logs = [struct.unpack("!f", struct.pack("!f", value))[0] for value in logprobs]
    return digest([prompt, response, logs, mask])


RESULT_NAMES = ("request", "load_ack", "termination", "sampling", "token_digest")
SEGMENT_NAMES = (
    "index",
    "policy",
    "load_ack",
    "termination",
    "prompt_digest",
    "token_count",
    "token_digest",
)


def validate_result_header(request, result, *, partial=False):
    exact_fields(result, (*RESULT_NAMES, "segments") if partial else RESULT_NAMES)
    if RolloutRequest.decode(result["request"]) != request:
        raise ValueError("rollout result does not match its requested policy or attempt")
    text(result["load_ack"], "load acknowledgement")
    if result["termination"] not in {"stop", "length", "cancelled"}:
        raise ValueError("unknown rollout termination reason")
    if not isinstance(result["sampling"], dict) or not result["sampling"]:
        raise ValueError("rollout result is missing effective sampling parameters")
    if result["termination"] == "cancelled":
        raise ValueError("cancelled rollout cannot be accepted for training")


def validate_result(request, result, token_ids, logprobs, *, prompt_ids=None, partial=False):
    validate_result_header(request, result, partial=partial)
    validate_tokens(token_ids, logprobs)
    if result["token_digest"] != digest([token_ids, logprobs]):
        raise ValueError("rollout result token/probability digest mismatch")
    if partial:
        if prompt_ids is None:
            raise ValueError("partial rollout validation requires the turn's prompt tokens")
        validate_segments(request, result, len(token_ids))
        offset = 0
        for segment in result["segments"]:
            end = offset + segment["token_count"]
            if segment["prompt_digest"] != digest(list(prompt_ids) + list(token_ids[:offset])):
                raise ValueError("partial rollout segment resumed from a different context")
            if segment["token_digest"] != digest([token_ids[offset:end], logprobs[offset:end]]):
                raise ValueError("partial rollout segment token/probability digest mismatch")
            offset = end


def same_lineage(policy, reference):
    """Whether two policy identities differ only in their version within one run."""
    return (
        policy.run_id,
        policy.base_revision,
        policy.tokenizer_digest,
        policy.template_digest,
    ) == (
        reference.run_id,
        reference.base_revision,
        reference.tokenizer_digest,
        reference.template_digest,
    ) and policy.adapter_revision == f"{policy.run_id}/policy/{policy.policy_version}"


def validate_segments(request, result, token_count):
    """Check one turn's partial-rollout segments; return the policy versions that generated it.

    APRIL aborts unfinished generations before each weight update and resumes them, under the next
    policy, from the tokens they already produced. A turn is then a sequence of segments: every
    segment but the last was cancelled by that abort, the last ended normally, and each records the
    policy the engine had acknowledged when it was admitted. Versions never decrease, start no
    earlier than the policy the turn was requested under, and share that policy's run lineage.
    """
    segments = result.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("partial rollout result must list its generation segments")
    previous = request.policy.policy_version
    if not same_lineage(request.policy, request.policy):
        raise ValueError("partial rollout request policy has an invalid adapter lineage")
    total = 0
    versions = []
    previous_index = -1
    for index, segment in enumerate(segments):
        exact_fields(segment, SEGMENT_NAMES)
        # engine segment numbers increase; a structured-output turn interrupted by a pause restarts
        # from its prompt, so the dropped attempt's numbers are skipped. the first kept segment must
        # start from the requested context and each later one from the tokens before it.
        segment_index = integer(segment["index"], "segment index")
        if segment_index <= previous_index:
            raise ValueError("partial rollout segments are out of order")
        previous_index = segment_index
        policy = PolicyIdentity.decode(segment["policy"])
        if not same_lineage(policy, request.policy):
            raise ValueError("partial rollout segment policy belongs to another run")
        if policy.policy_version < previous:
            raise ValueError("partial rollout segment policy versions must not decrease")
        previous = policy.policy_version
        versions.append(previous)
        text(segment["load_ack"], "segment load acknowledgement")
        text(segment["prompt_digest"], "segment prompt digest")
        text(segment["token_digest"], "segment token digest")
        total += integer(segment["token_count"], "segment token count")
        last = index == len(segments) - 1
        if not last and segment["termination"] != "cancelled":
            raise ValueError("only the final partial rollout segment may end normally")
        if last and segment["termination"] not in {"stop", "length", "cancelled"}:
            raise ValueError("unknown partial rollout segment termination")
    if segments[0]["prompt_digest"] != request.prompt_digest:
        raise ValueError("partial rollout does not start from its requested context")
    if total != token_count:
        raise ValueError("partial rollout segments do not cover the turn's tokens")
    final = segments[-1]["termination"]
    if result["termination"] != ("length" if final == "cancelled" else final):
        raise ValueError("partial rollout termination does not match its final segment")
    if final == "cancelled" and token_count != result["sampling"].get("max_tokens"):
        raise ValueError("a cancelled final segment must end exactly at the token limit")
    return min(versions), max(versions)
