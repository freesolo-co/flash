"""Policy-load acknowledgement and at-most-once request admission.

Owned by one server event loop; mutations contain no awaits. Weight loading must
invalidate the acknowledgement before touching weights, then acknowledge only
once transfer and cache reset have succeeded. In-flight results fail closed.
"""

from uuid import uuid4

from .contract import PolicyIdentity, RolloutRequest, same_lineage


class PolicyLease:
    def __init__(self):
        self.policy: PolicyIdentity | None = None
        self.ack: str | None = None
        self._last_version = -1
        self._attempts: set[str] = set()
        # acknowledgements whose engine was paused (all generation stopped) before they were
        # retired: a result under one of them finished before any later weight load began.
        self._halted: set[str] = set()

    def invalidate(self):
        self.ack = None

    def acknowledge(self, policy: PolicyIdentity):
        if policy.policy_version <= self._last_version:
            raise ValueError("rollout policy versions must increase within a run")
        self.policy = policy
        self._last_version = policy.policy_version
        self.ack = uuid4().hex
        self._attempts.clear()
        return self.ack

    def admit(self, request: RolloutRequest):
        if self.ack is None or request.policy != self.policy:
            raise ValueError("rollout requested policy has not been acknowledged as loaded")
        if request.request_id in self._attempts:
            raise ValueError("duplicate rollout request; retry with a new attempt identity")
        self._attempts.add(request.request_id)
        return self.ack

    def admit_segment(self, request: RolloutRequest, index: int):
        """Admit one segment of a partial rollout under the policy loaded now.

        The loaded policy must come from the request's run and be at least as new as the policy
        the request named: a resumed segment (or a first segment queued behind a weight update)
        runs under a later version. Each (request, segment) pair is admitted at most once per
        loaded policy. Returns the acknowledgement and the policy that generates the segment.
        """
        if self.ack is None or self.policy is None:
            raise ValueError("rollout requested policy has not been acknowledged as loaded")
        if (
            not same_lineage(self.policy, request.policy)
            or self.policy.policy_version < request.policy.policy_version
        ):
            raise ValueError("rollout segment cannot run under the loaded policy")
        attempt = f"{request.request_id}#{index}"
        if attempt in self._attempts:
            raise ValueError("duplicate rollout segment; resume with the next segment index")
        self._attempts.add(attempt)
        return self.ack, self.policy

    def halt(self):
        """Record that the engine stopped generating under the current policy.

        Call only after every in-flight request was aborted and admission closed, before any weight
        load. A completed result delivered after that load was produced before the pause, entirely
        under the acknowledged policy.
        """
        if self.ack is not None:
            self._halted.add(self.ack)

    def resume(self):
        """Generation restarted: the current policy's results again need it to still be loaded."""
        if self.ack is not None:
            self._halted.discard(self.ack)

    def finish(self, acknowledgement, *, halted_ok=False):
        if self.ack is not None and acknowledgement == self.ack:
            return
        if halted_ok and acknowledgement in self._halted:
            return
        raise ValueError("rollout policy changed during generation")
