"""Bind the pinned vLLM weight-sync hooks to the engine-independent V1 contract."""

import asyncio

from flash.engine.worker.train.core.rollout.contract import (
    RolloutRequest,
    digest,
    integer,
    validate_tokens,
)
from flash.engine.worker.train.core.rollout.identity import model_identity, policy_identity
from flash.engine.worker.train.core.rollout.lifecycle import PolicyLease

REQUEST_FIELD = "_flash_rollout_request"
RESULT_FIELD = "flash_rollout_result"
# april rollout mode: which resumption of the request this call generates (0 = first)
SEGMENT_FIELD = "_flash_rollout_segment"
# april: a segment resubmitted while new weights load waits this long for their acknowledgement.
# the transport resumes an aborted segment after ~1 s, but a weight sync takes longer.
POLICY_LOAD_WAIT_SECONDS = 900


class RolloutContractServer:
    """Mixin for the Flash vLLM server; GRPO cannot opt out of validation."""

    def _contract(self):
        if self.model_config.runtime_options.get("algorithm") != "grpo":
            return None
        if not hasattr(self, "_policy_lease"):
            self._policy_lease = PolicyLease()
            self._policy_identity = model_identity(self.model_config)
            self._weights_received = False
            self._partial = self.model_config.runtime_options.get("rollout_mode") == "april"
            self._policy_loaded = asyncio.Event()
        return self._policy_lease

    def _unload_policy(self, lease):
        lease.invalidate()
        self._policy_loaded.clear()

    async def _await_loaded_policy(self, lease):
        """April only: wait out a weight sync instead of failing the resumed segment.

        verl aborts in-flight requests before a sync and the transport resubmits each aborted
        segment about a second later, usually before the new weights are acknowledged. The
        segment then runs under the newly loaded policy (``admit_segment`` checks lineage and
        version). A sync that never acknowledges still fails the request after the timeout.
        """
        while lease.ack is None:
            try:
                await asyncio.wait_for(self._policy_loaded.wait(), POLICY_LOAD_WAIT_SECONDS)
            except TimeoutError:
                raise ValueError(
                    "rollout requested policy has not been acknowledged as loaded"
                ) from None

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):  # noqa: ASYNC109
        # upstream RPC signature; timeout is forwarded to the engine.
        lease = self._contract()
        loading = isinstance(method, str) and method.startswith("update_weights")
        if lease is not None and loading:
            self._unload_policy(lease)
            self._weights_received = False
            if method != "update_weights_from_ipc":
                raise ValueError("rollout V1 supports full weight synchronization only")
        result = await super().collective_rpc(method, timeout=timeout, args=args, kwargs=kwargs)
        if lease is not None and loading:
            self._weights_received = True
        return result

    async def abort_all_requests(self, reset_prefix_cache=True, reject_request=False, **kwargs):
        # upstream pauses admission and aborts every in-flight request before each weight sync;
        # abort_only cancels requests but keeps admission open, so it is not a pause.
        result = await super().abort_all_requests(
            reset_prefix_cache=reset_prefix_cache, reject_request=reject_request, **kwargs
        )
        lease = self._contract()
        if lease is not None and not kwargs.get("abort_only", False):
            lease.halt()
        return result

    async def resume_engine_generation(self):
        lease = self._contract()
        if lease is not None:
            lease.resume()
        return await super().resume_engine_generation()

    async def set_global_steps(self, global_steps):
        lease = self._contract()
        if lease is not None:
            if not self._weights_received:
                raise ValueError(
                    "rollout policy acknowledgement requires successful weight loading"
                )
            self._unload_policy(lease)
            self._weights_received = False
            policy = policy_identity(self._policy_identity, global_steps)
            result = await super().set_global_steps(global_steps)
            lease.acknowledge(policy)
            self._policy_loaded.set()
            return result
        return await super().set_global_steps(global_steps)

    async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
        lease = self._contract()
        if lease is None:
            return await super().generate(
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                request_id=request_id,
                **kwargs,
            )
        params = dict(sampling_params)
        request = RolloutRequest.decode(params.pop(REQUEST_FIELD, None))
        segment = params.pop(SEGMENT_FIELD, None)
        if (segment is not None) != self._partial:
            raise ValueError("rollout segment envelope does not match the rollout mode")
        if segment is not None and (not isinstance(segment, dict) or set(segment) != {"index"}):
            raise ValueError("rollout segment envelope has an invalid field set")
        index = 0 if segment is None else integer(segment["index"], "segment index")
        prompt_digest = digest(prompt_ids)
        if request.request_id != request_id or (
            index == 0 and request.prompt_digest != prompt_digest
        ):
            raise ValueError("rollout request id or prompt does not match its envelope")
        if request.logprob_definition != self.config.logprobs_mode:
            raise ValueError("rollout logprob definition does not match the engine")
        if not params.get("logprobs"):
            raise ValueError("rollout V1 requires generation-time token logprobs")
        if (
            request.logprob_definition == "processed_logprobs"
            and params.get("temperature", 1.0) < 1e-5
        ):
            raise ValueError("processed rollout logprobs require stochastic sampling")
        if self._partial:
            await self._await_loaded_policy(lease)
            acknowledgement, policy = lease.admit_segment(request, index)
        else:
            acknowledgement, policy = lease.admit(request), None
        output = await super().generate(
            prompt_ids=prompt_ids,
            sampling_params=params,
            request_id=request_id,
            **kwargs,
        )
        cancelled = output.stop_reason in ("aborted", "abort")
        # verl pauses and aborts generation before every sleep and weight load, so a cancelled
        # segment's tokens all came from the policy that admitted it. a partial rollout's completed
        # segment may be delivered after the next load when it finished just before the pause; it
        # is accepted only if its policy was retired by a recorded pause. anything else that
        # outlived its acknowledgement fails closed.
        if not (self._partial and cancelled):
            lease.finish(acknowledgement, halted_ok=self._partial)
        engine_prompt_digest = output.extra_fields.pop("_flash_engine_prompt_digest", None)
        if not cancelled and engine_prompt_digest != prompt_digest:
            raise ValueError("rollout engine conditioning tokens do not match its request")
        if not cancelled or self._partial:
            if cancelled and not output.token_ids and output.log_probs is None:
                # aborted before its first token (queued behind the pause): an empty segment
                output.log_probs = []
            # a partial rollout keeps a cancelled segment's tokens, so they must be well formed too
            validate_tokens(output.token_ids, output.log_probs)
        result = {
            "request": request.encode(),
            "load_ack": acknowledgement,
            "termination": "cancelled" if cancelled else output.extra_fields["finish_reason"],
            "sampling": output.extra_fields.pop("_flash_effective_sampling", {}),
            "token_digest": digest([output.token_ids, output.log_probs]),
        }
        if self._partial:
            result["segment"] = {
                "index": index,
                "policy": policy.encode(),
                "prompt_digest": prompt_digest,
            }
        output.extra_fields[RESULT_FIELD] = result
        return output

    def _postprocess_output(self, output, final_res, sampling_params):
        output = super()._postprocess_output(output, final_res, sampling_params)
        if self._contract() is not None:
            import msgspec

            if output.stop_reason != "aborted":
                # RequestOutput carries the engine's tokens after multimodal expansion,
                # not the deduplicated placeholders passed to engine.generate().
                prompt_ids = getattr(final_res, "prompt_token_ids", None)
                if prompt_ids is None:
                    raise ValueError("rollout engine did not report its conditioning tokens")
                output.extra_fields["_flash_engine_prompt_digest"] = digest(prompt_ids)
            # capture the effective engine parameters after upstream applies defaults/caps.
            output.extra_fields["_flash_effective_sampling"] = {
                name: msgspec.to_builtins(getattr(sampling_params, name))
                for name in sampling_params.__struct_fields__
            }
        return output
