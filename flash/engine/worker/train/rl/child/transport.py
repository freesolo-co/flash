"""Keep the contract's request ID intact across upstream load balancing."""

import asyncio

from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient
from verl.workers.rollout.replica import TokenOutput

from flash.engine.worker.train.core.child.rollout_contract import RESULT_FIELD, SEGMENT_FIELD
from flash.engine.worker.train.core.rollout.contract import digest

_ABORTED = ("aborted", "abort")


class RolloutContractTransport(LLMServerClient):
    def _vllm_request_id(self, request_id):
        # the agent already supplies a fresh UUID for every generation turn.
        return request_id


class PartialRolloutContractTransport(FullyAsyncLLMServerClient):
    """Resume aborted generations (APRIL) and fold their segments into one turn result.

    Upstream's FullyAsyncLLMServerClient resumes the same way but merges only tokens, so every
    segment's contract evidence would be lost. Each call here carries its segment index; the server
    stamps the policy that generated it, and the merged result lists every segment so training can
    verify the whole chain (see ``validate_segments``).
    """

    def _vllm_request_id(self, request_id):
        return request_id

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        params = dict(sampling_params)
        limit = params.get("max_tokens")
        if limit is None:
            limit = self._configured_response_length()
        if type(limit) is not int or limit <= 0:
            raise ValueError("partial rollouts require an explicit positive max_tokens")
        if SEGMENT_FIELD in params:
            raise ValueError("rollout segment envelope was already attached")
        # a grammar cannot resume mid-response: an interrupted structured-output turn restarts from
        # its prompt under the new policy, and the aborted attempt is dropped from the turn
        restart = params.get("structured_outputs") is not None
        token_ids, log_probs, results, versions = [], [], [], []
        first_extra = None
        calls = 0
        while True:
            call = dict(params, max_tokens=limit - len(token_ids))
            call[SEGMENT_FIELD] = {"index": calls}
            calls += 1
            output = await super(FullyAsyncLLMServerClient, self).generate(
                request_id,
                prompt_ids=list(prompt_ids) + token_ids,
                sampling_params=call,
                **kwargs,
            )
            result = output.extra_fields.pop(RESULT_FIELD, None)
            if not isinstance(result, dict) or "segment" not in result:
                raise ValueError("partial rollout server returned no segment evidence")
            if first_extra is None:
                first_extra = dict(output.extra_fields)
            token_ids.extend(output.token_ids)
            log_probs.extend(output.log_probs or [])
            results.append((result, len(output.token_ids)))
            if output.extra_fields.get("global_steps") is not None:
                versions.append(int(output.extra_fields["global_steps"]))
            aborted = output.stop_reason in _ABORTED
            if not aborted or len(token_ids) >= limit:
                break
            if restart:
                token_ids, log_probs, results, versions = [], [], [], []
                first_extra = None
            # upstream waits the same interval before resuming an aborted request
            await asyncio.sleep(1)
        last_result = results[-1][0]
        termination = last_result["termination"]
        if termination == "cancelled":
            termination = "length"
        merged = {
            "request": results[0][0]["request"],
            "load_ack": last_result["load_ack"],
            "termination": termination,
            "sampling": results[0][0]["sampling"],
            "token_digest": digest([token_ids, log_probs]),
            "segments": [
                {
                    "index": result["segment"]["index"],
                    "policy": result["segment"]["policy"],
                    "load_ack": result["load_ack"],
                    "termination": result["termination"],
                    "prompt_digest": result["segment"]["prompt_digest"],
                    "token_count": count,
                    "token_digest": result["token_digest"],
                }
                for result, count in results
            ],
        }
        extra = dict(output.extra_fields)
        extra[RESULT_FIELD] = merged
        if "num_cached_tokens" in first_extra:
            extra["num_cached_tokens"] = first_extra["num_cached_tokens"]
        if versions:
            extra["global_steps"] = versions[-1]
            extra["min_global_steps"] = min(versions)
            extra["max_global_steps"] = max(versions)
        if termination == "length":
            extra["finish_reason"] = "length"
        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            stop_reason="completed",
            num_preempted=output.num_preempted,
            extra_fields=extra,
        )
