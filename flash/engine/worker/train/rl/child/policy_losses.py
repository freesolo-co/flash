"""Policy losses Flash adds to verl's registry; imported in every process that builds an actor loss.

verl looks a loss up by ``actor.policy_loss.loss_mode`` inside the actor worker
(``verl/workers/utils/losses.py``), so registration must happen in that Ray actor process. The actor
class lives in ``flash.engine.worker.train.core.child.worker``, which imports this module.
"""

from __future__ import annotations

import torch
import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss

from flash.core.policy_loss import FLASH_IMPORTANCE_SAMPLING

# the same stability clamp verl's ratio-based losses apply to the log-ratio before exp().
_LOG_RATIO_CLAMP = 20.0


@register_policy_loss(FLASH_IMPORTANCE_SAMPLING)
def compute_policy_loss_importance_sampling(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config=None,
    rollout_is_weights: torch.Tensor | None = None,
):
    """Unclipped importance-weighted policy gradient: ``-(pi / pi_old) * A`` per token.

    Tinker's ``importance_sampling`` objective. Its gradient is ``-(pi / pi_old) * A * grad log pi``,
    the unbiased off-policy REINFORCE estimator; nothing bounds the ratio, so a token the trainer
    assigns far more mass than the sampler did takes a proportionally larger step. Decoupled mode's
    truncated rollout IS weights, when present, multiply in exactly as for verl's own losses.
    """
    assert config is not None
    log_ratio = torch.clamp(log_prob - old_log_prob, min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
    ratio = torch.exp(log_ratio)
    pg_losses = -advantages * ratio
    if rollout_is_weights is not None:
        pg_losses = pg_losses * rollout_is_weights
    pg_loss = agg_loss(
        loss_mat=pg_losses,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **config.global_batch_info,
    )
    metrics = {"actor/ppo_kl": verl_F.masked_mean(-log_ratio, response_mask).detach().item()}
    return pg_loss, metrics
