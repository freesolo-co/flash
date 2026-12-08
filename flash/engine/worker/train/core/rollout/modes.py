"""GRPO rollout scheduling modes shared by the parent runner and the verl child."""

SYNC = "sync"
APRIL = "april"
ROLLOUT_MODES = frozenset({SYNC, APRIL})

# APRIL keeps one extra full batch generating beyond the step being trained. When a step has
# enough complete groups, the rest are aborted and resumed under the next policy.
APRIL_WARMUP_BATCHES = 1
# A trajectory may span at most this many policy versions. Wait (dropless) rather than discard
# rollouts that reach it: the APRIL simulation showed that dropping rollouts (abort-and-restart) biases
# training against long responses, and the long tail is exactly what APRIL resumes.
APRIL_MAX_POLICY_SPAN = 4
