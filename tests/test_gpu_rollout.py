from tests.test_rl_train import _bridge, _BridgeEnv, _BridgeGlueTokenizer


def test_bridge_keeps_live_transcript_without_per_turn_snapshots():
    # Repeated replies must remain distinct, even when they match the opening prompt.
    prompt = [{"role": "user", "content": "next"}]
    env = _BridgeEnv(prompt=prompt, done_after=99)
    samples = []
    bridge = _bridge(
        env,
        max_turns=17,
        tokenizer=_BridgeGlueTokenizer(),
        on_episode_scored=lambda *args: samples.append(args),
        score_batch_size=1,
    )
    try:
        prefix = [42]
        bridge.start({"session_id": "a", "index": 0, "prompt_ids": prefix})
        transcript = []
        for turn in range(17):
            truncated = turn == 16
            result = bridge.step(
                {
                    "session_id": "a",
                    "turn_ordinal": turn,
                    "accepted_prefix": prefix,
                    "response_ids": [turn],
                    "image_count": 0,
                    "image_digests": [],
                    "completion_text": str(turn),
                    "truncated": truncated,
                }
            )
            assert result["terminal"] is truncated
            assert result["messages"] == ([] if truncated else prompt)
            if not truncated:
                transcript.extend([{"role": "assistant", "content": str(turn)}, *prompt])
                prefix.extend([turn, *map(ord, "next")])

        session = bridge._sessions["a"]
        assert session["messages"] == prompt + transcript
        assert not session.get("turns"), "retaining every transcript prefix costs quadratic space"
        assert bridge.score({"session_id": "a", "turn_count": 16}) == {"score": 1.0}
        assert env.scored[0]["messages"] == prompt + transcript
        aborted = {"role": "assistant", "content": "16"}
        assert samples == [(prompt, [*transcript, aborted], 1.0)]
        assert bridge.turn_accounting()["turn_records"] == 17
    finally:
        bridge.shutdown()
