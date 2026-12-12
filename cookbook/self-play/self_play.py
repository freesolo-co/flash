"""Multi-agent self-play on Nim (algorithm = "custom").

One policy plays both seats. Each step plays GAMES_PER_STEP games from the environment's
starting piles; every move is one sampled completion. The outcome is zero-sum: each move of
the winner gets advantage +1, each move of the loser -1, and an illegal or unparsable move
forfeits the game on the spot (so the model first learns the rules, then strategy). Moves
train with flash.custom.rl_losses.importance_sampling_loss_fn against the logprobs recorded at
sampling time, averaged per move.

Before and after training it measures greedy `optimal_move_rate` on held-out-free winning
positions (piles not divisible by 4, where taking pile % 4 wins) - a skill a random or
rule-only player does not have.

Run: flash train configs/self_play.toml   (keep the process running)
"""

import json
import random

from environment import move_prompt, move_score, parse_move

from flash.custom.rl_losses import completion_datum, importance_sampling_loss_fn

GAMES_PER_STEP = 6
MAX_MOVES = 16
LEARNING_RATE = 1e-4
ROWS_PER_CALL = 16  # the session's max_batch; one update accumulates several calls


def render(messages):
    """Qwen3.5 chat format with thinking off, exactly as serving renders a generation prompt."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def cut_at(tokens, logprobs, stop_id):
    if stop_id in tokens:
        end = tokens.index(stop_id) + 1
        return tokens[:end], logprobs[:end]
    return tokens, logprobs


async def move(client, pile, seat, stop_id, temperature=1.0):
    prompt = await client.encode(render([{"role": "user", "content": move_prompt(pile, seat)}]))
    sequence = (await client.sample(prompt, max_tokens=8, temperature=temperature))["sequences"][0]
    tokens, logprobs = cut_at(sequence["tokens"], sequence["logprobs"], stop_id)
    return prompt, tokens, logprobs, sequence["text"]


async def play(client, pile, stop_id):
    """One self-play game; returns its moves (with advantages) and a summary."""
    moves, player, winner, illegal = [], 0, None, False
    while winner is None and len(moves) < MAX_MOVES:
        prompt, tokens, logprobs, text = await move(client, pile, "AB"[player], stop_id)
        take = parse_move(text, pile)
        moves.append({"player": player, "datum": completion_datum(prompt, tokens), "old": logprobs})
        if take is None:
            winner, illegal = 1 - player, True  # forfeit
        elif take == pile:
            winner = player
        else:
            pile -= take
            player = 1 - player
    for record in moves:
        record["advantage"] = (
            0.0 if winner is None else (1.0 if record["player"] == winner else -1.0)
        )
    return moves, {"illegal": illegal, "length": len(moves), "first_player_won": winner == 0}


async def optimal_move_rate(client, piles, stop_id):
    hits = 0
    for pile in piles:
        _, _, _, text = await move(client, pile, "A", stop_id, temperature=0)
        hits += move_score(text, pile) == 1.0
    return hits / len(piles)


async def main(client):
    env = client.environment()
    piles = [row["metadata"]["pile"] for row in env.dataset()]
    winning = [pile for pile in piles if pile % 4]
    stop_id = (await client.encode("<|im_end|>"))[0]
    state = client.restored_state
    before = state.get("optimal_before")
    if before is None:
        before = await optimal_move_rate(client, winning, stop_id)
        print(json.dumps({"optimal_move_rate_before": before}), flush=True)
    rng = random.Random(client.step)
    for step in range(client.step, client.config["train"]["max_steps"]):
        moves, games = [], []
        for pile in rng.sample(piles, GAMES_PER_STEP):
            game_moves, summary = await play(client, pile, stop_id)
            moves.extend(game_moves)
            games.append(summary)
        # mean over moves: pre-scale each move's advantage by 1 / (moves * its tokens), sum.
        metrics = {}
        for start in range(0, len(moves), ROWS_PER_CALL):
            chunk = moves[start : start + ROWS_PER_CALL]
            advantages = [
                [m["advantage"] / (len(moves) * len(m["old"]))] * len(m["old"]) for m in chunk
            ]
            loss_fn = importance_sampling_loss_fn(
                advantages, [m["old"] for m in chunk], normalize="sum", max_ratio=2.0
            )
            result = await client.forward_backward_custom(
                [m["datum"] for m in chunk], loss_fn, gradients=True
            )
            metrics = result["metrics"]
        update = await client.optim_step(
            learning_rate=LEARNING_RATE, algorithm_state={"optimal_before": before}
        )
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "moves": len(moves),
                    "illegal_rate": sum(g["illegal"] for g in games) / len(games),
                    "mean_game_length": sum(g["length"] for g in games) / len(games),
                    "first_player_win_rate": sum(g["first_player_won"] for g in games) / len(games),
                    **metrics,
                    **update["metrics"],
                }
            ),
            flush=True,
        )
    after = await optimal_move_rate(client, winning, stop_id)
    print(json.dumps({"optimal_move_rate_before": before, "optimal_move_rate_after": after}))
