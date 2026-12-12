# self-play: two players, one policy (Nim)

**Algorithm:** `custom` (`self_play.py`) · **Model:** `Qwen/Qwen3.5-0.8B-Base` · **Expected
cost:** under $0.50 for 6 steps

## What and why

Built-in GRPO trains one agent against a fixed environment. Self-play needs the opponent to be
the policy itself, so it is a custom loop: the script plays both seats of a game with the same
model, scores the finished game, and credits every move of the winner +1 and every move of the
loser -1 (zero-sum). The curriculum comes for free: as the policy improves, so does its
opponent.

The game is Nim: a pile of sticks, take 1-3 per turn, whoever takes the last stick wins. It has
a known optimal strategy (take `pile % 4`), which makes progress measurable.

- `environment.py` holds the rules (`move_prompt`, `parse_move`, `move_score`) and the
  starting piles (5-20 train, 21-28 eval). Its single-move reward grades one move
  (1.0 winning move, 0.3 other legal move, 0.0 illegal), which `flash env test` exercises.
- `self_play.py` plays 6 games per step (each move is one `sample`), forfeits a player on an
  illegal or unparsable move, and trains every move with
  `flash.custom.rl_losses.importance_sampling_loss_fn` (truncated at ratio 2), averaged over
  moves and accumulated across several `forward_backward_custom` calls before one `optim_step`.
  It logs illegal-move rate, game length and first-player win rate per step, and greedy
  `optimal_move_rate` on winning positions before and after.

To adapt it to another game, replace the three rule functions and `play()`; for asymmetric
games, give each seat its own prompt.

## Run

```bash
pip install 'freesolo-flash>=1.5.48' freesolo
cd cookbook/self-play
flash env test .
flash env push --project <project-uuid> --name self-play .
# set project and [environment] id in configs/self_play.toml, then
flash train configs/self_play.toml --cost
flash train configs/self_play.toml       # keep it running
```

## Verified run

See the table in [../README.md](../README.md).
