# search-tool-rl: multi-turn RL with a native search tool (Search-R1 style)

**Algorithm:** built-in `grpo`, multi-turn, native `tool_schemas` · **Model:**
`Qwen/Qwen3.5-9B-Base` · **Expected cost:** about $0.15 for the 4-step smoke config
(`flash train configs/rl.toml --cost`); real multi-turn runs cost a multiple of single-turn
ones because every turn gets the full completion budget again

## What and why

Questions are about invented towns, so the model cannot answer from memory: it has to call
`search(query)`, read the returned passages and answer. RL teaches it to search, read and stop.
Flash handles the tool plumbing: it renders the declared tool with the chat template's own
`tools=`, parses each turn with the serving tool-call parser and hands `step_episode` the
OpenAI-shaped call. The environment only executes the call and returns `role: "tool"` replies.

- `make_dataset.py` writes a 40-passage corpus (`dataset/corpus.jsonl`) and 128 train /
  32 eval questions.
- `environment.py` declares one tool, runs a dependency-free keyword search (top 2 passages)
  and ends the episode when the model replies without a tool call, or after 4 turns.
  Reward: 1.0 for `Answer: <gold>`; 0.2 for a wrong answer after at least one search (cold-start
  shaping); 0.0 otherwise. `metadata.correct` and `metadata.searches` are logged.
- `configs/rl.toml` is a 4-step smoke shape; `max_context_tokens` covers the whole episode.

Swap the toy search for a real index (BM25, a vector store, a web API) inside `search()`. If it
needs a key, read it from `os.environ` and list the variable name in `[environment] secrets`.

## Run

```bash
cd cookbook/search-tool-rl
flash env test .
flash env push --project <project-uuid> --name search-tool-rl .
# set project and [environment] id in configs/rl.toml, then
flash train configs/rl.toml --cost
flash train configs/rl.toml --background
flash runs log <run-id>
```

Per-turn credit (`credit_assignment = "per_turn"`) is not supported for tool-calling
environments; this recipe uses the default episode-level reward.

## Verified run

See the table in [../README.md](../README.md).
