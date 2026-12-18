"""Models whose native chat templates are qualified for tool calling.

A dependency-free leaf: serving imports it, so it must stay out of the training catalog graph
(see ``flash/serving/app/modal_sources.py``).
"""

# Native templates qualified against the shared Qwen3 coder grammar and replay contract.
# New model families must pass the tool-template matrix before joining this set.
TOOL_CALLING_MODELS = frozenset(
    {
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-0.8B-Base",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-9B-Base",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen3.6-35B-A3B",
    }
)
