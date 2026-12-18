"""Router scorer prompt, shared verbatim by Flash serving and Flash training.

Serving asks the deployed scorer whether a candidate can answer a request as well as the router's
current model; training fits that scorer on the same text. Both sides build the prompt here so the
scorer is queried on exactly what it was trained on.
"""

from typing import Any

SYSTEM_PROMPT = (
    "You decide whether a candidate model can answer a request as well as the reference model. "
    "Reply with only Y or N."
)
POSITIVE_LABEL = "Y"
NEGATIVE_LABEL = "N"
MAX_REQUEST_CHARS = 6000


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, dict) and part.get("type"):
                parts.append(f"[{part['type']}]")
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def _tool_call_text(message: dict[str, Any]) -> list[str]:
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            calls.append(f"[tool call {function.get('name', '')}: {function.get('arguments', '')}]")
    return calls


def _tool_names(tools: Any) -> list[str]:
    names = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.append(function["name"])
    return names


def render_request(messages: Any, tools: Any = None) -> str:
    """Render ``role: content`` lines plus tool schema names, keeping the last 6000 characters."""
    lines = []
    names = _tool_names(tools)
    if names:
        lines.append("tools: " + ", ".join(names))
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        text = "\n".join(
            part
            for part in [_content_text(message.get("content")), *_tool_call_text(message)]
            if part
        )
        lines.append(f"{message.get('role', '')}: {text}")
    return "\n".join(lines)[-MAX_REQUEST_CHARS:]


def scorer_messages(
    candidate: str, current: str, messages: Any, tools: Any = None
) -> list[dict[str, str]]:
    """The chat messages the scorer answers with Y (candidate is as good) or N."""
    user = (
        f"Candidate model: {candidate}\nReference model: {current}\n\n"
        f"Request:\n{render_request(messages, tools)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
