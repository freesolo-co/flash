"""Teacher logprobs on the student's own tokens, from any OpenAI-compatible /v1/completions.

The endpoint must accept token-id prompts and return prompt logprobs with ``echo: true``
(vLLM, SGLang, Fireworks and the bundled local_teacher.py do). The teacher must share the
student's tokenizer (any Qwen3.5/3.8 model for a Qwen3.5 student): ids are sent as-is, never
re-tokenized, so every logprob lines up with exactly one student token.

Configure with environment variables (nothing secret lives in code or TOML):

    TEACHER_BASE_URL     e.g. https://api.fireworks.ai/inference/v1 or http://127.0.0.1:8011/v1
    TEACHER_MODEL        the teacher model id at that endpoint
    TEACHER_API_KEY_ENV  NAME of the variable holding the API key (default TEACHER_API_KEY);
                         unset or empty variable = no Authorization header (local servers)
"""

from __future__ import annotations

import json
import os
import urllib.request


class CompletionsTeacher:
    def __init__(self, base_url=None, model=None, api_key_env=None, timeout=120):
        self.base_url = (base_url or os.environ.get("TEACHER_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("TEACHER_MODEL", "")
        if not self.base_url or not self.model:
            raise ValueError("set TEACHER_BASE_URL and TEACHER_MODEL (see teacher.py)")
        key_name = api_key_env or os.environ.get("TEACHER_API_KEY_ENV", "TEACHER_API_KEY")
        self.api_key = os.environ.get(key_name, "")
        self.timeout = timeout

    def logprobs(self, prompt, completion):
        """The teacher's logprob of each completion token given everything before it."""
        tokens = [*prompt, *completion]
        body = {
            "model": self.model,
            "prompt": tokens,
            "max_tokens": 1,
            "echo": True,
            "logprobs": 1,
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/completions", json.dumps(body).encode(), headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            choice = json.load(response)["choices"][0]
        scored = choice["logprobs"]["token_logprobs"]
        if len(scored) < len(tokens):
            raise ValueError(
                f"teacher echoed {len(scored)} logprobs for {len(tokens)} prompt tokens; the "
                "endpoint must support echo with token-id prompts"
            )
        # entry i scores tokens[i]; the completion starts at len(prompt).
        return [float(value) for value in scored[len(prompt) : len(tokens)]]
