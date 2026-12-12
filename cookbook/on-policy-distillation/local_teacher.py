"""A minimal local teacher: /v1/completions with echo + prompt logprobs for one HF model.

For trying the recipe without a hosted teacher. Needs torch and transformers in the Python
that runs it (pip install torch transformers); serves on 127.0.0.1 only.

    python local_teacher.py --model Qwen/Qwen3.5-0.8B --port 8011
    export TEACHER_BASE_URL=http://127.0.0.1:8011/v1 TEACHER_MODEL=Qwen/Qwen3.5-0.8B

Implements only what teacher.py uses: a token-id (or text) `prompt`, `echo: true` and
`logprobs`, returning OpenAI-style `choices[0].logprobs.token_logprobs` (first entry None).
It never generates; max_tokens is accepted and ignored.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def build_scorer(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
    lock = threading.Lock()

    def score(prompt):
        ids = (
            tokenizer.encode(prompt, add_special_tokens=False)
            if isinstance(prompt, str)
            else prompt
        )
        with lock, torch.no_grad():
            logits = model(torch.tensor([ids], device=device)).logits[0].float()
            logprobs = torch.log_softmax(logits[:-1], dim=-1)
            picked = logprobs.gather(-1, torch.tensor(ids[1:], device=device)[:, None])[:, 0]
        return ids, [None, *picked.tolist()], tokenizer.convert_ids_to_tokens(ids)

    return score


def handler_for(score, model_id):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not body.get("echo"):
                self.send_error(400, "this teacher only serves echo=true scoring")
                return
            _ids, token_logprobs, tokens = score(body["prompt"])
            payload = json.dumps(
                {
                    "object": "text_completion",
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "finish_reason": "length",
                            "logprobs": {"tokens": tokens, "token_logprobs": token_logprobs},
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler_for(build_scorer(args.model), args.model)
    )
    print(f"teacher {args.model} on http://127.0.0.1:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
