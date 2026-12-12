"""An in-process HTTP fake of the Flash Pool GPU worker API, for control-plane tests.

It implements exactly the contract the real worker exposes (sessions, ops, futures, health,
usage) and verifies the same HMAC credentials, so the plane is exercised over real HTTP.
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from flash.server.pool.tokens import admin_token, session_token


class FakeWorker:
    def __init__(self, worker_id: str, base_model: str = "Qwen/Qwen3.5-9B-Base") -> None:
        self.worker_id = worker_id
        self.base_model = base_model
        self.sessions: dict[str, dict] = {}
        self.deleted: list[tuple[str, bool]] = []
        self.created: list[dict] = []
        self.events: list[dict] = []
        self.futures: dict[str, dict] = {}
        self.checkpoints: dict[str, str] = {}
        self.healthy = True
        self.refuse_create = False
        self.lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> FakeWorker:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def add_usage(self, session_id: str, kind: str, tokens: int, org_id: str = "") -> dict:
        with self.lock:
            event = {
                "event_id": f"{self.worker_id}-e{len(self.events)}",
                "session_id": session_id,
                "org_id": org_id or self.sessions.get(session_id, {}).get("org_id", ""),
                "kind": kind,
                "tokens": tokens,
                "at": 1_800_000_000.0 + len(self.events),
            }
            self.events.append(event)
        return event

    # --- request handling -------------------------------------------------------------------

    def _authorized_admin(self, header: str) -> bool:
        return header == f"Bearer {admin_token(self.worker_id)}"

    def _authorized_session(self, header: str, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        return session is not None and header == (
            f"Bearer {session_token(session_id, session['org_id'])}"
        )

    def _route(self, method: str, path: str, query: dict, body: dict, auth: str):
        if path == "/v1/pool/health" and method == "GET":
            if not self._authorized_admin(auth):
                return 401, {"detail": "bad admin token"}
            if not self.healthy:
                return 503, {"detail": "sick"}
            return 200, {
                "worker_id": self.worker_id,
                "base_model": self.base_model,
                "gpu": "H100",
                "sessions_active": len(self.sessions),
                "sessions_paged": 0,
                "queue_depth": 0,
                "cycle_ms_p50": 12.0,
                "mem": {"used_gb": 40},
                "checkpoints": dict(self.checkpoints),
            }
        if path == "/v1/pool/usage" and method == "GET":
            if not self._authorized_admin(auth):
                return 401, {"detail": "bad admin token"}
            after = int((query.get("after") or ["0"])[0])
            page = self.events[after : after + 2]
            return 200, {"events": page, "next_cursor": str(after + len(page))}
        if path == "/v1/pool/sessions" and method == "POST":
            if not self._authorized_admin(auth):
                return 401, {"detail": "bad admin token"}
            if self.refuse_create:
                return 503, {"detail": "full"}
            self.created.append(body)
            self.sessions[body["session_id"]] = body
            return 200, {"session_id": body["session_id"], "state": "active"}
        if path.startswith("/v1/pool/sessions/") and method == "DELETE":
            session_id = path.rsplit("/", 1)[1]
            if not self._authorized_admin(auth):
                return 401, {"detail": "bad admin token"}
            save = bool(body.get("save"))
            self.deleted.append((session_id, save))
            self.sessions.pop(session_id, None)
            checkpoint = f"pool://{self.worker_id}/{session_id}/final" if save else None
            return 200, {"session_id": session_id, "state": "closed", "checkpoint": checkpoint}
        if path == "/v1/pool/ops" and method == "POST":
            if not self._authorized_session(auth, body.get("session_id", "")):
                return 401, {"detail": "bad session token"}
            request_id = uuid.uuid4().hex
            self.futures[request_id] = {"status": "done", "result": {"echo": body}}
            return 200, {"request_id": request_id}
        if path.startswith("/v1/pool/futures/") and method == "GET":
            future = self.futures.get(path.rsplit("/", 1)[1])
            if future is None:
                return 404, {"detail": "unknown future"}
            return 200, {"queue_state": "active", **future}
        return 404, {"detail": "not found"}

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _serve(self, method):
                split = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else {}
                with fake.lock:
                    status, payload = fake._route(
                        method,
                        split.path,
                        parse_qs(split.query),
                        body,
                        self.headers.get("Authorization", ""),
                    )
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

            def do_DELETE(self):
                self._serve("DELETE")

        return Handler


class FakeProvisioner:
    """Rents "VMs" that are fake workers started on demand; records every call."""

    name = "nebius"

    def __init__(self, *, refuse: bool = False) -> None:
        self.refuse = refuse
        self.launched: list = []
        self.terminated: list[str] = []
        self.workers: dict[str, FakeWorker] = {}
        self.dead: set[str] = set()

    def launch(self, spec):
        from flash.providers.core.base import CapacityUnavailableError
        from flash.server.pool.provisioners import Launched

        if self.refuse:
            raise CapacityUnavailableError("no slot")
        self.launched.append(spec)
        worker = FakeWorker(spec.worker_id, spec.base_model).start()
        instance_id = f"vm-{spec.worker_id}"
        self.workers[instance_id] = worker
        return Launched("nebius", instance_id, "eu-north1", spec.gpu, 1.26)

    def address(self, instance_id):
        worker = self.workers.get(instance_id)
        return worker.url if worker else None

    def alive(self, instance_id):
        return instance_id not in self.dead and instance_id not in self.terminated

    def terminate(self, instance_id):
        self.terminated.append(instance_id)
        worker = self.workers.get(instance_id)
        if worker is not None:
            worker.stop()

    def owned(self):
        return [
            (instance_id, w.worker_id)
            for instance_id, w in self.workers.items()
            if instance_id not in self.terminated
        ]

    def stop_all(self):
        for instance_id, worker in self.workers.items():
            if instance_id not in self.terminated:
                worker.stop()
