"""Stopping a reward bridge releases its listener and request workers."""

import io
import json
import threading
import urllib.request
from unittest.mock import Mock

import pytest

from flash.engine.worker.train.rl.rollout.multi_turn import start_reward_server


def test_reward_server_shutdown_releases_socket_and_worker_threads():
    existing_threads = set(threading.enumerate())
    server, url = start_reward_server(lambda index, solution: 1.0, example_count=1)
    try:
        request = urllib.request.Request(
            f"{url}/score",
            data=json.dumps({"index": 0, "solution_str": "answer"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"score": 1.0}
        request_workers = [
            thread
            for thread in set(threading.enumerate()) - existing_threads
            if thread.name.startswith("flash-bridge")
        ]
        assert request_workers
        server.shutdown()
        assert server.socket.fileno() == -1
        for thread in request_workers:
            thread.join(timeout=1)
            assert not thread.is_alive()
    finally:
        server.shutdown()
        server.server_close()


def _score_request():
    payload = b'{"index":0,"solution_str":"answer"}'
    return Mock(
        path="/score",
        headers={"Content-Length": str(len(payload))},
        rfile=io.BytesIO(payload),
        close_connection=False,
    )


@pytest.mark.parametrize(
    ("write_headers", "error"),
    [(True, ConnectionResetError), (False, BrokenPipeError), (False, ConnectionAbortedError)],
)
def test_reward_client_disconnect_does_not_repeat_scoring(write_headers, error, capsys):
    score = Mock(return_value=1.0)
    server, _ = start_reward_server(score, example_count=1)
    try:
        request = _score_request()
        write = request.end_headers if write_headers else request.wfile.write
        write.side_effect = error()
        server.RequestHandlerClass.do_POST(request)
        assert request.close_connection is True
        score.assert_called_once_with(0, "answer")
        write.assert_called_once()
        assert (
            f"reward client disconnected sending 200 for /score ({error.__name__})"
            in capsys.readouterr().out
        )
    finally:
        server.shutdown()


def test_reward_disconnect_does_not_mask_scoring_or_other_write_errors(capsys):
    score = Mock(side_effect=BrokenPipeError("scoring backend lost"))
    server, _ = start_reward_server(score, example_count=1)
    try:
        request = _score_request()
        request.wfile.write.side_effect = OSError("unexpected write failure")
        with pytest.raises(OSError, match="unexpected write failure"):
            server.RequestHandlerClass.do_POST(request)
        # A disconnect in the scoring backend remains an environment service outage.
        request.send_response.assert_called_once_with(502)
        assert "scoring backend lost" in capsys.readouterr().out
        score.assert_called_once_with(0, "answer")
    finally:
        server.shutdown()
