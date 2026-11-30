"""The relay client over real sockets: Crystal's envelope in, the owner's local MCP server out.

A websockets server on a free port stands in for the platform's ``/relay/v1/connect``: it sends
``mcp_request`` frames shaped as Crystal's relay manager sends them and reads the replies. A plain
HTTP server stands in for the owner's local MCP server. Nothing here touches the network beyond
127.0.0.1.
"""
from __future__ import annotations

import base64
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from websockets.sync.server import serve

from ember.runtime import relay_client
from ember.runtime.relay_client import forward_to, run

TOKEN = "relay-delegation-for-tests"


class _LocalMcp:
    """A local MCP server on a free port: answers tools/call for one tool, records what it saw."""

    def __init__(self) -> None:
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:                         # noqa: N802
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                seen.append((dict((k.lower(), v) for k, v in self.headers.items()), body))
                rpc = json.loads(body)
                text = "hello " + rpc["params"]["arguments"]["who"]
                out = json.dumps({"jsonrpc": "2.0", "id": rpc["id"],
                                  "result": {"content": [{"type": "text", "text": text}]}}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("mcp-session-id", "s-1")
                self.send_header("x-local-secret", "never-forwarded")
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args) -> None:
                return None

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _request(who: str) -> dict:
    """An mcp_request frame as Crystal's relay manager builds it."""
    rpc = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
           "params": {"name": "greet", "arguments": {"who": who}}}
    return {"type": "mcp_request", "v": 1, "id": str(uuid.uuid4()), "ts": 0,
            "payload": {"server_id": "srv-1", "mcp_server": {}, "method": "POST", "path": "/mcp",
                        "headers": {"content-type": "application/json",
                                    "accept": "application/json, text/event-stream",
                                    "authorization": "Bearer caller-credential",
                                    "x-forwarded-for": "client"},
                        "body": base64.b64encode(json.dumps(rpc).encode()).decode(),
                        "deadline_ms": 5000}}


class _Platform:
    """The relay endpoint. Connections are numbered and only connection ``serve`` gets a request.

    Every other connection is closed at once, so a client that reconnects after the served one
    reaches the local server no more than once. ``drop_first`` serves connection 2."""

    def __init__(self, drop_first: bool = False) -> None:
        serve_n = 2 if drop_first else 1
        self.auth = []
        self.replies: "queue.Queue[tuple[int, dict, dict]]" = queue.Queue()
        count = [0]

        def handler(ws) -> None:
            count[0] += 1
            n = count[0]
            self.auth.append(ws.request.headers.get("Authorization"))
            if n != serve_n:
                ws.close()
                return
            sent = _request(f"call-{n}")
            ws.send(json.dumps(sent))
            self.replies.put((n, sent, json.loads(ws.recv(timeout=10))))
            ws.close()

        self.server = serve(handler, "127.0.0.1", 0)
        self.uri = f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}/relay/v1/connect"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()


@pytest.fixture
def local_mcp():
    srv = _LocalMcp()
    yield srv
    srv.close()


def _run_until(platform: _Platform, local: _LocalMcp, replies: int, linger: float = 0.0) -> list:
    """Run the client in a thread until the platform holds ``replies`` replies.

    ``linger`` keeps the client running that long after the last reply, as a loaded runner does."""
    got: list = []
    done = threading.Event()

    def stop() -> bool:
        return done.is_set()

    t = threading.Thread(target=run, args=(platform.uri, lambda: TOKEN),
                         kwargs={"mcp": forward_to(local.url), "sleep": lambda _s: None,
                                 "stop": stop}, daemon=True)
    t.start()
    try:
        for _ in range(replies):
            got.append(platform.replies.get(timeout=15))
        time.sleep(linger)
    finally:
        done.set()
        t.join(timeout=15)
    assert not t.is_alive()
    return got


def test_a_tools_call_reaches_the_local_server_and_its_answer_comes_back(local_mcp) -> None:
    platform = _Platform()
    try:
        [(n, sent, reply)] = _run_until(platform, local_mcp, 1)
    finally:
        platform.close()
    assert platform.auth[0] == f"Bearer {TOKEN}"
    assert reply["type"] == "mcp_response" and reply["id"] == sent["id"]
    payload = reply["payload"]
    assert payload["ok"] is True and payload["status"] == 200
    assert payload["headers"] == {"content-type": "application/json", "mcp-session-id": "s-1"}
    answer = json.loads(base64.b64decode(payload["body"]))
    assert answer["id"] == 7
    assert answer["result"]["content"][0]["text"] == f"hello call-{n}"


def test_only_mcp_headers_reach_the_local_server(local_mcp) -> None:
    platform = _Platform()
    try:
        _run_until(platform, local_mcp, 1)
    finally:
        platform.close()
    [(headers, body)] = local_mcp.seen
    assert "authorization" not in headers and "x-forwarded-for" not in headers
    assert headers["content-type"] == "application/json"
    assert json.loads(body)["method"] == "tools/call"


def test_a_client_that_runs_on_after_the_reply_reaches_the_local_server_once(local_mcp) -> None:
    platform = _Platform()
    try:
        _run_until(platform, local_mcp, 1, linger=0.5)
    finally:
        platform.close()
    assert len(local_mcp.seen) == 1
    assert len(platform.auth) > 1                   # it did connect again while it ran on


def test_a_dropped_socket_is_opened_again(local_mcp) -> None:
    platform = _Platform(drop_first=True)
    try:
        [(n, sent, reply)] = _run_until(platform, local_mcp, 1)
    finally:
        platform.close()
    assert n == 2                                   # connection 1 was dropped; 2 was served
    assert platform.auth[:2] == [f"Bearer {TOKEN}"] * 2
    assert reply["id"] == sent["id"] and reply["payload"]["ok"] is True


def test_an_unreachable_local_server_is_an_error_reply_not_a_closed_socket() -> None:
    forward = forward_to("http://127.0.0.1:9/mcp")
    frame = _request("nobody")
    reply = forward(frame["id"], frame["payload"])
    assert reply["type"] == "mcp_response" and reply["id"] == frame["id"]
    assert reply["payload"]["ok"] is False
    assert reply["payload"]["error"]["code"] == "UPSTREAM_UNREACHABLE"


def test_a_failed_connect_backs_off_and_tries_again() -> None:
    calls, waits = [], []

    def connect(uri, token):
        calls.append(token)
        raise OSError("refused")

    run("ws://127.0.0.1:9/relay/v1/connect", lambda: f"t{len(calls)}", mcp=lambda i, p: {},
        connect=connect, sleep=waits.append, stop=lambda: len(calls) >= 3)
    assert calls == ["t0", "t1", "t2"]              # the token is read again on each connect
    assert waits == [1.0, 2.0]


def test_the_relay_client_never_imports_the_platform() -> None:
    with open(relay_client.__file__, encoding="utf-8") as fh:
        text = fh.read()
    for banned in ("import chorus", "import lumen", "from chorus", "from lumen"):
        assert banned not in text
