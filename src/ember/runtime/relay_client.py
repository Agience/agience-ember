"""The owner's end of the relay socket: one outbound connection that serves a local MCP server.

Crystal answers ``/relay/v1/connect`` and registers the socket's relay server artifact for the
person the token names. Anyone holding Invoke on that artifact then calls it through the hosted
platform, and each call comes down this socket as an ``mcp_request`` frame. This module opens the
socket, posts each request's body to the owner's local MCP server, and sends the server's status,
headers and body back in an ``mcp_response`` frame. The desktop opens no inbound port.

    caller --> platform /{server_id}/mcp --(Invoke checked)--> socket --> Ember --> local MCP server

Three rules hold on every frame:

* Only MCP's own headers pass to the local server. The caller's credentials never leave the
  platform, and nothing the platform adds is forwarded.
* A local server that cannot be reached is an error reply, never an exception, so one dead call
  does not close the socket.
* The token is read again on every connect, so a renewed delegation is used without a restart.

The socket takes only the delegation a person's Origin session narrows to the relay (audience and
actor ``relay``, scope ``relay:host``). A refused token closes the socket, and ``run`` tries again
after its backoff with whatever token the source then gives.
"""
from __future__ import annotations

import base64
import binascii
import json
import logging
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from ember.runtime.relay import Link, Tools, serve_link

logger = logging.getLogger(__name__)

#: The request headers MCP's streamable HTTP transport reads; nothing else reaches the local server.
MCP_REQUEST_HEADERS = ("content-type", "accept", "mcp-session-id", "mcp-protocol-version",
                       "last-event-id")
#: The response headers the caller needs back: the body's type and the session MCP assigned.
MCP_RESPONSE_HEADERS = ("content-type", "mcp-session-id")

#: Seconds between connect attempts; the last value repeats. A connect that succeeds starts over.
BACKOFF: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)

#: post(url, body, headers, timeout) -> (status, headers, body).
Post = Callable[[str, bytes, Dict[str, str], float], Tuple[int, Mapping[str, str], bytes]]
#: connect(uri, token) -> an open Link.
Connect = Callable[[str, str], Link]


def _pick(headers: Mapping[str, Any], names: Sequence[str]) -> Dict[str, str]:
    lower = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    return {n: lower[n] for n in names if n in lower}


def _httpx_post(url: str, body: bytes, headers: Dict[str, str],
                timeout: float) -> Tuple[int, Mapping[str, str], bytes]:
    import httpx
    r = httpx.post(url, content=body, headers=headers, timeout=timeout)
    return r.status_code, r.headers, r.content


def forward_to(url: str, *, post: Optional[Post] = None) -> Callable[[str, dict], dict]:
    """An ``mcp`` answerer for ``answer_frame``: each request's body goes to the MCP server at
    ``url`` and its answer comes back as the reply frame."""
    send = post or _httpx_post

    def forward(id_: str, payload: dict) -> dict:
        def reply(body: dict) -> dict:
            return {"type": "mcp_response", "v": 1, "id": id_, "ts": time.time(), "payload": body}

        def error(code: str, message: str) -> dict:
            return reply({"ok": False, "error": {"code": code, "message": message}})

        try:
            body = base64.b64decode(str(payload.get("body") or ""), validate=True)
        except (binascii.Error, ValueError):
            return error("BAD_REQUEST", "body is not base64")
        headers = _pick(payload.get("headers") or {}, MCP_REQUEST_HEADERS)
        headers.setdefault("content-type", "application/json")
        headers.setdefault("accept", "application/json, text/event-stream")
        deadline = float(payload.get("deadline_ms") or 30000) / 1000.0
        try:
            status, out_headers, out = send(url, body, headers, deadline)
        except Exception as exc:                       # the call's failure is the caller's answer
            return error("UPSTREAM_UNREACHABLE", f"the local MCP server did not answer: {exc}")
        return reply({"ok": True, "status": int(status),
                      "headers": _pick(out_headers, MCP_RESPONSE_HEADERS),
                      "body": base64.b64encode(out).decode("ascii")})

    return forward


class SocketLink:
    """A ``Link`` over an open websockets client connection: JSON frames both ways."""

    def __init__(self, conn) -> None:
        self._conn = conn

    def recv(self) -> Optional[dict]:
        from websockets.exceptions import ConnectionClosed
        while True:
            try:
                raw = self._conn.recv()
            except ConnectionClosed:
                return None
            try:
                frame = json.loads(raw)
            except (TypeError, ValueError):
                continue                               # not a frame; the loop goes on
            if isinstance(frame, dict):
                return frame

    def send(self, frame: dict) -> None:
        self._conn.send(json.dumps(frame))

    def close(self) -> None:
        self._conn.close()


def connect_socket(uri: str, token: str) -> SocketLink:
    """Open the relay socket at ``uri`` (``wss://<host>/relay/v1/connect``) with ``token``."""
    from websockets.sync.client import connect
    conn = connect(uri, additional_headers={"Authorization": f"Bearer {token}"}, open_timeout=10)
    return SocketLink(conn)


def run(uri: str, token: Callable[[], str], *, mcp: Callable[[str, dict], dict],
        tools: Optional[Tools] = None, connect: Optional[Connect] = None,
        sleep: Callable[[float], None] = time.sleep,
        stop: Callable[[], bool] = lambda: False) -> None:
    """Hold the relay socket open: connect, serve every frame, and connect again after a drop.

    Returns once ``stop()`` is true after a session ends or a connect fails."""
    open_link = connect or connect_socket
    attempt = 0
    while not stop():
        try:
            link = open_link(uri, token())
        except Exception as exc:                       # refused, unreachable or timed out
            logger.warning("relay: connect failed (%s)", type(exc).__name__)
        else:
            attempt = 0
            try:
                serve_link(link, tools or {}, mcp=mcp)
            except Exception as exc:                   # the socket broke mid-frame
                logger.warning("relay: the socket dropped (%s)", type(exc).__name__)
            finally:
                close = getattr(link, "close", None)
                if close is not None:
                    try:
                        close()
                    except Exception:
                        pass
        if stop():
            return
        sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
        attempt += 1


def token_file(path: str) -> Callable[[], str]:
    """A token source that reads ``path`` on every connect, so a renewed delegation is used."""
    def read() -> str:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    return read


__all__ = ["BACKOFF", "MCP_REQUEST_HEADERS", "MCP_RESPONSE_HEADERS", "SocketLink",
           "connect_socket", "forward_to", "run", "token_file"]
