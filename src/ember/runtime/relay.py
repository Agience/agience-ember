"""The two-way channel — the leaf's link to the cloud.

Ember is two-way: chorus + tools reach local services (inward), and local services reach the
platform (outward). Both directions ride one outbound WebSocket to
``wss://<cloud>/relay/v1/connect`` (chorus) — no inbound ports, NAT/firewall friendly. The same
socket carries ``invoke_tool`` down (cloud -> local, see ``serve()``) and shard refills up (local
-> cloud, see ``fetch_regions``).

    inward   chorus --invoke_tool-->  Ember --> local MCP servers / tools     (serve())
    outward  local service --> Ember --(cache miss)--> pull shards from mantle (fetch_regions)

Transport is injected, which makes the license boundary structural
--------------------------------------------------------------------
A Channel never imports chorus/lumen/mantle. It is handed a ``get_shard(peer, region)`` callable
and calls it. In tests that callable is an in-process peer (no socket). In production it is an
HTTPS/WS fetch to mantle. So "reach the AGPL platform over the wire, never link it" is not a rule
to remember — it is the *shape of the type*: the platform is a function argument, not an import.

Outward refill is a leaf -> cloud fetch, which is an ordinary **outbound** request (plain HTTPS to
mantle.agience.ai works behind NAT); the WebSocket is only needed for the cloud-*initiated*
inward direction. So `fetch_regions` is single-peer and simple; `serve()` reads frames from an
injected link (the WebSocket client in production, a list in tests) and answers each one from a
local tool registry. Frames are the relay envelope ``{type, v, id, ts, payload}``:

    invoke_tool  {request_id, tool_name, arguments}  ->  tool_result {request_id, ok, result, error}
    mcp_request  {body: base64 JSON-RPC, ...}        ->  mcp_response {ok, status, headers, body}
                                                         or {ok: false, error: {code, message}}
"""
from __future__ import annotations

import base64
import binascii
import json
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from mantle.mesh.manifest import ShardManifest
from mantle.mesh.node import MeshNode, ShardVerifyError

# What the injected transport must provide: (peer, region) -> (manifest, items) or (None, None).
# Exactly the mesh's GetShard shape, so an in-process MeshNode.get_shard fits with no adapter.
GetShard = "Callable[[str, str], Tuple[Optional[ShardManifest], Optional[dict]]]"

# The Refill answer_query wants: missing region ids -> the ones actually obtained + verified.
Refill = "Callable[[Sequence[str]], List[str]]"

# The local tool registry: tool name -> handler(**arguments) -> a JSON-serializable result.
Tools = Mapping[str, Callable[..., Any]]


class Link(Protocol):
    """The frame transport ``serve()`` reads from and writes to: the relay WebSocket client."""

    def recv(self) -> Optional[dict]:
        """The next frame, or None once the link is closed."""
        ...

    def send(self, frame: dict) -> None:
        ...


def _frame(type_: str, id_: str, payload: dict) -> dict:
    return {"type": type_, "v": 1, "id": id_, "ts": time.time(), "payload": payload}


#: An MCP answerer: (frame id, mcp_request payload) -> the mcp_response frame.
Mcp = Callable[[str, dict], dict]


def answer_frame(frame: dict, tools: Tools, mcp: Optional[Mcp] = None) -> Optional[dict]:
    """The reply to one inward frame, or None for a frame type this leaf does not answer.

    An ``mcp_request`` goes to ``mcp`` when one is given (the owner's local MCP server, see
    ``relay_client.forward_to``), and is otherwise answered from ``tools``.

    A tool that is not registered, a malformed body, or a tool that raises is an error reply, never
    an exception: one bad request does not end the loop."""
    kind = frame.get("type")
    payload = frame.get("payload") or {}
    if kind == "invoke_tool":
        request_id = str(payload.get("request_id") or frame.get("id") or "")
        ok, result, error = _call(tools, str(payload.get("tool_name") or ""),
                                  payload.get("arguments") or {})
        return _frame("tool_result", request_id,
                      {"request_id": request_id, "ok": ok, "result": result, "error": error})
    if kind == "mcp_request":
        if mcp is not None:
            return mcp(str(frame.get("id") or ""), payload)
        return _answer_mcp(str(frame.get("id") or ""), payload, tools)
    return None


def serve_link(link: Link, tools: Tools, *, mcp: Optional[Mcp] = None) -> None:
    """Answer the link's frames until it closes: one reply per frame this leaf answers."""
    while True:
        frame = link.recv()
        if frame is None:
            return None
        reply = answer_frame(frame, tools, mcp)
        if reply is not None:
            link.send(reply)


def _call(tools: Tools, name: str, arguments: dict) -> Tuple[bool, Any, Optional[Dict[str, str]]]:
    handler = tools.get(name)
    if handler is None:
        return False, None, {"code": "NOT_FOUND", "message": f"unknown local tool {name!r}"}
    try:
        return True, handler(**dict(arguments)), None
    except Exception as exc:                       # the tool's failure is the caller's answer
        return False, None, {"code": "EXECUTION_ERROR", "message": str(exc)}


def _answer_mcp(id_: str, payload: dict, tools: Tools) -> dict:
    def error(code: str, message: str) -> dict:
        return _frame("mcp_response", id_, {"ok": False, "error": {"code": code, "message": message}})

    try:
        raw = base64.b64decode(str(payload.get("body") or ""), validate=True)
        rpc = json.loads(raw) if raw else {}
    except (binascii.Error, ValueError):
        return error("BAD_REQUEST", "body is not base64 JSON-RPC")
    if not isinstance(rpc, dict):
        return error("BAD_REQUEST", "body is not a JSON-RPC object")
    method = rpc.get("method")
    params = rpc.get("params") or {}
    if method == "tools/list":
        result: Any = {"tools": [{"name": n} for n in sorted(tools)]}
    elif method == "tools/call":
        ok, out, err = _call(tools, str(params.get("name") or ""), params.get("arguments") or {})
        if not ok:
            return error(err["code"], err["message"])
        result = out
    else:
        return error("NOT_IMPLEMENTED", f"method {method!r} is not served by this leaf")
    body = json.dumps({"jsonrpc": "2.0", "id": rpc.get("id"), "result": result}).encode("utf-8")
    return _frame("mcp_response", id_, {"ok": True, "status": 200,
                                        "headers": {"content-type": "application/json"},
                                        "body": base64.b64encode(body).decode("ascii")})


class Channel(Protocol):
    """The two-way link. Implemented by the relay client; faked in tests."""

    def fetch_regions(self, regions: Sequence[str]) -> List[str]:
        """Outward: pull shards for these region ids, verify, import. Returns what landed."""
        ...

    def serve(self) -> None:
        """Inward: run the loop that lets the cloud invoke local tools."""
        ...


class Disconnected:
    """The default channel: there isn't one.

    Ember boots with no cloud configured and stays useful, so this is the normal state, not an
    error state. A refill request obtains nothing and the read path answers from what is already
    local (or honestly declines).
    """

    def fetch_regions(self, regions: Sequence[str]) -> List[str]:
        return []

    def serve(self) -> None:
        return None


class MeshChannel:
    """A live outward channel: refill missing regions from the cloud, verified.

    Holds the leaf's node (where verified shards land), the authority's public key (to verify
    them), the cloud peer id, and the injected ``get_shard`` transport. Nothing platform-specific
    is imported — the transport is the only thing that touches the wire, and it is a parameter.

    Verification is not optional and not the transport's job: every pulled shard goes through
    ``node.import_shard`` (signature + content_root + per-item hash), so the cloud is exactly as
    untrusted as a mesh peer or a disk file. A tampered or lying cloud response is dropped; the
    region simply stays a miss.
    """

    def __init__(self, node: MeshNode, authority_pub, get_shard, *, peer: str = "cloud",
                 link: Optional[Link] = None, tools: Optional[Tools] = None,
                 mcp: Optional[Mcp] = None) -> None:
        self._node = node
        self._authority_pub = authority_pub
        self._get_shard = get_shard
        self._peer = peer
        self._link = link
        self._tools: Tools = tools or {}
        self._mcp = mcp

    def fetch_regions(self, regions: Sequence[str]) -> List[str]:
        """Pull each region from the cloud, verify, import. A leaf<->cloud refill is single-peer,
        so this does not need the gossip directory — it asks the one cloud for each region and
        keeps what verifies. A region the cloud lacks, or that fails verification, is skipped."""
        landed: List[str] = []
        for region in regions:
            try:
                manifest, items = self._get_shard(self._peer, region)
            except OSError:
                continue                      # unreachable cloud — the leaf stays offline-correct
            if manifest is None or items is None:
                continue                      # cloud does not hold it
            try:
                self._node.import_shard(manifest, items, self._authority_pub)   # raises on tamper
            except ShardVerifyError:
                continue                      # a lying/tampered response is not a cache
            landed.append(region)
        return landed

    def serve(self) -> None:
        """Inward direction: answer the cloud's frames from the local tool registry until the link
        closes. Each ``invoke_tool`` or ``mcp_request`` gets exactly one reply; other frame types
        are not this loop's and get none. With no link there is nothing to serve, and the outward
        path (`fetch_regions`) works the same either way."""
        if self._link is None:
            return None
        serve_link(self._link, self._tools, mcp=self._mcp)

    def as_refill(self, on_import=None) -> "Refill":
        """Adapt this channel to the ``Refill`` answer_query expects.

        ``on_import(landed)`` (optional) lets the caller make the newly-imported shards
        *searchable* — pulled shards are opaque bytes in the node; turning them into a retrievable
        view (text + vectors) is the leaf's job (its embedder/describer), not the transport's, and
        blind content legitimately has no view. Without the hook, regions are held and verified
        but not yet answerable, which is a valid intermediate state.
        """
        def _refill(regions: Sequence[str]) -> List[str]:
            landed = self.fetch_regions(regions)
            if landed and on_import is not None:
                on_import(landed)
            return landed
        return _refill


__all__ = ["Channel", "Disconnected", "MeshChannel", "GetShard", "Refill", "Link", "Mcp", "Tools",
           "answer_frame", "serve_link"]
