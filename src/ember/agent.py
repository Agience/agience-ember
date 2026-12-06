"""Run an agent definition: ``python -m ember.agent --agent <id>``.

An agent is a ``vnd.agience.agent+json`` artifact. Its context links the queue it works (a
collection), the durable subscription that wakes it (``vnd.agience.subscription+json``) and the
handler that does one item (``vnd.agience.operator+json``). This process runs one definition, on the
agent's own key (``agk_``, in ``AGIENCE_AGENT_KEY``), against the Mantle that ``AGIENCE_MANTLE_URI``
names. Its loop:

1. ``GET /credentials/self``, then read the definition and its queue on the key. A key that is not
   an artifact's token, or that cannot read the queue, is refused before anything is claimed.
2. Open the durable subscription on ``/events``. Mantle replays what is owed from the stored cursor,
   then continues live.
3. Claim from the queue until it answers 204, at start and on every event the subscription delivers.
4. While an item is held, the pulse thread renews its lease every ``renew_every_s``. A 409 means the
   lease is lost: the handler is abandoned and the process exits ``EXIT_LEASE_LOST``.
5. Run the handler on the item, then settle it: ``done`` with its result, or ``failed`` with the
   error, so the queue offers it again.
6. Ack an event's cursor only after the claims it woke are settled. Delivery is at least once, so a
   crash before the ack redelivers the event, and the handler is idempotent per item id.

Each start names its own runtime, ``<agent id>:<nonce>``, in the ``X-Agience-Runtime`` header, so its
claims are its own and a second start on the same key cannot renew or settle them.

Liveness is read from outside. The pulse thread ticks while the process runs, idle or busy: under
systemd (``NOTIFY_SOCKET``) it sends ``WATCHDOG=1``, and with ``AGIENCE_AGENT_HEARTBEAT`` set it
writes the time to that file. A stopped or hung process stops ticking, so its supervisor restarts it.

The handler operator names the code that runs it in its context, ``entry: "module:callable"``. The
callable takes the claimed item (the artifact as Mantle answers it) and returns its result. A callable
that also takes ``report`` is given a function to report progress lines with; the last ``REPORT_LINES``
of them go with a failure.

Each item runs under a time limit: the item's own ``timeout_s`` (in its context), else the handler
operator's, else none. An item past its limit is settled ``failed`` as timed out, with the last lines
its handler reported, and the agent goes on to the next item. A Python handler cannot be stopped from
outside, so the timed-out call is left to end on its own and whatever it returns is discarded.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import inspect
import json
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional
from urllib.parse import quote

import httpx

TIMEOUT = 15.0
#: How often the pulse ticks when no lease asks for sooner, in seconds.
PULSE_S = 10.0
#: The renew interval taken when Mantle names none.
RENEW_S = 30.0
EXIT_REFUSED = 2
EXIT_LEASE_LOST = 3
EXIT_SUBSCRIPTION_CLOSED = 4
#: The progress lines a handler reported that go with a failed item.
REPORT_LINES = 10
#: The client id of the agent's subscription on its socket.
SUB_ID = "agent"


class Refused(RuntimeError):
    """The key or the definition cannot run: nothing was claimed."""


class LeaseLost(RuntimeError):
    """Mantle answered 409 for a held item: another runtime has it, or its lease ended."""


def runtime_name(agent_id: str, nonce: Optional[str] = None) -> str:
    """This start's runtime: the agent id and a nonce of its own."""
    return f"{agent_id}:{nonce or secrets.token_hex(6)}"


def _context(artifact: dict) -> dict:
    ctx = artifact.get("context") or {}
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            return {}
    return ctx if isinstance(ctx, dict) else {}


def _seconds(value: Any) -> Optional[float]:
    """A positive number of seconds from a context field, or None."""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _takes_report(handler: Callable[..., Any]) -> bool:
    """Whether the handler names a ``report`` parameter."""
    try:
        params = inspect.signature(handler).parameters
    except (TypeError, ValueError):
        return False
    return "report" in params  # by name only: a callable taking **kwargs may pass them on (json.dumps)


def _link(value: Any) -> str:
    """A context link's target id: a bare id, or an object carrying ``id``."""
    if isinstance(value, dict):
        value = value.get("id")
    return str(value or "")


class Mantle:
    """The routes the agent uses, on its own key and under its own runtime."""

    def __init__(self, base: str, key: str, runtime: str,
                 transport: Optional[httpx.BaseTransport] = None):
        self.base = base.rstrip("/")
        self.key = key
        self.runtime = runtime
        self._http = httpx.Client(timeout=TIMEOUT, transport=transport, headers={
            "Authorization": f"Bearer {key}", "X-Agience-Runtime": runtime})

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> httpx.Response:
        return self._http.request(method, self.base + path, json=body)

    def credential(self) -> dict:
        r = self._call("GET", "/credentials/self")
        if r.status_code != 200:
            raise Refused(f"the key is not an artifact's token (credentials/self answered {r.status_code})")
        return r.json()

    def get(self, artifact_id: str) -> Optional[dict]:
        r = self._call("GET", f"/artifacts/{quote(artifact_id, safe='')}")
        return r.json() if r.status_code == 200 else None

    def claim(self, queue: str) -> Optional[dict]:
        r = self._call("POST", f"/artifacts/{quote(queue, safe='')}/claim")
        if r.status_code == 204:
            return None
        r.raise_for_status()
        return r.json()

    def _held(self, method_path: str, item_id: str, body: Optional[dict] = None) -> dict:
        r = self._call("POST", f"/artifacts/{quote(item_id, safe='')}/{method_path}", body)
        if r.status_code == 409:
            raise LeaseLost(f"{method_path} of {item_id} answered 409")
        r.raise_for_status()
        return r.json()

    def renew(self, item_id: str) -> dict:
        return self._held("lease", item_id)

    def settle(self, item_id: str, outcome: str, result: Any = None,
               retry_after_s: Optional[float] = None) -> dict:
        body: dict = {"outcome": outcome, "result": result}
        if retry_after_s is not None:
            body["retry_after_s"] = retry_after_s
        return self._held("settle", item_id, body)


class Pulse(threading.Thread):
    """Renews the held lease when due and beats on every tick, idle or busy.

    A beat is ``WATCHDOG=1`` to systemd and the time written to the heartbeat file. After a lost
    lease it stops beating, so the process is seen as down even before it exits.
    """

    def __init__(self, mantle: Mantle, *, heartbeat: Optional[Path] = None,
                 notify: Optional[Callable[[bytes], None]] = None,
                 clock: Callable[[], float] = time.monotonic, tick_s: float = PULSE_S):
        super().__init__(daemon=True, name="ember.agent.pulse")
        self.mantle, self.heartbeat, self.notify = mantle, heartbeat, notify
        self.clock, self.tick_s = clock, tick_s
        self.lost = threading.Event()
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._item: Optional[str] = None
        self._every = RENEW_S
        self._due = 0.0

    def hold(self, item_id: str, renew_every_s: Optional[float]) -> None:
        with self._lock:
            self._item = item_id
            self._every = float(renew_every_s or RENEW_S)
            self._due = self.clock() + self._every

    def drop(self) -> None:
        with self._lock:
            self._item = None

    def beat(self) -> None:
        if self.lost.is_set():
            return
        if self.notify:
            self.notify(b"WATCHDOG=1")
        if self.heartbeat:
            tmp = self.heartbeat.with_name(self.heartbeat.name + ".tmp")
            try:
                tmp.write_text(f"{time.time():.3f}\n", encoding="utf-8")
                os.replace(tmp, self.heartbeat)
            except OSError:
                pass  # a reader holds the file: this beat is missed, the next tick writes it

    def tick(self) -> None:
        """One pulse: renew the held lease if it is due, then beat."""
        with self._lock:
            item, due = self._item, self._due
        if item and self.clock() >= due:
            try:
                self.mantle.renew(item)
            except LeaseLost:
                self.lost.set()
                return
            except httpx.HTTPError:
                pass  # Mantle not answering: try again next tick, while the lease still runs
            else:
                with self._lock:
                    if self._item == item:
                        self._due = self.clock() + self._every
        self.beat()

    def wait_s(self) -> float:
        with self._lock:
            if not self._item:
                return self.tick_s
            return max(0.05, min(self.tick_s, self._due - self.clock()))

    def run(self) -> None:
        while not self._halt.is_set() and not self.lost.is_set():
            self.tick()
            self._halt.wait(self.wait_s())

    def stop(self) -> None:
        self._halt.set()


def sd_notify(message: bytes) -> None:
    """Send one message to systemd's notify socket, when this process runs under it."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address or not hasattr(socket, "AF_UNIX"):
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.connect(address)
        s.sendall(message)


class Agent:
    """One agent definition, run on its key: what it works and how it does one item."""

    def __init__(self, mantle: Mantle, agent_id: str, *,
                 handler: Optional[Callable[[dict], Any]] = None):
        self.mantle, self.agent_id = mantle, agent_id
        self._handler = handler
        self.queue = self.subscription = self.handler_id = ""
        #: The handler operator's time limit per item, in seconds, or None.
        self.timeout_s: Optional[float] = None

    def start(self) -> dict:
        """Check the key and read the definition; ``Refused`` if it cannot run."""
        credential = self.mantle.credential()
        definition = self.mantle.get(self.agent_id)
        if definition is None:
            raise Refused("the key cannot read its agent definition")
        ctx = _context(definition)
        self.queue = _link(ctx.get("queue"))
        self.subscription = _link(ctx.get("subscription"))
        self.handler_id = _link(ctx.get("handler"))
        if not (self.queue and self.subscription and self.handler_id):
            raise Refused("the agent definition names no queue, subscription or handler")
        if self.mantle.get(self.queue) is None:
            raise Refused("the key does not reach the agent's queue")
        operator = self.mantle.get(self.handler_id)
        self.timeout_s = _seconds(_context(operator or {}).get("timeout_s"))
        if self._handler is None:
            self._handler = self._resolve_handler(operator)
        return credential

    def _resolve_handler(self, operator: Optional[dict]) -> Callable[[dict], Any]:
        entry = str(_context(operator or {}).get("entry") or "")
        module, _, name = entry.partition(":")
        if not (module and name):
            raise Refused("the handler operator names no entry (module:callable)")
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as exc:
            raise Refused(f"the handler entry {entry} does not load: {exc}") from exc

    def work(self, claim: dict, pulse: Pulse, poll_s: float = 0.05) -> None:
        """Run the handler on one claimed item and settle it; ``LeaseLost`` if the lease goes."""
        item = claim.get("artifact") or {}
        item_id = str(item.get("id") or "")
        pulse.hold(item_id, (claim.get("lease") or {}).get("renew_every_s"))
        outcome: dict = {}
        limit = _seconds(_context(item).get("timeout_s"))
        if limit is None:
            limit = self.timeout_s
        lines: collections.deque = collections.deque(maxlen=REPORT_LINES)
        takes_report = _takes_report(self._handler)

        def run() -> None:
            try:
                if takes_report:
                    outcome["result"] = self._handler(item, report=lambda line: lines.append(str(line)))
                else:
                    outcome["result"] = self._handler(item)
            except Exception as exc:  # the item failed, not the agent
                outcome["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                done.set()

        done = threading.Event()
        began = time.monotonic()
        threading.Thread(target=run, daemon=True, name=f"ember.agent.{item_id}").start()
        try:
            while not done.wait(poll_s):
                if pulse.lost.is_set():
                    raise LeaseLost(f"the lease on {item_id} was lost while its handler ran")
                if limit is not None and time.monotonic() - began >= limit:
                    said = " | ".join(lines)
                    self.mantle.settle(item_id, "failed", f"TimeoutError: timed out after {limit:g} s"
                                       + (f"; last output: {said}" if said else ""))
                    return
            if pulse.lost.is_set():
                raise LeaseLost(f"the lease on {item_id} was lost while its handler ran")
            if "error" in outcome:
                self.mantle.settle(item_id, "failed", outcome["error"])
            else:
                self.mantle.settle(item_id, "done", outcome.get("result"))
        finally:
            pulse.drop()

    def drain(self, pulse: Pulse) -> int:
        """Claim and work items until the queue has none; how many were settled."""
        n = 0
        while (claim := self.mantle.claim(self.queue)) is not None:
            self.work(claim, pulse)
            n += 1
        return n

    def serve(self, wakes: "Wakes", pulse: Pulse) -> None:
        """Drain at start, then on each event; ack its cursor once its claims are settled."""
        self.drain(pulse)
        for event in wakes:
            self.drain(pulse)
            if event.get("cursor"):
                wakes.ack(event["cursor"])


class Wakes:
    """The agent's durable subscription: the events that wake it, and the ack of each cursor."""

    def __iter__(self) -> Iterator[dict]:
        raise NotImplementedError

    def ack(self, cursor: str) -> None:
        raise NotImplementedError


class EventsSocket(Wakes):
    """The durable subscription on Mantle's ``/events`` socket."""

    def __init__(self, mantle: Mantle, subscription: str, connect: Optional[Callable] = None):
        self.mantle, self.subscription = mantle, subscription
        if connect is None:
            from websockets.sync.client import connect
        url = mantle.base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        self.ws = connect(url + "/events", additional_headers={
            "Authorization": f"Bearer {mantle.key}", "X-Agience-Runtime": mantle.runtime})
        self.ws.send(json.dumps({"op": "subscribe", "id": SUB_ID, "durable": subscription}))

    def __iter__(self) -> Iterator[dict]:
        for raw in self.ws:
            msg = json.loads(raw)
            if "error" in msg and not msg.get("event"):
                raise Refused(f"the subscription was refused: {msg['error']}")
            if msg.get("event") and msg.get("sub_id") == SUB_ID:
                yield msg

    def ack(self, cursor: str) -> None:
        self.ws.send(json.dumps({"op": "ack", "id": SUB_ID, "cursor": cursor}))


def run(agent: Agent, open_wakes: Callable[[Agent], Iterable[dict]], pulse: Pulse,
        log: Callable[[str], None] = lambda line: print(line, file=sys.stderr)) -> int:
    """Run the agent until its subscription closes; the process's exit code."""
    try:
        agent.start()
    except Refused as exc:
        log(f"ember.agent: refused: {exc}")
        return EXIT_REFUSED
    pulse.start()
    if pulse.notify:
        pulse.notify(b"READY=1")
    try:
        agent.serve(open_wakes(agent), pulse)
    except Refused as exc:
        log(f"ember.agent: refused: {exc}")
        return EXIT_REFUSED
    except LeaseLost as exc:
        log(f"ember.agent: {exc}; exiting so a fresh start takes the work")
        return EXIT_LEASE_LOST
    finally:
        pulse.stop()
        pulse.join(timeout=2 * PULSE_S)
    log("ember.agent: the subscription closed")
    return EXIT_SUBSCRIPTION_CLOSED


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ember.agent", description=__doc__.split("\n")[0])
    parser.add_argument("--agent", required=True, help="the agent definition's artifact id")
    args = parser.parse_args(argv)
    key = os.environ.get("AGIENCE_AGENT_KEY", "")
    base = os.environ.get("AGIENCE_MANTLE_URI", "")
    if not key or not base:
        print("ember.agent: refused: AGIENCE_AGENT_KEY and AGIENCE_MANTLE_URI are both needed",
              file=sys.stderr)
        return EXIT_REFUSED
    mantle = Mantle(base, key, runtime_name(args.agent))
    heartbeat = os.environ.get("AGIENCE_AGENT_HEARTBEAT")
    pulse = Pulse(mantle, heartbeat=Path(heartbeat) if heartbeat else None,
                  notify=sd_notify if os.environ.get("NOTIFY_SOCKET") else None)
    return run(Agent(mantle, args.agent), lambda a: EventsSocket(mantle, a.subscription), pulse)


if __name__ == "__main__":
    sys.exit(main())
