"""ember.agent runs an agent definition against Mantle: claim, renew, settle, ack, beat, refuse.

The Mantle here is a fake behind ``httpx.MockTransport``: it answers the routes the agent uses
(``credentials/self``, artifact reads, claim, lease, settle) and records each call with the runtime
that made it. The subscription is a list of events with an ack that records the cursor and how many
items were settled when it was sent.
"""
from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from ember import agent as ea

AGENT, QUEUE, SUB, OP = "agent-1", "queue-1", "sub-1", "op-1"


class FakeMantle:
    def __init__(self, items=(), *, token=True, reaches_queue=True, entry="", timeout_s=None, item_ctx=None):
        self.timeout_s, self.item_ctx = timeout_s, dict(item_ctx or {})
        self.pending = list(items)
        self.token, self.reaches_queue, self.entry = token, reaches_queue, entry
        self.held: dict = {}          # item id -> runtime
        self.settled: list = []       # (item id, outcome, result)
        self.renewals: list = []
        self.lose_lease = False
        self.calls: list = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        runtime = request.headers.get("X-Agience-Runtime")
        path = request.url.path
        self.calls.append((request.method, path, runtime))
        if path == "/credentials/self":
            if not self.token:
                return httpx.Response(404, json={"detail": "not an artifact's token"})
            return httpx.Response(200, json={"person": "p", "actor": AGENT, "reach": [QUEUE]})
        parts = path.strip("/").split("/")
        if request.method == "GET" and parts[0] == "artifacts":
            known = {AGENT: {"id": AGENT, "context": json.dumps(
                         {"queue": QUEUE, "subscription": SUB, "handler": OP})},
                     OP: {"id": OP, "context": dict({"entry": self.entry},
                                                   **({"timeout_s": self.timeout_s} if self.timeout_s else {}))}}
            if self.reaches_queue:
                known[QUEUE] = {"id": QUEUE}
            return (httpx.Response(200, json=known[parts[1]]) if parts[1] in known
                    else httpx.Response(404))
        item_id, verb = parts[1], parts[2]
        if verb == "claim":
            if not self.pending:
                return httpx.Response(204)
            item = self.pending.pop(0)
            self.held[item] = runtime
            return httpx.Response(200, json={"artifact": dict({"id": item}, **(
                                                 {"context": self.item_ctx[item]} if item in self.item_ctx else {})),
                                             "lease": {"claimed_by": AGENT, "renew_every_s": 0.05}})
        if self.held.get(item_id) != runtime or self.lose_lease:
            return httpx.Response(409, json={"detail": "the lease is not held"})
        if verb == "lease":
            self.renewals.append(item_id)
            return httpx.Response(200, json={"artifact_id": item_id, "lease": {}})
        if verb == "settle":
            body = json.loads(request.content)
            del self.held[item_id]
            self.settled.append((item_id, body["outcome"], body.get("result")))
            return httpx.Response(200, json={"artifact": {"id": item_id}})
        return httpx.Response(404)


class ListWakes(ea.Wakes):
    def __init__(self, events, mantle: FakeMantle):
        self.events, self.mantle, self.acks = events, mantle, []

    def __iter__(self):
        return iter(self.events)

    def ack(self, cursor):
        self.acks.append((cursor, len(self.mantle.settled)))


def wire(fake: FakeMantle, handler=None, events=(), tmp_path=None, runtime="agent-1:a1"):
    mantle = ea.Mantle("http://mantle.test", "agk_test", runtime,
                       transport=httpx.MockTransport(fake.handler))
    beats: list = []
    pulse = ea.Pulse(mantle, heartbeat=(tmp_path / "beat") if tmp_path else None,
                     notify=beats.append, tick_s=0.02)
    agent = ea.Agent(mantle, AGENT, handler=handler)
    wakes = ListWakes(list(events), fake)
    return agent, pulse, wakes, beats


def test_it_claims_until_the_queue_is_empty_and_settles_each_item_with_its_result():
    fake = FakeMantle(["i1", "i2"])
    agent, pulse, wakes, _ = wire(fake, handler=lambda item: {"did": item["id"]})
    code = ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    assert code == ea.EXIT_SUBSCRIPTION_CLOSED
    assert fake.settled == [("i1", "done", {"did": "i1"}), ("i2", "done", {"did": "i2"})]
    assert not fake.held


def test_a_handler_that_raises_settles_its_item_as_failed_and_the_agent_goes_on():
    fake = FakeMantle(["bad", "good"])

    def handler(item):
        if item["id"] == "bad":
            raise ValueError("no")
        return "ok"

    agent, pulse, wakes, _ = wire(fake, handler=handler)
    ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    assert fake.settled == [("bad", "failed", "ValueError: no"), ("good", "done", "ok")]


def test_the_lease_is_renewed_under_this_starts_runtime_while_the_handler_runs():
    fake = FakeMantle(["slow"])
    agent, pulse, wakes, _ = wire(fake, handler=lambda item: time.sleep(0.3) or "ok",
                                  runtime="agent-1:n1")
    ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    assert len(fake.renewals) >= 2
    assert {rt for m, p, rt in fake.calls if p.endswith("/lease")} == {"agent-1:n1"}
    assert fake.settled == [("slow", "done", "ok")]


def test_a_lost_lease_stops_the_handler_settles_nothing_and_exits_non_zero():
    fake = FakeMantle(["x", "y"])
    release = threading.Event()

    def handler(item):
        fake.lose_lease = True
        release.wait(5)
        return "late"

    agent, pulse, wakes, beats = wire(fake, handler=handler)
    lines: list = []
    code = ea.run(agent, lambda a: wakes, pulse, log=lines.append)
    release.set()
    assert code == ea.EXIT_LEASE_LOST
    assert fake.settled == [] and fake.pending == ["y"]
    assert "lost" in lines[-1]
    n = len(beats)
    time.sleep(0.1)
    assert len(beats) == n, "a pulse that lost its lease beats no more"


def test_another_start_on_the_same_key_cannot_settle_this_starts_claim():
    fake = FakeMantle()
    fake.held["it"] = "agent-1:first"
    other = ea.Mantle("http://mantle.test", "agk_test", "agent-1:second",
                      transport=httpx.MockTransport(fake.handler))
    with pytest.raises(ea.LeaseLost):
        other.settle("it", "done")


def test_each_start_names_a_runtime_of_its_own():
    a, b = ea.runtime_name(AGENT), ea.runtime_name(AGENT)
    assert a != b and a.startswith(AGENT + ":") and len(a) <= 80


def test_a_cursor_is_acked_only_after_the_claims_its_event_woke_are_settled():
    fake = FakeMantle()

    class Arriving(ListWakes):
        def __iter__(self):
            for event, items in self.events:
                self.mantle.pending.extend(items)
                yield event

    agent, pulse, _, _ = wire(fake, handler=lambda item: "ok")
    wakes = Arriving([({"event": "artifact.created", "cursor": "o:1"}, ["a", "b"]),
                      ({"event": "artifact.created"}, []),
                      ({"event": "artifact.created", "cursor": "o:3"}, ["c"])], fake)
    ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    assert wakes.acks == [("o:1", 2), ("o:3", 3)]


def test_the_pulse_beats_while_idle_to_systemd_and_the_heartbeat_file(tmp_path):
    fake = FakeMantle()
    agent, pulse, _, beats = wire(fake, handler=lambda item: "ok", tmp_path=tmp_path)

    class Idle(ea.Wakes):
        def __iter__(self):
            time.sleep(0.15)
            return iter(())

    ea.run(agent, lambda a: Idle(), pulse, log=lambda line: None)
    assert b"READY=1" in beats
    assert beats.count(b"WATCHDOG=1") >= 3
    assert float((tmp_path / "beat").read_text()) > time.time() - 5


@pytest.mark.parametrize("fake, why", [
    (FakeMantle(["i"], token=False), "artifact's token"),
    (FakeMantle(["i"], reaches_queue=False), "does not reach the agent's queue"),
])
def test_a_key_that_is_not_an_agents_token_or_misses_the_queue_is_refused_before_a_claim(fake, why):
    agent, pulse, wakes, beats = wire(fake, handler=lambda item: "ok")
    lines: list = []
    assert ea.run(agent, lambda a: wakes, pulse, log=lines.append) == ea.EXIT_REFUSED
    assert why in lines[-1]
    assert not any(p.endswith("/claim") for m, p, rt in fake.calls)
    assert fake.pending == ["i"] and beats == []


def test_the_handler_is_the_entry_its_operator_names():
    fake = FakeMantle(["i"], entry="json:dumps")
    agent, pulse, wakes, _ = wire(fake)
    ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    assert fake.settled == [("i", "done", json.dumps({"id": "i"}))]


def test_an_operator_with_no_entry_is_refused():
    fake = FakeMantle(["i"])
    agent, pulse, wakes, _ = wire(fake)
    lines: list = []
    assert ea.run(agent, lambda a: wakes, pulse, log=lines.append) == ea.EXIT_REFUSED
    assert "names no entry" in lines[-1]


def test_the_socket_subscribes_durably_yields_only_its_events_and_acks_by_cursor():
    sent: list = []
    inbox = [json.dumps(m) for m in (
        {"ack": "agent", "delivery": "at_least_once"},
        {"event": "x", "sub_id": "@default", "cursor": "o:1"},
        {"event": "artifact.created", "sub_id": "agent", "cursor": "o:2"})]

    class Socket:
        def send(self, raw):
            sent.append(json.loads(raw))

        def __iter__(self):
            return iter(inbox)

    seen: dict = {}

    def connect(url, additional_headers):
        seen.update(url=url, headers=additional_headers)
        return Socket()

    mantle = ea.Mantle("https://mantle.test", "agk_test", "agent-1:n")
    wakes = ea.EventsSocket(mantle, SUB, connect=connect)
    events = list(wakes)
    wakes.ack("o:2")
    assert seen["url"] == "wss://mantle.test/events"
    assert seen["headers"]["X-Agience-Runtime"] == "agent-1:n"
    assert [e["cursor"] for e in events] == ["o:2"]
    assert sent == [{"op": "subscribe", "id": "agent", "durable": SUB},
                    {"op": "ack", "id": "agent", "cursor": "o:2"}]


def test_a_refused_subscription_stops_the_agent():
    class Socket:
        def send(self, raw):
            pass

        def __iter__(self):
            return iter([json.dumps({"error": "durable subscription sub-1 not readable"})])

    mantle = ea.Mantle("http://mantle.test", "agk_test", "agent-1:n")
    with pytest.raises(ea.Refused):
        list(ea.EventsSocket(mantle, SUB, connect=lambda url, additional_headers: Socket()))


def test_an_item_past_its_operators_time_limit_is_settled_failed_with_its_last_output_and_the_agent_goes_on():
    fake = FakeMantle(["hung", "quick"], timeout_s=0.2)
    gate = threading.Event()

    def handler(item, report):
        if item["id"] == "hung":
            report("seeding pass 1")
            report("seeding pass 2")
            gate.wait(5)
            return "late"
        return "ok"

    agent, pulse, wakes, _ = wire(fake, handler=handler)
    try:
        ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    finally:
        gate.set()
    assert fake.settled[0][:2] == ("hung", "failed")
    assert fake.settled[0][2] == "TimeoutError: timed out after 0.2 s; last output: seeding pass 1 | seeding pass 2"
    assert fake.settled[1] == ("quick", "done", "ok")
    assert agent.timeout_s == 0.2


def test_an_items_own_time_limit_wins_over_its_operators():
    fake = FakeMantle(["slow", "capped"], timeout_s=5, item_ctx={"capped": {"timeout_s": 0.1}})
    gate = threading.Event()

    def handler(item):
        if item["id"] == "capped":
            gate.wait(5)
        return item["id"]

    agent, pulse, wakes, _ = wire(fake, handler=handler)
    try:
        ea.run(agent, lambda a: wakes, pulse, log=lambda line: None)
    finally:
        gate.set()
    assert fake.settled == [("slow", "done", "slow"),
                            ("capped", "failed", "TimeoutError: timed out after 0.1 s")]
