"""Router (module 10) against fake backends: no model needed."""

import json
from collections import Counter

import httpx
import pytest
from fastapi.testclient import TestClient

from tinyserve.router import Backend, LeastOutstanding, PrefixAffinity, RouterConfig, create_app, routing_key

URLS = ["http://a:1", "http://b:2", "http://c:3"]


def fake_transport(down: set[str] = frozenset(), overloaded: set[str] = frozenset(), log: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        base = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        if base in down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if base in overloaded:
            return httpx.Response(429, json={"error": "busy"}, headers={"Retry-After": "3"})
        if log is not None:
            log.append(base)
        body = json.loads(request.content or b"{}")
        if body.get("stream"):
            async def sse():
                for t in ["Hel", "lo"]:
                    yield f"data: {json.dumps({'choices': [{'text': t}]})}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return httpx.Response(200, content=sse(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"backend": base, "choices": [{"text": "ok"}]})

    return httpx.MockTransport(handler)


def client(policy, **kw):
    log: list = []
    transport = fake_transport(log=log, **kw)
    app = create_app(RouterConfig(backends=URLS, policy=policy, health_interval=0), transport=transport)
    return TestClient(app), log


def test_round_robin_spreads_evenly():
    c, log = client("round_robin")
    with c:
        for i in range(9):
            assert c.post("/v1/completions", json={"prompt": f"p{i}", "max_tokens": 1}).status_code == 200
    assert Counter(log) == {u: 3 for u in URLS}


def test_prefix_affinity_is_sticky_and_spreads():
    c, log = client("prefix_affinity")
    with c:
        for _ in range(5):
            r = c.post("/v1/completions", json={"prompt": "SYSTEM: you are a pirate. " + "x" * 300, "max_tokens": 1})
        assert len(set(log)) == 1  # same prefix -> same replica
        assert r.headers["x-routed-to"] == log[0]
        log.clear()
        for i in range(60):
            c.post("/v1/completions", json={"prompt": f"doc {i} " * 10, "max_tokens": 1})
    assert len(set(log)) == 3  # different prefixes spread over the ring


def test_bounded_load_overflow():
    backends = [Backend(u) for u in URLS]
    p = PrefixAffinity(backends, load_factor=1.25)
    key = routing_key({"prompt": "hot prefix"}, 256)
    home = next(p.walk(key))
    home.inflight = 10  # the hot replica is busy
    chosen = p.pick(backends, key)
    assert chosen is not home and home.affinity_overflow == 1


def test_least_outstanding():
    backends = [Backend(u) for u in URLS]
    backends[0].inflight, backends[1].inflight, backends[2].inflight = 5, 0, 3
    assert LeastOutstanding(backends).pick(backends, "") is backends[1]


def test_failover_on_connect_error():
    c, log = client("round_robin", down={"http://a:1"})
    with c:
        codes = [c.post("/v1/completions", json={"prompt": f"p{i}"}).status_code for i in range(6)]
        stats = c.get("/stats").json()
    assert codes == [200] * 6 and "http://a:1" not in log
    a = next(b for b in stats["backends"] if b["url"] == "http://a:1")
    assert a["healthy"] is False and a["errors"] >= 1


def test_retry_on_429_then_pass_through():
    c, log = client("round_robin", overloaded={"http://a:1"})
    with c:
        assert all(c.post("/v1/completions", json={"prompt": "x"}).status_code == 200 for _ in range(4))
    c2, _ = client("round_robin", overloaded=set(URLS))
    with c2:
        r = c2.post("/v1/completions", json={"prompt": "x"})
    assert r.status_code == 429 and r.headers["retry-after"] == "3"


def test_streaming_passthrough():
    c, _ = client("least_outstanding")
    with c:
        with c.stream("POST", "/v1/completions", json={"prompt": "hi", "stream": True}) as r:
            lines = [l for l in r.iter_lines() if l.startswith("data:")]
        assert lines[-1] == "data: [DONE]" and len(lines) == 3
        assert all(b["inflight"] == 0 for b in c.get("/stats").json()["backends"])


def test_all_down_returns_503():
    c, _ = client("round_robin", down=set(URLS))
    with c:
        assert c.post("/v1/completions", json={"prompt": "x"}).status_code == 503


@pytest.mark.parametrize("body", [{"messages": [{"role": "user", "content": "hi"}]}, {"prompt": [1, 2, 3]}])
def test_routing_key_shapes(body):
    assert isinstance(routing_key(body, 10), str)
