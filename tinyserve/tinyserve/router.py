"""An LLM-aware load balancer (module 10).

    python -m tinyserve.router --backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
        --policy prefix_affinity --port 9000

It speaks the OpenAI API on both sides: clients talk to the router exactly as they would to
one server, including SSE streaming. For every request it picks a backend with a policy:

    round_robin        next backend in turn. Ignores load and request cost.
    random             uniform random.
    least_outstanding  fewest requests in flight right now (needs no backend cooperation).
    power_of_two       sample two backends at random, take the less loaded. Nearly as good
                       as least_outstanding, and it doesn't herd onto one "best" backend
                       when many routers share stale load information.
    prefix_affinity    hash the start of the prompt onto a consistent-hash ring, so requests
                       sharing a prefix (system prompt, few-shot examples, a long document)
                       land on the replica that already has that prefix in its KV cache.
                       Bounded load: skip a backend already carrying more than
                       `load_factor` x its fair share, so one hot prefix can't melt one replica.

Extras: health checks (GET /health), retry on connection errors and on HTTP 429 (overloaded
backend) when nothing has been sent to the client yet, and GET /stats for per-backend counts.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import hashlib
import itertools
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


@dataclass
class Backend:
    url: str
    healthy: bool = True
    inflight: int = 0
    requests: int = 0
    errors: int = 0
    rejected: int = 0  # 429s received
    last_error: str = ""
    picked_by_affinity: int = 0
    affinity_overflow: int = 0  # wanted by the ring but over its load bound

    def snapshot(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ----------------------------------------------------------------------------- policies


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


class Picker:
    name = "base"

    def __init__(self, backends: list[Backend]):
        self.backends = backends

    def pick(self, candidates: list[Backend], key: str) -> Backend:
        raise NotImplementedError


class RoundRobin(Picker):
    name = "round_robin"

    def __init__(self, backends):
        super().__init__(backends)
        self._n = itertools.count()

    def pick(self, candidates, key):
        return candidates[next(self._n) % len(candidates)]


class RandomPick(Picker):
    name = "random"

    def pick(self, candidates, key):
        return random.choice(candidates)


class LeastOutstanding(Picker):
    name = "least_outstanding"

    def __init__(self, backends):
        super().__init__(backends)
        self._n = itertools.count()

    def pick(self, candidates, key):
        low = min(b.inflight for b in candidates)
        ties = [b for b in candidates if b.inflight == low]
        return ties[next(self._n) % len(ties)]  # rotate among ties instead of always the first


class PowerOfTwo(Picker):
    name = "power_of_two"

    def pick(self, candidates, key):
        if len(candidates) == 1:
            return candidates[0]
        a, b = random.sample(candidates, 2)
        return a if a.inflight <= b.inflight else b


class PrefixAffinity(Picker):
    """Consistent hashing with bounded loads (Mirrokni, Thorup, Zadimoghaddam 2018)."""

    name = "prefix_affinity"

    def __init__(self, backends, vnodes: int = 64, load_factor: float = 1.5):
        super().__init__(backends)
        self.load_factor = load_factor
        self.ring: list[tuple[int, Backend]] = sorted(
            (_h(f"{b.url}#{i}"), b) for b in backends for i in range(vnodes)
        )
        self.keys = [h for h, _ in self.ring]

    def walk(self, key: str):
        """Backends in ring order starting at hash(key), each once."""
        start = bisect.bisect(self.keys, _h(key)) % len(self.ring)
        seen: set[str] = set()
        for i in range(len(self.ring)):
            b = self.ring[(start + i) % len(self.ring)][1]
            if b.url not in seen:
                seen.add(b.url)
                yield b

    def pick(self, candidates, key):
        allowed = {b.url for b in candidates}
        total = sum(b.inflight for b in candidates) + 1  # +1 for this request
        bound = max(1.0, self.load_factor * total / len(candidates))
        first = True
        for b in self.walk(key):
            if b.url not in allowed:
                continue
            if b.inflight + 1 <= bound:
                if first:
                    b.picked_by_affinity += 1
                return b
            if first:
                b.affinity_overflow += 1
            first = False
        return min(candidates, key=lambda b: b.inflight)


PICKERS = {c.name: c for c in (RoundRobin, RandomPick, LeastOutstanding, PowerOfTwo, PrefixAffinity)}


def routing_key(body: dict[str, Any], n_chars: int) -> str:
    """The part of the request that predicts KV-cache reuse: the start of the prompt."""
    if "messages" in body:
        text = "".join(f"{m.get('role')}:{m.get('content')}\n" for m in body["messages"] if isinstance(m, dict))
    else:
        p = body.get("prompt", "")
        text = p if isinstance(p, str) else json.dumps(p)
    return f"{body.get('model', '')}|{text[:n_chars]}"


# ----------------------------------------------------------------------------- the proxy


@dataclass
class RouterConfig:
    backends: list[str]
    policy: str = "least_outstanding"
    prefix_chars: int = 256
    load_factor: float = 1.5
    health_interval: float = 2.0
    timeout: float = 600.0
    max_attempts: int = 3
    extra: dict = field(default_factory=dict)


def create_app(cfg: RouterConfig, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    backends = [Backend(u.rstrip("/")) for u in cfg.backends]
    if cfg.policy == "prefix_affinity":
        picker: Picker = PrefixAffinity(backends, load_factor=cfg.load_factor)
    else:
        picker = PICKERS[cfg.policy](backends)
    state = {"client": None, "started": time.time(), "routed": 0, "no_backend": 0}

    async def health_loop():
        client: httpx.AsyncClient = state["client"]
        while True:
            for b in backends:
                try:
                    r = await client.get(f"{b.url}/health", timeout=2.0)
                    b.healthy = r.status_code == 200
                except httpx.HTTPError as e:
                    b.healthy, b.last_error = False, f"health: {type(e).__name__}"
            await asyncio.sleep(cfg.health_interval)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
        state["client"] = httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout, connect=5.0), limits=limits, transport=transport)
        task = asyncio.create_task(health_loop()) if cfg.health_interval > 0 else None
        yield
        if task:
            task.cancel()
        await state["client"].aclose()

    app = FastAPI(title="tinyserve-router", lifespan=lifespan)
    app.state.backends = backends
    app.state.picker = picker

    def candidates(exclude: set[str]) -> list[Backend]:
        healthy = [b for b in backends if b.healthy and b.url not in exclude]
        if healthy:
            return healthy
        # Everyone looks down: try the ones we haven't tried rather than failing outright.
        return [b for b in backends if b.url not in exclude]

    async def forward(request: Request, path: str):
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return JSONResponse({"error": {"message": "invalid JSON"}}, status_code=400)
        key = routing_key(body, cfg.prefix_chars)
        headers = {k: v for k, v in request.headers.items() if k.lower() in ("authorization", "x-tenant", "x-priority", "content-type")}
        client: httpx.AsyncClient = state["client"]
        tried: set[str] = set()
        last_resp: tuple[int, bytes, dict] | None = None

        for _attempt in range(cfg.max_attempts):
            cands = candidates(tried)
            if not cands:
                break
            b = picker.pick(cands, key)
            tried.add(b.url)
            b.inflight += 1
            b.requests += 1
            released = False

            def release():
                nonlocal released
                if not released:
                    released = True
                    b.inflight -= 1

            try:
                req = client.build_request("POST", f"{b.url}{path}", content=raw, headers=headers)
                resp = await client.send(req, stream=True)
            except httpx.HTTPError as e:  # connect error, timeout before headers: try another backend
                release()
                b.errors += 1
                b.healthy = False
                b.last_error = f"{type(e).__name__}: {e}"
                continue

            if resp.status_code == 429 and _attempt + 1 < cfg.max_attempts:  # overloaded: try a sibling
                body_bytes = await resp.aread()
                await resp.aclose()
                release()
                b.rejected += 1
                last_resp = (429, body_bytes, {"Retry-After": resp.headers.get("retry-after", "1")})
                continue

            state["routed"] += 1
            resp_headers = {"X-Routed-To": b.url}
            if "retry-after" in resp.headers:
                resp_headers["Retry-After"] = resp.headers["retry-after"]
            ctype = resp.headers.get("content-type", "application/json")

            if ctype.startswith("text/event-stream"):

                async def relay(resp=resp, release=release):
                    try:
                        async for chunk in resp.aiter_raw():
                            yield chunk
                    finally:
                        await resp.aclose()
                        release()

                return StreamingResponse(relay(), status_code=resp.status_code, media_type="text/event-stream", headers=resp_headers)

            try:
                data = await resp.aread()
            finally:
                await resp.aclose()
                release()
            return Response(data, status_code=resp.status_code, media_type=ctype, headers=resp_headers)

        if last_resp:
            code, data, hdrs = last_resp
            return Response(data, status_code=code, media_type="application/json", headers=hdrs)
        state["no_backend"] += 1
        return JSONResponse({"error": {"message": "no healthy backend"}}, status_code=503)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await forward(request, "/v1/completions")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await forward(request, "/v1/chat/completions")

    @app.get("/v1/models")
    async def models():
        client: httpx.AsyncClient = state["client"]
        for b in candidates(set()):
            try:
                r = await client.get(f"{b.url}/v1/models", timeout=5.0)
                return Response(r.content, status_code=r.status_code, media_type="application/json")
            except httpx.HTTPError:
                continue
        return JSONResponse({"error": {"message": "no healthy backend"}}, status_code=503)

    @app.get("/health")
    async def health():
        ok = any(b.healthy for b in backends)
        return JSONResponse({"status": "ok" if ok else "degraded"}, status_code=200 if ok else 503)

    @app.get("/stats")
    async def stats():
        return {
            "policy": picker.name,
            "uptime_s": round(time.time() - state["started"], 1),
            "routed": state["routed"],
            "no_backend": state["no_backend"],
            "backends": [b.snapshot() for b in backends],
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="tinyserve LLM-aware router")
    ap.add_argument("--backends", required=True, help="comma-separated base URLs, e.g. http://127.0.0.1:8001,http://127.0.0.1:8002")
    ap.add_argument("--policy", choices=sorted(PICKERS), default="least_outstanding")
    ap.add_argument("--prefix-chars", type=int, default=256, help="prompt characters hashed by prefix_affinity")
    ap.add_argument("--load-factor", type=float, default=1.5, help="prefix_affinity bound: max load = factor x fair share")
    ap.add_argument("--health-interval", type=float, default=2.0, help="seconds between health checks (0 = off)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    a = ap.parse_args()
    cfg = RouterConfig(
        backends=[u for u in a.backends.split(",") if u],
        policy=a.policy,
        prefix_chars=a.prefix_chars,
        load_factor=a.load_factor,
        health_interval=a.health_interval,
    )
    print(f"tinyserve router: {a.policy} over {len(cfg.backends)} backends on :{a.port}", flush=True)
    import uvicorn

    uvicorn.run(create_app(cfg), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
