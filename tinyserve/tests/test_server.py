"""Smoke test: start the real HTTP server in-process and talk to it like a client would."""

import json

from fastapi.testclient import TestClient

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.server import create_app

from .conftest import MODEL


def test_server_endpoints(loaded):
    model, _, _, tok = loaded
    engine = LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=128), model=model, tokenizer=tok)
    with TestClient(create_app(engine, "smol")) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/v1/models").json()["data"][0]["id"] == "smol"

        r = c.post("/v1/completions", json={"model": "smol", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0})
        body = r.json()
        assert r.status_code == 200 and "Paris" in body["choices"][0]["text"]
        assert body["usage"]["completion_tokens"] <= 8

        with c.stream("POST", "/v1/chat/completions", json={
            "model": "smol", "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 10, "stream": True, "stream_options": {"include_usage": True},
        }) as r:
            lines = [l for l in r.iter_lines() if l.startswith("data:")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(l[5:]) for l in lines[:-1]]
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert chunks[-1]["usage"]["completion_tokens"] >= 1

        assert c.post("/v1/completions", json={"prompt": "x " * 5000, "max_tokens": 4}).status_code == 400
        assert c.get("/metrics").status_code in (200, 404)
