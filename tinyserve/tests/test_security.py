"""Safety limits (module 18): auth, request limits, timeouts and disconnects free the KV cache."""

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams
from tinyserve.server import AsyncEngine, ServerOptions, create_app, kv_budget_gb

from .conftest import MODEL

LONG = {"prompt": "Count forever:", "max_tokens": 2000, "ignore_eos": True, "temperature": 0}


@pytest.fixture()
def engine(loaded):
    model, _, _, tok = loaded
    return LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=256, max_model_len=4096), model=model, tokenizer=tok)


def wait_idle(engine, timeout=5.0):
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        s = engine.stats()
        if s["num_running"] == 0 and s["num_waiting"] == 0 and s["kv_cache_usage"] == 0:
            return True
        time.sleep(0.05)
    return False


def test_api_key(engine):
    with TestClient(create_app(engine, "smol", ServerOptions(api_key="s3cret"))) as c:
        body = {"prompt": "Hi", "max_tokens": 2}
        assert c.post("/v1/completions", json=body).status_code == 401
        r = c.post("/v1/completions", json=body, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        assert c.post("/v1/completions", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/v1/models").status_code == 401
        assert c.get("/health").status_code == 200  # probes stay open


def test_request_limits(engine):
    with TestClient(create_app(engine, "smol", ServerOptions(max_prompt_tokens=8, max_tokens_limit=16))) as c:
        assert c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 17}).status_code == 400
        assert c.post("/v1/completions", json={"prompt": "word " * 20, "max_tokens": 4}).status_code == 400
        assert c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 4}).status_code == 200


def test_timeout_aborts_and_frees_kv(engine):
    with TestClient(create_app(engine, "smol", ServerOptions(request_timeout=0.3))) as c:
        r = c.post("/v1/completions", json=LONG)
        assert r.status_code == 504 and r.json()["error"]["code"] == "request_timeout"
        assert wait_idle(engine)

        with c.stream("POST", "/v1/completions", json={**LONG, "stream": True}) as r:
            lines = [l for l in r.iter_lines() if l.startswith("data:")]
        assert lines[-1] == "data: [DONE]"
        assert json.loads(lines[-2][5:])["choices"][0]["finish_reason"] == "timeout"
        assert wait_idle(engine)


def test_disconnect_aborts(engine):
    """A client that goes away (even while its request is still queued) gets aborted."""
    ae = AsyncEngine(engine)
    ae.start()
    try:

        async def run():
            gone = {"v": False}

            async def is_disconnected():
                return gone["v"]

            seq = engine.new_sequence(engine.tokenizer("Count:")["input_ids"], SamplingParams(max_tokens=2000, ignore_eos=True))
            n = 0
            gen = ae.generate(seq, None, is_disconnected)
            async for _ in gen:
                n += 1
                if n == 3:
                    gone["v"] = True  # client hangs up; we stop reading
                    break
            await gen.aclose()
            return seq

        seq = asyncio.run(run())
        assert wait_idle(engine)
        assert seq.finish_reason == "abort"
    finally:
        ae.stop()


def test_gpu_memory_fraction_budget(loaded):
    model, _, _, _ = loaded
    cfg = EngineConfig(model=MODEL)
    gb = kv_budget_gb(model, cfg, 0.5)
    assert gb > 0.1  # half of this machine's RAM minus a 135M model is plenty
    assert kv_budget_gb(model, cfg, 0.9) > gb
    with pytest.raises(SystemExit):
        kv_budget_gb(model, cfg, 1e-6)


def test_admission_control_returns_429(loaded):
    """Module 10: with --max-num-waiting, overload is rejected fast instead of queueing forever."""
    model, _, _, tok = loaded
    eng = LLMEngine(
        EngineConfig(model=MODEL, num_kv_blocks=256, max_model_len=4096, max_num_seqs=1, max_num_waiting=1),
        model=model, tokenizer=tok,
    )
    app = create_app(eng, "smol", ServerOptions())
    with TestClient(app) as c:
        aengine = app.state.async_engine
        params = SamplingParams(max_tokens=2000, temperature=0, ignore_eos=True)
        hogs = [eng.new_sequence(tok.encode("Count forever:"), params) for _ in range(3)]
        for s in hogs:  # 1 runs, 2 wait: more than the limit of 1
            aengine._inbox.put(("add", s))
        deadline = time.monotonic() + 5
        while eng.stats()["num_waiting"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        r = c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 2})
        assert r.status_code == 429
        assert r.json()["error"]["type"] == "server_overloaded"
        assert int(r.headers["Retry-After"]) >= 1
        for s in hogs:
            aengine._inbox.put(("abort", s.seq_id))
        assert wait_idle(eng)
        assert c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 2}).status_code == 200
