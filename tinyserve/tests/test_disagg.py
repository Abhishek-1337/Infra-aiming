"""Disaggregated prefill/decode must produce exactly the same tokens as one colocated engine."""

import httpx
from fastapi.testclient import TestClient

from tinyserve.disagg.decode_worker import create_decode_app
from tinyserve.disagg.prefill_worker import create_prefill_app
from tinyserve.disagg.proxy import create_proxy_app
from tinyserve.disagg.wire import pack_kv, unpack_kv
from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams

from .conftest import MODEL, PROMPTS


def make(loaded, **kw):
    model, _, _, tok = loaded
    return LLMEngine(EngineConfig(model=MODEL, **kw), model=model, tokenizer=tok)


def prefill_and_export(pe, ids):
    seq = pe.add_request(ids, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
    while not seq.output_token_ids:
        pe.step()
    k, v = pe.export_kv(seq)
    pe.abort(seq.seq_id)
    return seq.output_token_ids[0], k, v


def test_kv_handoff_matches_reference(loaded, reference):
    tok = loaded[3]
    pe = make(loaded, num_kv_blocks=256, max_num_batched_tokens=7)  # chunked prefill on the prefill side
    de = make(loaded, num_kv_blocks=256, block_size=8)  # different block size on the decode side: fine
    seqs = {}
    for p in PROMPTS:
        ids = tok(p)["input_ids"]
        first, k, v = prefill_and_export(pe, ids)
        assert k.shape == (loaded[1].num_layers, len(ids), loaded[1].num_kv_heads, loaded[1].head_dim)
        k2, v2, meta = unpack_kv(pack_kv(k, v, {"first_token": first}))
        assert meta["first_token"] == first
        s = de.new_sequence(ids, SamplingParams(max_tokens=32, temperature=0))
        s.output_token_ids.append(first)
        assert de.import_kv(s, k2, v2)
        seqs[p] = s
    assert pe.kv_cache.usage() == 0.0  # prefill side freed everything
    while de.has_unfinished():  # all imported sequences decode together (continuous batching)
        de.step()
    assert {p: s.output_token_ids for p, s in seqs.items()} == reference


def test_import_falls_back_to_recompute_when_full(loaded, reference):
    tok = loaded[3]
    pe = make(loaded, num_kv_blocks=256)
    de = make(loaded, num_kv_blocks=3, block_size=16)  # too small for the imported prompt + growth
    p = PROMPTS[4]
    ids = tok(p)["input_ids"]
    first, k, v = prefill_and_export(pe, ids)
    s = de.new_sequence(ids, SamplingParams(max_tokens=32, temperature=0))
    s.output_token_ids.append(first)
    if not de.import_kv(s, k, v):
        de.add_sequence(s)
    while de.has_unfinished():
        de.step()
    assert s.output_token_ids == reference[p]


def test_http_end_to_end(loaded, reference):
    tok = loaded[3]
    papp = create_prefill_app(make(loaded, num_kv_blocks=256))
    dapp = create_decode_app(make(loaded, num_kv_blocks=256))
    papp.state.loop.start()
    dapp.state.async_engine.start()
    try:
        pc = httpx.AsyncClient(transport=httpx.ASGITransport(app=papp), base_url="http://prefill")
        dc = httpx.AsyncClient(transport=httpx.ASGITransport(app=dapp), base_url="http://decode")
        proxy = create_proxy_app(tok, "http://prefill", "http://decode", prefill_client=pc, decode_client=dc)
        with TestClient(proxy) as c:
            for p in PROMPTS[:3]:
                r = c.post("/v1/completions", json={"prompt": p, "max_tokens": 32, "temperature": 0})
                assert r.status_code == 200
                assert r.json()["choices"][0]["text"] == tok.decode(reference[p], skip_special_tokens=True)
            with c.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": "Say hi"}],
                                                               "max_tokens": 8, "stream": True}) as r:
                lines = [l for l in r.iter_lines() if l.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            s = c.get("/stats").json()
            assert s["requests"] == 4 and s["kv_bytes_per_prompt_token"] > 0
    finally:
        papp.state.loop.stop()
        dapp.state.async_engine.stop()
