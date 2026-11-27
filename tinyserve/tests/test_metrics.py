"""Prometheus metrics (module 15)."""

import re

from fastapi.testclient import TestClient

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.metrics import create_metrics
from tinyserve.sampling import SamplingParams
from tinyserve.server import create_app

from .conftest import MODEL, PROMPTS


def parse(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def get(m: dict[str, float], prefix: str) -> float:
    vals = [v for k, v in m.items() if k.startswith(prefix)]
    assert len(vals) == 1, (prefix, vals)
    return vals[0]


def test_metrics_endpoint_counts_tokens_and_latency(loaded):
    model, _, _, tok = loaded
    engine = LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=128), model=model, tokenizer=tok)
    with TestClient(create_app(engine, "smol")) as c:
        total_out = total_in = 0
        for p in PROMPTS[:3]:
            u = c.post("/v1/completions", json={"prompt": p, "max_tokens": 6, "temperature": 0}).json()["usage"]
            total_out += u["completion_tokens"]
            total_in += u["prompt_tokens"]
        text = c.get("/metrics").text
    m = parse(text)
    assert 'model_name="smol"' in text
    assert get(m, "tinyserve:generation_tokens_total") == total_out
    assert get(m, "tinyserve:prompt_tokens_total") == total_in
    assert get(m, "tinyserve:num_requests_running") == 0
    assert get(m, "tinyserve:kv_cache_usage_perc") == 0
    assert get(m, "tinyserve:time_to_first_token_seconds_count") == 3
    assert get(m, "tinyserve:e2e_request_latency_seconds_count") == 3
    # one ITL sample per token after the first, per request
    assert get(m, "tinyserve:inter_token_latency_seconds_count") == total_out - 3
    # buckets are cumulative and end at the total count
    buckets = [v for k, v in m.items() if k.startswith("tinyserve:time_to_first_token_seconds_bucket")]
    assert buckets == sorted(buckets) and buckets[-1] == 3
    assert re.search(r'le="\+Inf"', text)


def test_preemptions_are_counted(loaded):
    model, _, _, tok = loaded
    engine = LLMEngine(EngineConfig(model=MODEL, block_size=4, num_kv_blocks=12, max_num_seqs=6), model=model, tokenizer=tok)
    metrics = create_metrics(engine)
    engine.observers.append(metrics)
    engine.generate([tok(p)["input_ids"] for p in PROMPTS], SamplingParams(max_tokens=12, temperature=0))
    m = parse(metrics.render())
    assert engine.scheduler.num_preemptions > 0
    assert get(m, "tinyserve:num_preemptions_total") == engine.scheduler.num_preemptions
    finished = sum(v for k, v in m.items() if k.startswith("tinyserve:request_success_total"))
    assert finished == len(PROMPTS)
