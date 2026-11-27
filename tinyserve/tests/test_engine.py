"""Correctness: tinyserve's greedy output must equal Hugging Face generate, token for token,
in every engine mode. Keep these passing before optimizing anything."""

import pytest

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams

from .conftest import MODEL, PROMPTS


def make_engine(loaded, **kw):
    model, _, _, tok = loaded
    return LLMEngine(EngineConfig(model=MODEL, **kw), model=model, tokenizer=tok)


def run(engine, tok):
    ids = [tok(p)["input_ids"] for p in PROMPTS]
    outs = engine.generate(ids, SamplingParams(max_tokens=32, temperature=0))
    return dict(zip(PROMPTS, outs))


CASES = {
    "contiguous": dict(kv_cache="contiguous", max_num_seqs=8, max_model_len=256),
    "paged": dict(kv_cache="paged", num_kv_blocks=256),
    "paged+prefix": dict(kv_cache="paged", num_kv_blocks=256, enable_prefix_caching=True),
    "chunked-prefill": dict(kv_cache="paged", num_kv_blocks=256, max_num_batched_tokens=7),
    "one-at-a-time": dict(kv_cache="paged", num_kv_blocks=256, max_num_seqs=1),
    "block-size-1": dict(kv_cache="paged", num_kv_blocks=2048, block_size=1),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_hf(loaded, reference, name):
    e = make_engine(loaded, **CASES[name])
    assert run(e, loaded[3]) == reference
    assert not e.has_unfinished()
    assert e.kv_cache.usage() == 0.0 or CASES[name].get("enable_prefix_caching")


def test_preemption_still_correct(loaded, reference):
    # 12 blocks x 4 tokens = 48 token slots: far too few for 6 sequences of ~45 tokens.
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=12, block_size=4, max_num_seqs=6)
    assert run(e, loaded[3]) == reference
    assert e.scheduler.num_preemptions > 0


def test_preemption_with_prefix_caching(loaded, reference):
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=12, block_size=4, enable_prefix_caching=True)
    assert run(e, loaded[3]) == reference
    assert e.scheduler.num_preemptions > 0


def test_prefix_cache_hits(loaded):
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=256, block_size=4, enable_prefix_caching=True)
    tok = loaded[3]
    shared = tok("You are a helpful assistant. Answer briefly and precisely. Question:")["input_ids"]
    e.generate([shared + tok(" what is 2+2?")["input_ids"]], SamplingParams(max_tokens=4))
    hits_before = e.kv_cache.bm.prefix_hits
    e.generate([shared + tok(" what is DNS?")["input_ids"]], SamplingParams(max_tokens=4))
    assert e.kv_cache.bm.prefix_hits - hits_before >= len(shared) // 4 - 1


def test_abort_frees_memory(loaded):
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=64)
    s = e.add_request(loaded[3]("hello there")["input_ids"], SamplingParams(max_tokens=50))
    e.step()
    assert e.kv_cache.usage() > 0
    e.abort(s.seq_id)
    assert e.kv_cache.usage() == 0 and not e.has_unfinished()
    assert s.finish_reason == "abort"


def test_stop_on_eos_and_max_tokens(loaded):
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=64)
    tok = loaded[3]
    s = e.add_request(tok("hi")["input_ids"], SamplingParams(max_tokens=5, ignore_eos=True))
    while e.has_unfinished():
        e.step()
    assert len(s.output_token_ids) == 5 and s.finish_reason == "length"


def test_rejects_too_long_prompt(loaded):
    e = make_engine(loaded, kv_cache="paged", num_kv_blocks=64, max_model_len=16)
    with pytest.raises(ValueError):
        e.new_sequence(list(range(100, 140)))
