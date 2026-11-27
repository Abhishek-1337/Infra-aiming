"""Module 09: kernels, GEMM fusion, CUDA-graph decode path, profiling ranges.

Every optimization must keep greedy output identical to Hugging Face on the test prompts.
GPU-only parts (Triton on CUDA, real graph capture) are skipped on machines without CUDA.
"""

import os

import pytest
import torch

from tinyserve import kernels, profiling
from tinyserve.cudagraph import DecodeGraphRunner
from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams

from .conftest import MODEL, PROMPTS

HAS_CUDA = torch.cuda.is_available()
CAN_TRITON = kernels.triton_available() and (HAS_CUDA or os.environ.get("TRITON_INTERPRET") == "1")
TRITON_DEV = "cuda" if HAS_CUDA else "cpu"


def _engine(loaded, **kw):
    model, _, _, tok = loaded
    return LLMEngine(EngineConfig(model=MODEL, **kw), model=model, tokenizer=tok)


def _run(engine, tok):
    ids = [tok(p)["input_ids"] for p in PROMPTS]
    return dict(zip(PROMPTS, engine.generate(ids, SamplingParams(max_tokens=32, temperature=0))))


@pytest.fixture
def clean_model(loaded):
    """Undo global kernel switches and fused weights after each test (the model is shared)."""
    yield
    kernels.enable(False)
    kernels.unfuse_projections(loaded[0])


# ------------------------------------------------------------------ references


def test_reference_rmsnorm_matches_model(loaded):
    norm = loaded[0].model.layers[0].input_layernorm
    x = torch.randn(5, norm.weight.shape[0])
    assert torch.equal(kernels.rmsnorm_ref(x, norm.weight, norm.eps), norm(x))


def test_reference_silu_mul_packed():
    g, u = torch.randn(3, 8), torch.randn(3, 8)
    assert torch.allclose(kernels.silu_mul_packed_ref(torch.cat([g, u], -1)), kernels.silu_mul_ref(g, u))


# ------------------------------------------------------------------ engine-level, CPU


def test_kernels_flag_keeps_output(loaded, reference, clean_model):
    e = _engine(loaded, num_kv_blocks=256, use_triton_kernels=True)
    assert kernels.enabled()
    assert _run(e, loaded[3]) == reference


def test_fused_projections_keep_output(loaded, reference, clean_model):
    e = _engine(loaded, num_kv_blocks=256, fuse_projections=True)
    assert loaded[0].model.layers[0].self_attn.qkv_proj is not None
    assert _run(e, loaded[3]) == reference


@pytest.mark.parametrize("kv", ["paged", "contiguous"])
def test_static_decode_path_matches(loaded, reference, kv):
    """The CUDA-graph code path (static buffers, padded context buckets), run eagerly on CPU."""
    kw = dict(num_kv_blocks=256) if kv == "paged" else dict(max_num_seqs=8, max_model_len=256)
    e = _engine(loaded, kv_cache=kv, **kw)
    e.graph_runner = DecodeGraphRunner(e.model, e.kv_cache.k, e.kv_cache.v, e.config.max_num_seqs,
                                       e.config.max_model_len, k_bucket=16, capture=False)
    assert _run(e, loaded[3]) == reference
    assert len(e.graph_runner.entries) > 1  # several (batch, bucket) shapes were used


def test_cuda_graphs_rejected_on_cpu(loaded):
    if HAS_CUDA:
        pytest.skip("CUDA present")
    with pytest.raises(ValueError):
        _engine(loaded, num_kv_blocks=64, cuda_graphs=True)


# ------------------------------------------------------------------ profiling


def test_prof_range_timing_mode():
    profiling.set_mode("timing", torch.device("cpu"))
    with profiling.prof_range("forward", sync=True):
        sum(range(1000))
    t = profiling.timings()
    profiling.set_mode(None)
    assert len(t["forward"]) == 1 and t["forward"][0] >= 0
    with profiling.prof_range("ignored"):  # mode off: a no-op
        pass
    assert profiling.timings() == {}


def test_engine_reports_ranges(loaded):
    e = _engine(loaded, num_kv_blocks=64)
    e.add_request(loaded[3]("hello")["input_ids"], SamplingParams(max_tokens=3))
    profiling.set_mode("timing", e.device)
    while e.has_unfinished():
        e.step()
    t = profiling.timings()
    profiling.set_mode(None)
    assert {"schedule", "prepare", "forward", "sample"} <= set(t)


# ------------------------------------------------------------------ Triton (CUDA, or TRITON_INTERPRET=1)


@pytest.mark.skipif(not CAN_TRITON, reason="needs Triton on CUDA (or TRITON_INTERPRET=1)")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_triton_rmsnorm(dtype):
    from tinyserve.kernels.triton_kernels import rmsnorm_triton

    x = torch.randn(7, 576, device=TRITON_DEV, dtype=dtype)
    w = torch.randn(576, device=TRITON_DEV, dtype=dtype)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(rmsnorm_triton(x, w, 1e-5), kernels.rmsnorm_ref(x, w, 1e-5), atol=tol, rtol=tol)


@pytest.mark.skipif(not CAN_TRITON, reason="needs Triton on CUDA (or TRITON_INTERPRET=1)")
def test_triton_silu_mul():
    from tinyserve.kernels.triton_kernels import silu_mul_packed_triton, silu_mul_triton

    g = torch.randn(5, 1536, device=TRITON_DEV)
    u = torch.randn(5, 1536, device=TRITON_DEV)
    torch.testing.assert_close(silu_mul_triton(g, u), kernels.silu_mul_ref(g, u), atol=1e-5, rtol=1e-5)
    gu = torch.cat([g, u], dim=-1)
    torch.testing.assert_close(silu_mul_packed_triton(gu), kernels.silu_mul_ref(g, u), atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ real CUDA graphs


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_cuda_graph_decode_matches_eager():
    from transformers import AutoTokenizer

    from tinyserve.loader import load_model

    model, _, path = load_model(MODEL, device="cuda", dtype="float32")
    tok = AutoTokenizer.from_pretrained(path)
    ids = [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_tokens=32, temperature=0)
    eager = LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=256), model=model, tokenizer=tok).generate(ids, params)
    g = LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=256, cuda_graphs=True), model=model, tokenizer=tok)
    assert g.generate(ids, params) == eager
    assert g.graph_runner.num_replays > 0
