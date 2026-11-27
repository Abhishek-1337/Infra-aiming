"""Tensor parallelism must not change the answer: TP=3 over gloo (CPU) == Hugging Face greedy output."""

import os
import socket

import torch.multiprocessing as mp

from .conftest import MODEL, PROMPTS

WORLD = 3  # SmolLM2-135M: 9 heads, 3 KV heads, intermediate 1536 -> divisible by 3


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    import torch

    torch.set_num_threads(1)
    from transformers import AutoTokenizer

    from tinyserve.engine import EngineConfig, LLMEngine
    from tinyserve.sampling import SamplingParams
    from tinyserve.tp import COMM, init_distributed, load_tp_model

    _, _, device = init_distributed("cpu")
    model, cfg, path = load_tp_model(MODEL, rank, world, device, "float32")
    tok = AutoTokenizer.from_pretrained(path)
    engine = LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=256), model=model, tokenizer=tok)
    outs = engine.generate([tok(p)["input_ids"] for p in PROMPTS], SamplingParams(max_tokens=32, temperature=0))
    kv_heads = engine.kv_cache.k[0].shape[1]
    q.put((rank, outs, kv_heads, COMM["calls"]))
    import torch.distributed as dist

    dist.barrier()
    dist.destroy_process_group()


def test_tp_matches_reference(reference):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, WORLD, port, q)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = {}
    for _ in range(WORLD):
        rank, outs, kv_heads, calls = q.get(timeout=600)
        results[rank] = (outs, kv_heads, calls)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    for rank, (outs, kv_heads, calls) in results.items():
        assert dict(zip(PROMPTS, outs)) == reference, f"rank {rank} differs from the single-GPU reference"
        assert kv_heads == 1  # 3 KV heads / TP 3: each rank caches only its own head
        assert calls > 0
