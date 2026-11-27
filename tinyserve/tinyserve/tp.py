"""Tensor parallelism for tinyserve (module 11), Megatron-style.

Every rank (process) holds a 1/world slice of each layer's big matrices:

    attention:  q_proj, k_proj, v_proj  -> ColumnParallelLinear  (split by heads; no communication)
                o_proj                  -> RowParallelLinear     (partial sums -> all_reduce)
    mlp:        gate_proj, up_proj      -> ColumnParallelLinear  (split the intermediate dim)
                down_proj               -> RowParallelLinear     (partial sums -> all_reduce)

So each decoder layer costs exactly TWO all-reduces of a [tokens, hidden] tensor, whatever the
model size. Embeddings, norms and lm_head are replicated (vLLM also shards the vocabulary; we
keep it simple). Attention heads are independent, so each rank runs attention on its own heads
with its own (smaller) KV cache: KV memory per GPU also drops by `world`.

Run it (CPU, gloo backend, 3 processes; SmolLM2-135M has 9 heads / 3 KV heads, so TP must divide 3):

    torchrun --nproc-per-node 3 -m tinyserve.tp --model HuggingFaceTB/SmolLM2-135M-Instruct

Two GPUs (nccl backend), e.g. Kaggle's free 2x T4 with a model whose head counts are even:

    torchrun --nproc-per-node 2 -m tinyserve.tp --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16

Baseline without TP (same script, one process):

    python -m tinyserve.tp --model HuggingFaceTB/SmolLM2-135M-Instruct
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

# Communication accounting: how much time the all-reduces take on this rank.
COMM = {"seconds": 0.0, "calls": 0, "bytes": 0}
_SYNC_CUDA = False  # set when timing on GPU: NCCL calls are asynchronous


def reset_comm_stats() -> None:
    COMM.update(seconds=0.0, calls=0, bytes=0)


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    if _SYNC_CUDA:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    if _SYNC_CUDA:
        torch.cuda.synchronize()
    COMM["seconds"] += time.perf_counter() - t0
    COMM["calls"] += 1
    COMM["bytes"] += x.numel() * x.element_size()
    return x


class ColumnParallelLinear(nn.Module):
    """y_local = x @ W[my rows].T + b[my rows]. Output features are split across ranks; no communication."""

    def __init__(self, linear: nn.Linear, rank: int, world: int):
        super().__init__()
        out = linear.out_features
        assert out % world == 0, f"out_features={out} not divisible by tp={world}"
        n = out // world
        sl = slice(rank * n, (rank + 1) * n)
        self.weight = nn.Parameter(linear.weight.detach()[sl].clone(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach()[sl].clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Input features are split: each rank multiplies its slice and gets a PARTIAL sum of y.
    all_reduce(SUM) adds the partial sums so every rank ends up with the full y."""

    def __init__(self, linear: nn.Linear, rank: int, world: int):
        super().__init__()
        inp = linear.in_features
        assert inp % world == 0, f"in_features={inp} not divisible by tp={world}"
        n = inp // world
        self.weight = nn.Parameter(linear.weight.detach()[:, rank * n : (rank + 1) * n].clone(), requires_grad=False)
        # The bias must be added once, after the sum (not once per rank).
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = all_reduce(F.linear(x, self.weight))
        return y if self.bias is None else y + self.bias


def check_divisible(cfg, world: int) -> None:
    bad = {k: v for k, v in {"num_heads": cfg.num_heads, "num_kv_heads": cfg.num_kv_heads,
                             "intermediate_size": cfg.intermediate_size}.items() if v % world}
    if bad:
        raise ValueError(
            f"tensor parallel size {world} must divide {bad}. Pick a TP size that divides the head counts "
            f"(e.g. SmolLM2-135M: 9 heads / 3 KV heads -> tp=3; Qwen2.5-0.5B: 14 / 2 -> tp=2)."
        )


def shard_model(model, rank: int, world: int):
    """Replace every attention/MLP projection with its tensor-parallel version, in place."""
    cfg = model.cfg
    check_divisible(cfg, world)
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        a.q_proj = ColumnParallelLinear(a.q_proj, rank, world)
        a.k_proj = ColumnParallelLinear(a.k_proj, rank, world)
        a.v_proj = ColumnParallelLinear(a.v_proj, rank, world)
        a.o_proj = RowParallelLinear(a.o_proj, rank, world)
        a.n_heads //= world
        a.n_kv //= world
        m.gate_proj = ColumnParallelLinear(m.gate_proj, rank, world)
        m.up_proj = ColumnParallelLinear(m.up_proj, rank, world)
        m.down_proj = RowParallelLinear(m.down_proj, rank, world)
    model.full_cfg = cfg
    # The engine sizes its KV cache from model.cfg: each rank only stores its own KV heads.
    model.cfg = dataclasses.replace(
        cfg,
        num_heads=cfg.num_heads // world,
        num_kv_heads=cfg.num_kv_heads // world,
        intermediate_size=cfg.intermediate_size // world,
    )
    return model


def init_distributed(device: str) -> tuple[int, int, torch.device | str]:
    """Reads torchrun's env vars. Returns (rank, world, device). world=1 if not launched by torchrun."""
    if "WORLD_SIZE" not in os.environ or int(os.environ["WORLD_SIZE"]) == 1:
        return 0, 1, device
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    use_cuda = device in ("auto", "cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
        global _SYNC_CUDA
        _SYNC_CUDA = True
    elif device == "auto":
        device = "cpu"  # gloo cannot move MPS tensors; CPU is the no-GPU path
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    return rank, world, device


def load_tp_model(model_name: str, rank: int, world: int, device="auto", dtype="auto"):
    from .loader import load_model

    model, cfg, path = load_model(model_name, device=device, dtype=dtype)
    if world > 1:
        shard_model(model, rank, world)
    return model, cfg, path


DEFAULT_PROMPTS = [
    "The capital of France is",
    "Explain what a GPU does in one paragraph:",
    "def fibonacci(n):",
    "Three facts about the Moon:",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="tinyserve with tensor parallelism (launch with torchrun)")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--prompt", action="append", help="repeatable; defaults to 4 built-in prompts")
    ap.add_argument("--batch", type=int, default=1, help="replicate the prompt list this many times (concurrent sequences)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads per rank (default: cores / world)")
    ap.add_argument("--json", default=None, help="rank 0 writes stats here")
    args = ap.parse_args()

    from .engine import EngineConfig, LLMEngine
    from .sampling import SamplingParams

    from .loader import pick_device

    rank, world, device = init_distributed(args.device)
    device = str(pick_device(str(device)))
    if device.startswith("cpu"):
        torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // world))
    model, cfg, path = load_tp_model(args.model, rank, world, device, args.dtype)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    engine = LLMEngine(EngineConfig(model=args.model, num_kv_blocks=2048, max_num_seqs=64), model=model, tokenizer=tok)

    prompts = (args.prompt or DEFAULT_PROMPTS) * args.batch
    ids = [tok(p)["input_ids"] for p in prompts]
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0, ignore_eos=True)

    engine.generate([ids[0]], SamplingParams(max_tokens=4, temperature=0))  # warm-up
    if world > 1:
        dist.barrier()
    reset_comm_stats()
    steps0 = engine.num_steps
    t0 = time.perf_counter()
    outs = engine.generate(ids, params)
    elapsed = time.perf_counter() - t0

    # Every rank must have produced identical tokens (they all see the same all-reduced activations).
    if world > 1:
        mine = torch.tensor([hash(tuple(o)) % (2**31) for o in outs], dtype=torch.long)
        gathered = [torch.zeros_like(mine) for _ in range(world)]
        dist.all_gather(gathered, mine)
        assert all(torch.equal(g, gathered[0]) for g in gathered), "ranks disagree: TP bug"

    if rank == 0:
        n_tok = sum(len(o) for o in outs)
        steps = engine.num_steps - steps0
        stats = {
            "model": args.model,
            "tp": world,
            "device": str(device),
            "threads_per_rank": torch.get_num_threads() if "cpu" in str(device) else None,
            "sequences": len(ids),
            "output_tokens": n_tok,
            "seconds": round(elapsed, 3),
            "tokens_per_s": round(n_tok / elapsed, 1),
            "allreduce_calls": COMM["calls"],
            "allreduce_seconds": round(COMM["seconds"], 3),
            "allreduce_share": round(COMM["seconds"] / elapsed, 3),
            "allreduce_mb": round(COMM["bytes"] / 1e6, 2),
            "allreduce_calls_per_layer_step": round(COMM["calls"] / max(1, steps) / cfg.num_layers, 2) if world > 1 else 0,
        }
        for p, o in list(zip(prompts, outs))[: min(4, len(prompts))]:
            print(f"--- {p!r}\n{tok.decode(o, skip_special_tokens=True)!r}")
        print(json.dumps(stats, indent=2))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(stats, f, indent=2)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
