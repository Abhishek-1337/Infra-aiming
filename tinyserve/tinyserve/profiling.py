"""Profiling helpers for tinyserve (module 09).

1. `prof_range(name)`: a named range around a piece of the engine step. It costs almost
   nothing unless a profiling mode is switched on, and then it shows up as:
     * a `record_function` block in torch.profiler / Perfetto traces,
     * an NVTX range in Nsight Systems (when --mode nvtx on CUDA),
     * a row in the simple wall-clock breakdown (--mode timing).

2. A CLI that runs a controlled decode workload and profiles it:

    # where does one decode step's time go? (works on CPU, MPS and CUDA)
    python -m tinyserve.profiling --batch 1 --mode timing

    # torch.profiler: op table + Chrome/Perfetto trace (open in https://ui.perfetto.dev)
    python -m tinyserve.profiling --batch 1 --mode torch --trace decode_trace.json

    # Nsight Systems timeline (CUDA only)
    nsys profile -t cuda,nvtx,osrt -o tinyserve_decode \\
        python -m tinyserve.profiling --batch 1 --mode nvtx

    # compare optimizations
    python -m tinyserve.profiling --batch 1 --mode timing --fuse-projections
    python -m tinyserve.profiling --batch 1 --mode timing --use-triton-kernels --cuda-graphs   # CUDA
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager

import torch

# ---------------------------------------------------------------------------- ranges

_MODE: str | None = None  # None | "timing" | "torch" | "nvtx"
_TIMES: dict[str, list[float]] = defaultdict(list)
_SYNC_DEVICE: torch.device | None = None


def set_mode(mode: str | None, device: torch.device | None = None) -> None:
    global _MODE, _SYNC_DEVICE
    _MODE = mode
    _SYNC_DEVICE = device
    _TIMES.clear()


def _sync() -> None:
    d = _SYNC_DEVICE
    if d is None:
        return
    if d.type == "cuda":
        torch.cuda.synchronize(d)
    elif d.type == "mps":
        torch.mps.synchronize()


@contextmanager
def prof_range(name: str, sync: bool = False):
    """Wrap a region of the engine step. `sync=True` waits for the GPU at the end in timing
    mode, so GPU work is charged to this range rather than to whoever syncs next."""
    mode = _MODE
    if mode is None:
        yield
        return
    if mode == "timing":
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync:
                _sync()
            _TIMES[name].append(time.perf_counter() - t0)
        return
    if mode == "nvtx" and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
        return
    with torch.profiler.record_function(name):
        yield


def timings() -> dict[str, list[float]]:
    return dict(_TIMES)


# ---------------------------------------------------------------------------- workload


def _build_engine(a: argparse.Namespace):
    from .engine import EngineConfig, LLMEngine

    cfg = EngineConfig(
        model=a.model,
        device=a.device,
        dtype=a.dtype,
        max_num_seqs=max(a.batch, 1),
        max_num_batched_tokens=max(a.batch * a.prompt_len, 512),
        max_model_len=a.prompt_len + a.decode_steps + a.warmup_steps + 8,
        num_kv_blocks="auto",
        kv_cache_memory_gb=a.kv_cache_memory_gb,
        use_triton_kernels=a.use_triton_kernels,
        fuse_projections=a.fuse_projections,
        cuda_graphs=a.cuda_graphs,
    )
    return LLMEngine(cfg)


def _start_batch(engine, a: argparse.Namespace):
    from .sampling import SamplingParams

    g = torch.Generator().manual_seed(0)
    vocab = engine.model_config.vocab_size
    params = SamplingParams(max_tokens=a.decode_steps + a.warmup_steps + 2, ignore_eos=True)
    for _ in range(a.batch):
        ids = torch.randint(100, vocab - 100, (a.prompt_len,), generator=g).tolist()
        engine.add_request(ids, params)
    # Run prefill (and chunked prefill) until every sequence is decoding.
    while any(s.num_computed_tokens < s.num_prompt_tokens for s in engine.scheduler.running + engine.scheduler.waiting):
        engine.step()


def _decode(engine, n: int) -> list[float]:
    dev = engine.device
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        engine.step()
        out.append(time.perf_counter() - t0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out


def weights_bytes(model) -> int:
    """Bytes of weights a decode step actually reads (fused copies replace their originals)."""
    fused = any(getattr(l.self_attn, "qkv_proj", None) is not None for l in model.model.layers)
    skip = (".q_proj.", ".k_proj.", ".v_proj.", ".gate_proj.", ".up_proj.") if fused else ()
    seen, total = set(), 0
    for name, p in model.named_parameters():
        # embeddings: a decode step only gathers B rows of the table, so it doesn't count
        if "embed_tokens" in name or any(s in name for s in skip) or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel() * p.element_size()
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile tinyserve decode steps")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--batch", type=int, default=1, help="concurrent sequences decoding together")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--kv-cache-memory-gb", type=float, default=0.5)
    ap.add_argument("--mode", choices=["timing", "torch", "nvtx"], default="timing")
    ap.add_argument("--trace", default=None, help="torch mode: write a Chrome/Perfetto trace here")
    ap.add_argument("--fuse-projections", action="store_true", help="qkv and gate_up as single GEMMs")
    ap.add_argument("--use-triton-kernels", action="store_true", help="fused RMSNorm + SiLU*mul (Triton on CUDA)")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay decode steps from CUDA graphs (CUDA only)")
    ap.add_argument("--bandwidth-gbs", type=float, default=None, help="memory bandwidth, to print the roofline floor")
    a = ap.parse_args()
    # `python -m tinyserve.profiling` runs this file as __main__; the engine imported the real
    # tinyserve.profiling module, so switch modes on that one.
    from tinyserve import profiling as P

    engine = _build_engine(a)
    dev, model = engine.device, engine.model
    wb = weights_bytes(model)
    print(
        f"model={a.model} device={dev} dtype={model.dtype} batch={a.batch} prompt={a.prompt_len} "
        f"fuse={a.fuse_projections} triton={a.use_triton_kernels} cuda_graphs={a.cuda_graphs}"
    )

    _start_batch(engine, a)
    _decode(engine, a.warmup_steps)  # warm caches, allocator, CUDA graph capture

    if a.mode == "timing":
        P.set_mode("timing", dev)
        steps = _decode(engine, a.decode_steps)
        t = P.timings()
        P.set_mode(None)
        med = statistics.median(steps) * 1000
        print(f"\ndecode step (wall): median {med:.2f} ms  -> {a.batch / (med / 1000):.1f} tok/s total, "
              f"{1000 / med:.1f} tok/s per sequence")
        print(f"{'range':<14}{'median ms':>11}{'share':>8}")
        for name in ("schedule", "prepare", "forward", "sample"):
            if name in t:
                m = statistics.median(t[name]) * 1000
                print(f"{name:<14}{m:>11.2f}{m / med * 100:>7.0f}%")
        other = med - sum(statistics.median(t[n]) * 1000 for n in t)
        print(f"{'(other)':<14}{other:>11.2f}{other / med * 100:>7.0f}%")
    elif a.mode == "torch":
        acts = [torch.profiler.ProfilerActivity.CPU]
        if dev.type == "cuda":
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        P.set_mode("torch", dev)
        with torch.profiler.profile(activities=acts) as prof:
            steps = _decode(engine, a.decode_steps)
        P.set_mode(None)
        med = statistics.median(steps) * 1000
        sort = "self_cuda_time_total" if dev.type == "cuda" else "self_cpu_time_total"
        print(prof.key_averages().table(sort_by=sort, row_limit=15))
        avg = prof.key_averages()
        n_ops = sum(e.count for e in avg if e.key.startswith("aten::"))
        n_mm = sum(e.count for e in avg if e.key in ("aten::mm", "aten::addmm", "aten::bmm"))
        n_kernels = sum(1 for e in prof.events() if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA)
        print(f"decode step median {med:.2f} ms (profiler adds overhead; use --mode timing for clean numbers)")
        print(f"matmuls per decode step: {n_mm / a.decode_steps:.0f} | "
              f"aten ops per decode step (all nesting levels): {n_ops / a.decode_steps:.0f}")
        if dev.type == "cuda":
            print(f"CUDA kernels per decode step: {n_kernels / a.decode_steps:.0f}")
        if a.trace:
            prof.export_chrome_trace(a.trace)
            print(f"trace written to {a.trace}: open it at https://ui.perfetto.dev")
    else:  # nvtx
        P.set_mode("nvtx", dev)
        if dev.type == "cuda":
            torch.cuda.profiler.start()
        steps = _decode(engine, a.decode_steps)
        if dev.type == "cuda":
            torch.cuda.profiler.stop()
        P.set_mode(None)
        print(f"decode step median {statistics.median(steps) * 1000:.2f} ms. Open the .nsys-rep in Nsight Systems.")

    if a.bandwidth_gbs:
        floor = wb / (a.bandwidth_gbs * 1e9) * 1000
        print(f"\nweights {wb / 1e6:.0f} MB / {a.bandwidth_gbs:.0f} GB/s = roofline floor {floor:.2f} ms per decode step")
    else:
        print(f"\nweights {wb / 1e6:.0f} MB (pass --bandwidth-gbs to print the memory roofline floor)")


if __name__ == "__main__":
    main()
