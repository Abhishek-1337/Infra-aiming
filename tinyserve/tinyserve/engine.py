"""The engine: owns the model, the KV cache and the scheduler, and runs one step at a time.

    engine = LLMEngine(EngineConfig(model="HuggingFaceTB/SmolLM2-135M-Instruct"))
    seq = engine.add_request(engine.tokenizer.encode("Hello"), SamplingParams(max_tokens=20))
    while engine.has_unfinished():
        for out in engine.step():
            print(out.seq_id, out.new_token_ids, out.finished)

One `step()`:
    1. scheduler.schedule()         -> which sequences, how many new tokens each
    2. pack all new tokens into one flat batch + build AttnMeta (slot indices, mask)
    3. model.forward(...)           -> logits only for sequences that finished their prefill
    4. sample, append, check stop conditions, free finished sequences
"""

from __future__ import annotations

import itertools
import math
import time
import uuid
from dataclasses import dataclass, field

import torch

from . import kernels
from .kv_cache import ContiguousKVCache, KVCache, PagedKVCache
from .loader import load_model, pick_device
from .model import AttnMeta, TinyLM
from .profiling import prof_range
from .sampling import SamplingParams, sample
from .scheduler import Scheduler, SchedulerOutput
from .sequence import Sequence


@dataclass
class EngineConfig:
    model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    device: str = "auto"
    dtype: str = "auto"
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    max_model_len: int = 2048
    kv_cache: str = "paged"  # "paged" (module 08) | "contiguous" (module 07)
    block_size: int = 16
    num_kv_blocks: int | str = "auto"  # number, or "auto" = kv_cache_memory_gb worth of blocks
    kv_cache_memory_gb: float = 1.0
    enable_prefix_caching: bool = False
    scheduler: str = "fcfs"
    # module 09 optimizations (all opt-in)
    use_triton_kernels: bool = False  # fused RMSNorm + SiLU*mul (Triton on CUDA, PyTorch elsewhere)
    fuse_projections: bool = False  # qkv and gate_up as single GEMMs
    cuda_graphs: bool = False  # replay pure-decode steps from CUDA graphs (CUDA only)
    max_num_waiting: int = 0  # admission control (module 10): 0 = unbounded queue


@dataclass
class RequestOutput:
    seq_id: str
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None
    seq: Sequence = field(repr=False)


class EngineObserver:
    """Hook points for metrics (module 15), tracing, logging. All methods are optional no-ops.
    They are called from the engine thread."""

    def on_request_added(self, seq: Sequence) -> None: ...
    def on_first_token(self, seq: Sequence) -> None: ...
    def on_token(self, seq: Sequence, token_id: int) -> None: ...
    def on_request_finished(self, seq: Sequence) -> None: ...
    def on_preempted(self, seq: Sequence) -> None: ...
    def on_step(self, engine: "LLMEngine", out: SchedulerOutput, step_seconds: float) -> None: ...


class LLMEngine:
    def __init__(self, config: EngineConfig, model: TinyLM | None = None, tokenizer=None):
        self.config = c = config
        if model is None:
            model, self.model_config, path = load_model(c.model, c.device, c.dtype)
        else:
            self.model_config, path = model.cfg, None
        self.model = model
        if tokenizer is None and path is not None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer = tokenizer
        self.device = model.device
        self.kv_cache = self._make_kv_cache()
        self.scheduler = Scheduler(
            self.kv_cache, c.max_num_seqs, c.max_num_batched_tokens, c.scheduler, max_num_waiting=c.max_num_waiting
        )
        self.eos_ids = set(self.model_config.eos_token_ids)
        if tokenizer is not None and tokenizer.eos_token_id is not None:
            self.eos_ids.add(tokenizer.eos_token_id)
        self.observers: list[EngineObserver] = []
        self._ids = itertools.count()
        self.num_steps = 0
        # module 09 optimizations
        if c.fuse_projections:
            kernels.fuse_projections(self.model)
        if c.use_triton_kernels:
            kernels.enable(True)
        self.graph_runner = None
        if c.cuda_graphs:
            if self.device.type != "cuda":
                raise ValueError("cuda_graphs needs a CUDA device")
            from .cudagraph import DecodeGraphRunner

            self.graph_runner = DecodeGraphRunner(
                self.model, self.kv_cache.k, self.kv_cache.v, c.max_num_seqs, c.max_model_len
            )

    # ------------------------------------------------------------------ setup
    def _make_kv_cache(self) -> KVCache:
        c, cfg = self.config, self.model_config
        dt = self.model.dtype
        if c.kv_cache == "contiguous":
            return ContiguousKVCache(cfg, c.max_num_seqs, c.max_model_len, self.device, dt)
        if c.num_kv_blocks == "auto":
            per_token = cfg.kv_bytes_per_token(torch.tensor([], dtype=dt).element_size())
            num_blocks = int(c.kv_cache_memory_gb * 1e9 // (per_token * c.block_size))
        else:
            num_blocks = int(c.num_kv_blocks)
        return PagedKVCache(cfg, num_blocks, c.block_size, self.device, dt, c.enable_prefix_caching)

    # ------------------------------------------------------------------ requests
    def new_sequence(
        self,
        prompt_token_ids: list[int],
        params: SamplingParams | None = None,
        seq_id: str | None = None,
        priority: int = 0,
        tenant: str = "default",
    ) -> Sequence:
        """Validate and build a Sequence without queueing it (safe to call from any thread)."""
        params = params or SamplingParams()
        n = len(prompt_token_ids)
        if n == 0:
            raise ValueError("empty prompt")
        if n >= self.config.max_model_len:
            raise ValueError(f"prompt has {n} tokens; max_model_len is {self.config.max_model_len}")
        if isinstance(self.kv_cache, PagedKVCache) and math.ceil((n + 1) / self.config.block_size) > self.kv_cache.bm.num_blocks:
            raise ValueError("prompt does not fit in the KV cache even when it is empty")
        return Sequence(
            seq_id=seq_id or f"req-{next(self._ids)}-{uuid.uuid4().hex[:6]}",
            prompt_token_ids=list(prompt_token_ids),
            params=params,
            priority=priority,
            tenant=tenant,
        )

    def add_sequence(self, seq: Sequence) -> Sequence:
        self.scheduler.add(seq)
        for o in self.observers:
            o.on_request_added(seq)
        return seq

    def add_request(self, prompt_token_ids: list[int], params: SamplingParams | None = None, **kw) -> Sequence:
        return self.add_sequence(self.new_sequence(prompt_token_ids, params, **kw))

    def abort(self, seq_id: str) -> None:
        seq = self.scheduler.abort(seq_id)
        if seq is not None:
            for o in self.observers:
                o.on_request_finished(seq)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ------------------------------------------------------------------ one step
    def step(self) -> list[RequestOutput]:
        t0 = time.monotonic()
        with prof_range("schedule"):
            out = self.scheduler.schedule()
        for s in out.preempted:
            for o in self.observers:
                o.on_preempted(s)
        if out.is_empty:
            return []

        with prof_range("prepare"):
            tokens: list[int] = []
            positions: list[int] = []
            q_lens, ctx_lens, writes, gathers = [], [], [], []
            logits_idx: list[int] = []
            to_sample: list[Sequence] = []
            for item in out.scheduled:
                seq, n = item.seq, item.num_new_tokens
                start, end = seq.num_computed_tokens, seq.num_computed_tokens + n
                tokens += seq.all_token_ids[start:end]
                positions += range(start, end)
                q_lens.append(n)
                ctx_lens.append(end)
                writes.append(self.kv_cache.slots(seq, start, end))
                gathers.append(self.kv_cache.slots(seq, 0, end))
                if end == seq.num_tokens:  # this chunk reaches the end: we get a next token
                    logits_idx.append(len(tokens) - 1)
                    to_sample.append(seq)

            dev = self.device
            r = self.graph_runner
            # CUDA graphs only for pure decode steps: one new token per sequence, all sampled
            use_graph = (
                r is not None
                and all(q == 1 for q in q_lens)
                and len(to_sample) == len(q_lens)
                and r.can_run(len(q_lens), max(ctx_lens))
            )
            if not use_graph:
                meta = AttnMeta.build(q_lens, ctx_lens, writes, gathers, dev)
        with prof_range("forward", sync=True):
            if use_graph:
                logits = r.run(tokens, positions, [w[0] for w in writes], gathers, ctx_lens)
            else:
                logits = self.model(
                    torch.tensor(tokens, device=dev),
                    torch.tensor(positions, device=dev),
                    meta,
                    self.kv_cache.k,
                    self.kv_cache.v,
                    torch.tensor(logits_idx, dtype=torch.long, device=dev),
                )

        for item in out.scheduled:
            item.seq.num_computed_tokens += item.num_new_tokens
            self.kv_cache.on_computed(item.seq)

        sample_cm = prof_range("sample")
        sample_cm.__enter__()
        now = time.monotonic()
        results: list[RequestOutput] = []
        logits = logits.cpu()
        for i, seq in enumerate(to_sample):
            tok = sample(logits[i], seq.params, seq.generator)
            seq.output_token_ids.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
                for o in self.observers:
                    o.on_first_token(seq)
            seq.last_token_time = now
            for o in self.observers:
                o.on_token(seq, tok)
            reason = self._stop_reason(seq, tok)
            if reason:
                self.scheduler.finish(seq, reason)
                for o in self.observers:
                    o.on_request_finished(seq)
            results.append(RequestOutput(seq.seq_id, [tok], reason is not None, reason, seq))
        sample_cm.__exit__(None, None, None)

        self.num_steps += 1
        dt = time.monotonic() - t0
        for o in self.observers:
            o.on_step(self, out, dt)
        return results

    def _stop_reason(self, seq: Sequence, tok: int) -> str | None:
        p = seq.params
        if not p.ignore_eos and (tok in self.eos_ids or (p.stop_token_ids and tok in p.stop_token_ids)):
            return "stop"
        if len(seq.output_token_ids) >= p.max_tokens or seq.num_tokens >= self.config.max_model_len:
            return "length"
        return None

    # ------------------------------------------------------------------ helpers
    def generate(self, prompts: list[list[int]], params: SamplingParams | None = None) -> list[list[int]]:
        """Offline batch generation: returns output token ids per prompt, in order."""
        seqs = [self.add_request(p, params) for p in prompts]
        while self.has_unfinished():
            self.step()
        return [s.output_token_ids for s in seqs]

    # ------------------------------------------------------------------ KV export / import
    # Opt-in helpers for disaggregated prefill/decode (module 12). Nothing else calls them.
    def export_kv(self, seq: Sequence) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy out the cached K/V of seq's first `num_computed_tokens` tokens.
        Returns (k, v), each [num_layers, n_tokens, num_kv_heads, head_dim] on the CPU."""
        idx = torch.tensor(self.kv_cache.slots(seq, 0, seq.num_computed_tokens), dtype=torch.long, device=self.device)
        k = torch.stack([kc[idx] for kc in self.kv_cache.k]).cpu()
        v = torch.stack([vc[idx] for vc in self.kv_cache.v]).cpu()
        return k, v

    def import_kv(self, seq: Sequence, k: torch.Tensor, v: torch.Tensor) -> bool:
        """Install K/V computed elsewhere for seq's first k.shape[1] tokens, then queue seq.
        seq must have at least one token beyond the imported ones (e.g. the first sampled token),
        so its next step is a decode. Call from the engine thread. False if the cache is full."""
        n = k.shape[1]
        if seq.num_computed_tokens != 0 or n >= seq.num_tokens:
            raise ValueError("import_kv needs a fresh sequence with at least one token after the imported KV")
        if not self.kv_cache.allocate(seq, n):
            return False
        idx = torch.tensor(self.kv_cache.slots(seq, 0, n), dtype=torch.long, device=self.device)
        for layer in range(len(self.kv_cache.k)):
            self.kv_cache.k[layer][idx] = k[layer].to(self.device, self.kv_cache.k[layer].dtype)
            self.kv_cache.v[layer][idx] = v[layer].to(self.device, self.kv_cache.v[layer].dtype)
        seq.num_computed_tokens = n
        self.kv_cache.on_computed(seq)
        self.add_sequence(seq)
        return True

    def stats(self) -> dict:
        return {
            "num_running": len(self.scheduler.running),
            "num_waiting": len(self.scheduler.waiting),
            "kv_cache_usage": self.kv_cache.usage(),
            "num_preemptions": self.scheduler.num_preemptions,
            "num_steps": self.num_steps,
            "kv_cache_bytes": self.kv_cache.bytes,
        }


def default_device() -> str:
    return str(pick_device("auto"))
