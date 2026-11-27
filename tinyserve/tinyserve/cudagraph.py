"""CUDA graphs for decode steps (module 09).

Why: at small batch sizes a decode step is ~30 layers x ~15 small kernels. Each launch costs
the CPU a few microseconds of Python + PyTorch dispatch + driver work, and the GPU sits idle
between them. A CUDA graph records the whole sequence of kernels once and replays it with a
single launch.

The catch: a graph replays *exactly* the recorded kernels with *exactly* the recorded memory
addresses and shapes. So:

* inputs must live in static buffers that we copy into before each replay;
* shapes must be fixed, so we keep one graph per (batch size, context bucket). The context
  length (Kmax) changes every step, so we round it up to a multiple of `k_bucket` and pad the
  gather table with slot 0 under a False mask;
* only pure decode steps (1 new token per sequence) use graphs. Prefill has variable shapes
  and is compute-bound anyway, so it runs eagerly. vLLM makes the same split.

`capture=False` runs the same static-buffer path eagerly. It works on CPU/MPS and lets the
tests check the padding logic without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import AttnMeta, TinyLM


@dataclass
class _Entry:
    bufs: dict[str, torch.Tensor]
    graph: "torch.cuda.CUDAGraph | None"
    out: torch.Tensor | None


class DecodeGraphRunner:
    def __init__(
        self,
        model: TinyLM,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        max_batch: int,
        max_model_len: int,
        k_bucket: int = 256,
        capture: bool | None = None,
    ):
        self.model = model
        self.k_caches, self.v_caches = k_caches, v_caches
        self.max_batch = max_batch
        self.k_bucket = k_bucket
        self.max_k = -(-max_model_len // k_bucket) * k_bucket
        self.device = model.device
        self.capture = (self.device.type == "cuda") if capture is None else capture
        if self.capture and self.device.type != "cuda":
            raise ValueError("CUDA graph capture needs a CUDA device")
        self.pool = torch.cuda.graph_pool_handle() if self.capture else None
        self.entries: dict[tuple[int, int], _Entry] = {}
        self.num_captures = 0
        self.num_replays = 0

    # ------------------------------------------------------------------ buffers
    def _bucket(self, k: int) -> int:
        return min(-(-k // self.k_bucket) * self.k_bucket, self.max_k)

    def _new_bufs(self, B: int, Kb: int) -> dict[str, torch.Tensor]:
        d = self.device
        return {
            "input_ids": torch.zeros(B, dtype=torch.long, device=d),
            "positions": torch.zeros(B, dtype=torch.long, device=d),
            "write_slots": torch.zeros(B, dtype=torch.long, device=d),
            "gather": torch.zeros(B, Kb, dtype=torch.long, device=d),
            "mask": torch.zeros(B, 1, 1, Kb, dtype=torch.bool, device=d),
            # constant for decode: token i belongs to sequence i, position 0 of its new tokens
            "q_batch_idx": torch.arange(B, device=d),
            "q_pos_idx": torch.zeros(B, dtype=torch.long, device=d),
            "logits_idx": torch.arange(B, device=d),
        }

    def _fill(self, bufs, tokens, positions, write_slots, gathers, ctx_lens) -> None:
        B, Kb = bufs["gather"].shape
        gather = torch.zeros(B, Kb, dtype=torch.long)
        mask = torch.zeros(B, 1, 1, Kb, dtype=torch.bool)
        for b, (g, n) in enumerate(zip(gathers, ctx_lens)):
            gather[b, :n] = torch.tensor(g, dtype=torch.long)
            mask[b, 0, 0, :n] = True  # padded columns stay False: they read slot 0 but get zero weight
        nb = self.device.type == "cuda"
        bufs["input_ids"].copy_(torch.tensor(tokens, dtype=torch.long), non_blocking=nb)
        bufs["positions"].copy_(torch.tensor(positions, dtype=torch.long), non_blocking=nb)
        bufs["write_slots"].copy_(torch.tensor(write_slots, dtype=torch.long), non_blocking=nb)
        bufs["gather"].copy_(gather, non_blocking=nb)
        bufs["mask"].copy_(mask, non_blocking=nb)

    def _forward(self, bufs) -> torch.Tensor:
        meta = AttnMeta(
            write_slots=bufs["write_slots"],
            gather_slots=bufs["gather"],
            q_batch_idx=bufs["q_batch_idx"],
            q_pos_idx=bufs["q_pos_idx"],
            q_max=1,
            mask=bufs["mask"],
        )
        return self.model(bufs["input_ids"], bufs["positions"], meta, self.k_caches, self.v_caches, bufs["logits_idx"])

    def _capture(self, bufs) -> tuple["torch.cuda.CUDAGraph", torch.Tensor]:
        # Warm up on a side stream (lets cuBLAS/SDPA pick algorithms and allocate workspaces),
        # then record. Re-running the same step is harmless: it rewrites identical K/V values.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._forward(bufs)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = self._forward(bufs)
        self.num_captures += 1
        return g, out

    # ------------------------------------------------------------------ public
    def can_run(self, batch_size: int, max_ctx: int) -> bool:
        return 0 < batch_size <= self.max_batch and max_ctx <= self.max_k

    def run(self, tokens: list[int], positions: list[int], write_slots: list[int],
            gathers: list[list[int]], ctx_lens: list[int]) -> torch.Tensor:
        """One decode step for len(tokens) sequences. Returns logits [B, vocab] (float32)."""
        B, Kb = len(tokens), self._bucket(max(ctx_lens))
        key = (B, Kb)
        e = self.entries.get(key)
        if e is None:
            e = _Entry(self._new_bufs(B, Kb), None, None)
            self.entries[key] = e
            self._fill(e.bufs, tokens, positions, write_slots, gathers, ctx_lens)
            if self.capture:
                e.graph, e.out = self._capture(e.bufs)
        else:
            self._fill(e.bufs, tokens, positions, write_slots, gathers, ctx_lens)
        if e.graph is None:
            return self._forward(e.bufs)
        e.graph.replay()
        self.num_replays += 1
        return e.out.clone()  # the static output buffer is overwritten by the next replay
