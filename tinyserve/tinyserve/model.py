"""A minimal Llama-family decoder in plain PyTorch.

Module names mirror Hugging Face's (`model.layers.0.self_attn.q_proj`, ...) so the
safetensors checkpoint loads 1:1. Two ways to run it:

* `forward_simple(...)`  - batched [B, L] tensors with an optional per-layer (K, V) list.
                            Used by the learning scripts in `stages/`.
* `forward(...)`         - the engine path. All scheduled tokens from all sequences are
                            packed into one flat [T] tensor; K/V live in a shared slot pool
                            (`kv_cache.py`) and an `AttnMeta` says which slots each sequence
                            reads and writes. Contiguous and paged caches differ only in how
                            slots are assigned, so attention code is identical for both.

Linear layers are plain `nn.Linear` on purpose: tensor parallelism (module 11) can
replace them with column/row-parallel versions without touching the rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import kernels
from .config import ModelConfig


# ----------------------------------------------------------------------------- RoPE


def rope_inv_freq(cfg: ModelConfig, device: torch.device) -> torch.Tensor:
    d = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d))
    rs = cfg.rope_scaling or {}
    kind = rs.get("rope_type", rs.get("type"))
    if kind == "llama3":
        # Llama 3.1+ frequency-dependent scaling (same math as HF's _compute_llama3_parameters).
        factor = rs["factor"]
        low, high = rs["low_freq_factor"], rs["high_freq_factor"]
        old_ctx = rs["original_max_position_embeddings"]
        low_wl, high_wl = old_ctx / low, old_ctx / high
        wl = 2 * math.pi / inv
        scaled = torch.where(wl > low_wl, inv / factor, inv)
        smooth = (old_ctx / wl - low) / (high - low)
        mid = (1 - smooth) * scaled / factor + smooth * scaled
        is_mid = (wl >= high_wl) & (wl <= low_wl)
        inv = torch.where(is_mid, mid, scaled)
    elif kind not in (None, "default"):
        raise NotImplementedError(f"rope_scaling type {kind!r} is not supported by tinyserve")
    return inv


def rope_cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype):
    freqs = positions.to(torch.float32)[..., None] * inv_freq  # [..., D/2]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


# ----------------------------------------------------------------------------- attention metadata


@dataclass
class AttnMeta:
    """Everything attention needs to know about one engine step.

    T = total new tokens this step (all sequences), B = sequences in the step,
    Qmax = longest new-token run, Kmax = longest context (cached + new).
    """

    write_slots: torch.Tensor  # [T]        slot index where each new token's K/V is stored
    gather_slots: torch.Tensor  # [B, Kmax]  slots of each sequence's full context (padded with 0)
    q_batch_idx: torch.Tensor  # [T]        which sequence each new token belongs to
    q_pos_idx: torch.Tensor  # [T]        its index inside that sequence's new tokens
    q_max: int
    mask: torch.Tensor  # [B, 1, Qmax, Kmax] True = may attend

    @classmethod
    def build(
        cls,
        q_lens: list[int],
        ctx_lens: list[int],
        write_slots: list[list[int]],
        gather_slots: list[list[int]],
        device: torch.device,
    ) -> "AttnMeta":
        B = len(q_lens)
        q_max, k_max = max(q_lens), max(ctx_lens)
        gather = torch.zeros(B, k_max, dtype=torch.long)
        mask = torch.zeros(B, 1, q_max, k_max, dtype=torch.bool)
        qb, qp = [], []
        for b, (ql, cl, gs) in enumerate(zip(q_lens, ctx_lens, gather_slots)):
            gather[b, :cl] = torch.tensor(gs, dtype=torch.long)
            start = cl - ql  # absolute position of this step's first new token
            rows = start + torch.arange(ql)  # absolute position of each new token
            mask[b, 0, :ql, :] = torch.arange(k_max)[None, :] <= rows[:, None]  # causal
            mask[b, 0, ql:, 0] = True  # padded query rows: attend to slot 0 to avoid NaNs (discarded)
            qb += [b] * ql
            qp += list(range(ql))
        flat_write = [s for ws in write_slots for s in ws]
        return cls(
            write_slots=torch.tensor(flat_write, dtype=torch.long, device=device),
            gather_slots=gather.to(device),
            q_batch_idx=torch.tensor(qb, dtype=torch.long, device=device),
            q_pos_idx=torch.tensor(qp, dtype=torch.long, device=device),
            q_max=q_max,
            mask=mask.to(device),
        )


# ----------------------------------------------------------------------------- layers


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if kernels.enabled():  # module 09: one fused kernel instead of ~6
            return kernels.rmsnorm(x, self.weight, self.eps)
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads, self.n_kv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.d, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.d, cfg.hidden_size, bias=False)
        self.qkv_proj: nn.Linear | None = None  # set by kernels.fuse_projections (module 09)

    # --- engine path: packed tokens + slot pool -------------------------------------------
    def forward(self, x, cos, sin, meta: AttnMeta, k_cache: torch.Tensor, v_cache: torch.Tensor):
        T = x.shape[0]
        if self.qkv_proj is not None:  # module 09: one GEMM instead of three
            # view as heads first, then split along the head axis: q/k/v stay views, no copies
            q, k, v = self.qkv_proj(x).view(T, self.n_heads + 2 * self.n_kv, self.d).split([self.n_heads, self.n_kv, self.n_kv], dim=1)
        else:
            q = self.q_proj(x).view(T, self.n_heads, self.d)
            k = self.k_proj(x).view(T, self.n_kv, self.d)
            v = self.v_proj(x).view(T, self.n_kv, self.d)
        q = apply_rope(q, cos[:, None, :], sin[:, None, :])
        k = apply_rope(k, cos[:, None, :], sin[:, None, :])

        # 1) write this step's K/V into their slots
        k_cache[meta.write_slots] = k
        v_cache[meta.write_slots] = v

        # 2) gather each sequence's whole context: [B, Kmax, n_kv, d] -> [B, n_kv, Kmax, d]
        K = k_cache[meta.gather_slots].transpose(1, 2)
        V = v_cache[meta.gather_slots].transpose(1, 2)
        rep = self.n_heads // self.n_kv  # grouped-query attention: share each KV head
        K = K.repeat_interleave(rep, dim=1)
        V = V.repeat_interleave(rep, dim=1)

        # 3) unpack flat queries into [B, n_heads, Qmax, d]
        B = meta.gather_slots.shape[0]
        Q = q.new_zeros(B, meta.q_max, self.n_heads, self.d)
        Q[meta.q_batch_idx, meta.q_pos_idx] = q
        Q = Q.transpose(1, 2)

        out = F.scaled_dot_product_attention(Q, K, V, attn_mask=meta.mask)  # [B, H, Qmax, d]
        out = out.transpose(1, 2)[meta.q_batch_idx, meta.q_pos_idx]  # back to [T, H, d]
        return self.o_proj(out.reshape(T, self.n_heads * self.d))

    # --- learning path: [B, L] with optional past (K, V) ----------------------------------
    def forward_simple(self, x, cos, sin, past, attn_mask):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv, self.d).transpose(1, 2)
        q = apply_rope(q, cos[:, None], sin[:, None])
        k = apply_rope(k, cos[:, None], sin[:, None])
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        new_past = (k, v)
        rep = self.n_heads // self.n_kv
        K, V = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        if attn_mask is None:
            # plain causal mask, offset by the cached length
            Lk = K.shape[2]
            attn_mask = torch.ones(L, Lk, dtype=torch.bool, device=x.device).tril(diagonal=Lk - L)
        out = F.scaled_dot_product_attention(q, K, V, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * self.d)
        return self.o_proj(out), new_past


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)
        self.gate_up_proj: nn.Linear | None = None  # set by kernels.fuse_projections (module 09)

    def forward(self, x):
        if self.gate_up_proj is not None:  # module 09: one GEMM for gate and up
            gu = self.gate_up_proj(x)
            act = kernels.silu_mul_packed(gu) if kernels.enabled() else kernels.silu_mul_packed_ref(gu)
            return self.down_proj(act)
        if kernels.enabled():
            return self.down_proj(kernels.silu_mul(self.gate_proj(x), self.up_proj(x)))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))  # SwiGLU


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class LlamaModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = LlamaModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.inv_freq: torch.Tensor | None = None  # plain attribute: stays fp32 across .to(dtype)

    def init_rope(self, device: torch.device):
        self.inv_freq = rope_inv_freq(self.cfg, device)

    def rope_to(self, device: torch.device):
        assert self.inv_freq is not None
        self.inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,  # [T] packed tokens of every scheduled sequence
        positions: torch.Tensor,  # [T] absolute position of each token in its sequence
        meta: AttnMeta,
        k_caches: list[torch.Tensor],  # per layer [num_slots, n_kv, d]
        v_caches: list[torch.Tensor],
        logits_indices: torch.Tensor,  # [N] which packed tokens need next-token logits
    ) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        cos, sin = rope_cos_sin(self.inv_freq, positions, h.dtype)
        for i, layer in enumerate(self.model.layers):
            h = h + layer.self_attn(layer.input_layernorm(h), cos, sin, meta, k_caches[i], v_caches[i])
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.model.norm(h[logits_indices])  # only compute logits where we will sample
        return self.lm_head(h).float()

    @torch.inference_mode()
    def forward_simple(self, input_ids, positions=None, past=None, attn_mask=None):
        """input_ids [B, L] -> (logits [B, L, V], new_past). `past` is a per-layer list of (K, V)."""
        B, L = input_ids.shape
        if positions is None:
            start = 0 if past is None else past[0][0].shape[2]
            positions = torch.arange(start, start + L, device=input_ids.device).expand(B, L)
        h = self.model.embed_tokens(input_ids)
        cos, sin = rope_cos_sin(self.inv_freq, positions, h.dtype)
        new_past = []
        for i, layer in enumerate(self.model.layers):
            a, kv = layer.self_attn.forward_simple(
                layer.input_layernorm(h), cos, sin, None if past is None else past[i], attn_mask
            )
            h = h + a
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            new_past.append(kv)
        return self.lm_head(self.model.norm(h)).float(), new_past
