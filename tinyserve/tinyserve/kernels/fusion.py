"""GEMM fusion: fewer, bigger matrix multiplies.

A decoder layer normally launches separate GEMMs for q, k and v, and for gate and up.
They all read the same input, so we can concatenate their weights and do ONE GEMM each:

    qkv_proj:     [hidden] -> [q_dim + 2 * kv_dim]
    gate_up_proj: [hidden] -> [2 * intermediate]

Same FLOPs and same weight bytes (the original layers become views, so nothing is duplicated), but 5 launches become 2 per layer and the input is read
once instead of 3 + 2 times. vLLM does exactly this (QKVParallelLinear, MergedColumnParallelLinear).

Output is identical up to floating-point summation order (usually bit-identical on CPU).
"""

from __future__ import annotations

import torch
from torch import nn


def _cat_linear(linears: list[nn.Linear]) -> nn.Linear:
    """Concatenate weights into one Linear, then turn the originals into *views* of it.

    The fused weight owns the memory; q/k/v (or gate/up) keep working for any code that
    still uses them (TP sharding, LoRA, unfuse), without holding a second copy.
    """
    w = torch.cat([l.weight.data for l in linears], dim=0)
    has_bias = all(l.bias is not None for l in linears)
    fused = nn.Linear(w.shape[1], w.shape[0], bias=has_bias, device=w.device, dtype=w.dtype)
    fused.weight.data = w
    if has_bias:
        fused.bias.data = torch.cat([l.bias.data for l in linears])
    off = 0
    for l in linears:
        n = l.weight.shape[0]
        l.weight.data = fused.weight.data[off : off + n]
        if has_bias:
            l.bias.data = fused.bias.data[off : off + n]
        off += n
    return fused


@torch.no_grad()
def fuse_projections(model) -> None:
    """Add qkv_proj / gate_up_proj to every layer. model.py uses them when present."""
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        if getattr(a, "qkv_proj", None) is None:
            a.qkv_proj = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        if getattr(m, "gate_up_proj", None) is None:
            m.gate_up_proj = _cat_linear([m.gate_proj, m.up_proj])


def unfuse_projections(model) -> None:
    for layer in model.model.layers:
        layer.self_attn.qkv_proj = None
        layer.mlp.gate_up_proj = None
