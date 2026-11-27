"""Plain PyTorch versions of the ops we fuse. They are the ground truth for tests, and
the fallback on machines without Triton (CPU, Apple MPS)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Same math as model.RMSNorm: normalize in fp32, cast back, then scale.
    Unfused this is ~6 kernels: cast, pow, mean, add+rsqrt, mul, cast, mul."""
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dt)


def silu_mul_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU's elementwise part: silu(gate) * up. Unfused: 2 kernels, and the
    intermediate silu(gate) makes a full round trip through memory."""
    return F.silu(gate) * up


def silu_mul_packed_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Same, for a fused gate_up projection whose output is [..., 2 * I] = [gate | up]."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
