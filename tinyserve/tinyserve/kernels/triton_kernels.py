"""Triton kernels for tinyserve (module 09).

Two memory-bound ops that PyTorch runs as several separate kernels:

* RMSNorm:  read x, square, mean, rsqrt, multiply, multiply by weight  -> 1 kernel, 1 read + 1 write
* SiLU*mul: read gate, read up, silu, multiply                          -> 1 kernel, no intermediate

Both are memory-bound, so the speedup comes from moving fewer bytes and launching
fewer kernels, not from doing less math.

Triton ships Linux wheels. On a CPU-only Linux box you can still *run* these kernels
for correctness with the interpreter: TRITON_INTERPRET=1 (slow, numpy-based).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, W, Y, x_row_stride, y_row_stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # one program instance per row (token)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd) * w
    tl.store(Y + row * y_row_stride + cols, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(N)
    _rmsnorm_kernel[(x2.shape[0],)](x2, weight, y, x2.stride(0), y.stride(0), N, eps, BLOCK=BLOCK)
    return y.view(shape)


@triton.jit
def _silu_mul_kernel(G, U, O, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)


def silu_mul_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate, up = gate.contiguous(), up.contiguous()
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 1024
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](gate, up, out, n, BLOCK=BLOCK)
    return out


@triton.jit
def _silu_mul_packed_kernel(GU, O, I, gu_row_stride, o_row_stride, BLOCK: tl.constexpr):
    # 2D launch grid: (rows, column blocks). gate = GU[row, :I], up = GU[row, I:2I]
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    base = GU + row * gu_row_stride
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + I + cols, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + row * o_row_stride + cols, o.to(O.dtype.element_ty), mask=mask)


def silu_mul_packed_triton(gate_up: torch.Tensor) -> torch.Tensor:
    shape = gate_up.shape
    I = shape[-1] // 2
    gu = gate_up.reshape(-1, 2 * I)
    if gu.stride(-1) != 1:
        gu = gu.contiguous()
    out = torch.empty(gu.shape[0], I, device=gu.device, dtype=gu.dtype)
    BLOCK = 1024
    grid = (gu.shape[0], triton.cdiv(I, BLOCK))
    _silu_mul_packed_kernel[grid](gu, out, I, gu.stride(0), out.stride(0), BLOCK=BLOCK)
    return out.view(*shape[:-1], I)
