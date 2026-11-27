"""Optional kernel-level optimizations for tinyserve (module 09).

    from tinyserve import kernels
    kernels.enable(True)                 # model.py's RMSNorm / MLP now call kernels.rmsnorm / silu_mul
    kernels.fuse_projections(model)      # q,k,v -> one qkv_proj GEMM; gate,up -> one gate_up_proj GEMM

`rmsnorm` / `silu_mul` dispatch to Triton when the tensor is on CUDA and Triton is
installed (or TRITON_INTERPRET=1 is set, for CPU correctness checks), and to the plain
PyTorch reference otherwise. So enabling kernels is always safe; it just does nothing
special on CPU/MPS.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from .fusion import fuse_projections, unfuse_projections
from .reference import rmsnorm_ref, silu_mul_packed_ref, silu_mul_ref

_ENABLED = False


def enable(flag: bool = True) -> None:
    global _ENABLED
    _ENABLED = flag


def enabled() -> bool:
    return _ENABLED


@lru_cache(maxsize=1)
def triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def _use_triton(x: torch.Tensor) -> bool:
    if not triton_available():
        return False
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


def backend(x: torch.Tensor) -> str:
    return "triton" if _use_triton(x) else "torch"


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _use_triton(x):
        from .triton_kernels import rmsnorm_triton

        return rmsnorm_triton(x, weight, eps)
    return rmsnorm_ref(x, weight, eps)


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if _use_triton(gate):
        from .triton_kernels import silu_mul_triton

        return silu_mul_triton(gate, up)
    return silu_mul_ref(gate, up)


def silu_mul_packed(gate_up: torch.Tensor) -> torch.Tensor:
    if _use_triton(gate_up):
        from .triton_kernels import silu_mul_packed_triton

        return silu_mul_packed_triton(gate_up)
    return silu_mul_packed_ref(gate_up)


__all__ = [
    "enable",
    "enabled",
    "triton_available",
    "backend",
    "rmsnorm",
    "silu_mul",
    "silu_mul_packed",
    "rmsnorm_ref",
    "silu_mul_ref",
    "silu_mul_packed_ref",
    "fuse_projections",
    "unfuse_projections",
]
