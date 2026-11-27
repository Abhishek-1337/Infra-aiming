"""The KV transfer format: a safetensors blob (header + raw tensor bytes) with JSON metadata.

safetensors is a good wire format here: zero-copy friendly, no pickle (safe to load from
another machine), and the header tells you dtype/shape. Real systems (vLLM's KV connectors,
NIXL, Mooncake) skip serialization entirely and RDMA the blocks GPU-to-GPU.
"""

from __future__ import annotations

import json
import struct

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

WIRE_DTYPES = {"auto": None, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pack_kv(k: torch.Tensor, v: torch.Tensor, meta: dict, wire_dtype: str = "auto") -> bytes:
    dt = WIRE_DTYPES[wire_dtype]
    if dt is not None:
        k, v = k.to(dt), v.to(dt)
    return st_save({"k": k.contiguous(), "v": v.contiguous()}, metadata={"json": json.dumps(meta)})


def unpack_kv(data: bytes) -> tuple[torch.Tensor, torch.Tensor, dict]:
    (header_len,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + header_len])
    meta = json.loads(header.get("__metadata__", {}).get("json", "{}"))
    t = st_load(data)
    return t["k"], t["v"], meta
