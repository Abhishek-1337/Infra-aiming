"""Serve a LoRA adapter by merging it into the base weights at load time (module 19).

A PEFT LoRA adapter is a directory (or Hub repo) with:
    adapter_config.json            r, lora_alpha, target_modules, use_rslora, ...
    adapter_model.safetensors      pairs of tensors per adapted Linear layer:
        base_model.model.<module path>.lora_A.weight   shape [r, in_features]
        base_model.model.<module path>.lora_B.weight   shape [out_features, r]

LoRA replaces y = W x with y = W x + scale * B (A x), where scale = lora_alpha / r
(or lora_alpha / sqrt(r) with rsLoRA). Merging folds that into one matrix:

    W_merged = W + scale * (B @ A)

After merging, the adapter costs nothing at inference time: same shapes, same speed.
The price: one adapter per server process. Serving many adapters on one base model at once
(S-LoRA, vLLM's --enable-lora) keeps A and B separate and batches them per request;
that is a great stretch exercise.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file


@dataclass
class LoraAdapter:
    path: Path
    r: int
    alpha: float
    scale: float
    target_modules: list[str]
    tensors: dict[str, torch.Tensor]


def resolve_adapter_path(adapter: str) -> Path:
    p = Path(adapter)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(adapter, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))


def load_adapter(adapter: str) -> LoraAdapter:
    path = resolve_adapter_path(adapter)
    cfg = json.loads((path / "adapter_config.json").read_text())
    if cfg.get("peft_type", "LORA").upper() != "LORA":
        raise ValueError(f"only LoRA adapters are supported, got peft_type={cfg.get('peft_type')}")
    if cfg.get("fan_in_fan_out"):
        raise ValueError("fan_in_fan_out adapters (GPT-2 style Conv1D) are not supported")
    if cfg.get("modules_to_save"):
        raise ValueError("adapters with modules_to_save (fully trained extra layers) are not supported")
    st = path / "adapter_model.safetensors"
    if not st.exists():
        raise FileNotFoundError(f"{st} not found (old .bin adapters: re-save with safetensors)")
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    tm = cfg.get("target_modules") or []
    return LoraAdapter(path, r, alpha, scale, [tm] if isinstance(tm, str) else list(tm), load_file(str(st)))


def _base_key(lora_key: str) -> tuple[str, str]:
    """'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'
    -> ('model.layers.0.self_attn.q_proj.weight', 'A')"""
    k = lora_key
    for prefix in ("base_model.model.",):
        if k.startswith(prefix):
            k = k[len(prefix):]
    for part in ("A", "B"):
        tag = f".lora_{part}."
        if tag in k:
            module, _ = k.split(tag)
            return module + ".weight", part
    raise ValueError(f"unexpected tensor in adapter: {lora_key}")


@torch.no_grad()
def merge_into_state_dict(state: dict[str, torch.Tensor], adapter: LoraAdapter) -> list[str]:
    """Merge the adapter into `state` in place. Returns the names of the merged weights."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, t in adapter.tensors.items():
        base, part = _base_key(key)
        pairs.setdefault(base, {})[part] = t
    merged = []
    for base, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{base}: adapter is missing lora_A or lora_B")
        if base not in state:
            raise KeyError(f"adapter targets {base}, which is not in the base model (wrong base model?)")
        W = state[base]
        A, B = ab["A"].float(), ab["B"].float()
        if A.shape[1] != W.shape[1] or B.shape[0] != W.shape[0]:
            raise ValueError(f"{base}: shapes W{tuple(W.shape)} A{tuple(A.shape)} B{tuple(B.shape)} don't fit")
        # Compute AND keep in fp32. Checkpoints are often stored in bf16; rounding the merged
        # matrix back to bf16 here would lose part of the small LoRA update even when you
        # serve in fp32. The loader casts everything to the serving dtype afterwards.
        state[base] = W.float() + adapter.scale * (B @ A)
        merged.append(base)
    return merged
