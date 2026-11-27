"""Download a model from the Hugging Face Hub (or use a local directory) and load its weights."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import ModelConfig
from .model import TinyLM

WEIGHT_PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]


def resolve_model_path(model: str) -> Path:
    p = Path(model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    # Only fetch what we need (many repos also ship ONNX / GGUF files).
    return Path(snapshot_download(model, allow_patterns=WEIGHT_PATTERNS))


def pick_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype != "auto":
        return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if device.type == "cuda":
        # T4 and older have no fast bf16: use fp16 there.
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32  # CPU: fp32 is the fastest and most accurate option


def load_model(
    model: str, device: str = "auto", dtype: str = "auto", lora: str | None = None
) -> tuple[TinyLM, ModelConfig, Path]:
    path = resolve_model_path(model)
    cfg = ModelConfig.from_pretrained(path)
    dev = pick_device(device)
    dt = pick_dtype(dtype, dev)

    with torch.device("meta"):
        lm = TinyLM(cfg)

    index = path / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    state: dict[str, torch.Tensor] = {}
    for f in files:
        state.update(load_file(str(path / f)))
    if lora:  # module 19: fold a PEFT LoRA adapter into the base weights (see lora.py)
        from .lora import load_adapter, merge_into_state_dict

        merged = merge_into_state_dict(state, load_adapter(lora))
        print(f"tinyserve: merged LoRA adapter {lora} into {len(merged)} weight matrices", flush=True)
    if cfg.tie_word_embeddings or "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    # Our module names mirror Hugging Face's, so the state dict loads 1:1.
    missing, unexpected = lm.load_state_dict(state, strict=False, assign=True)
    missing = [m for m in missing if not m.endswith("inv_freq")]
    if missing:
        raise RuntimeError(f"missing weights: {missing[:5]}")
    lm.init_rope(dev)
    lm = lm.to(device=dev, dtype=dt).eval()
    lm.rope_to(dev)  # keep RoPE tables in fp32
    return lm, cfg, path
