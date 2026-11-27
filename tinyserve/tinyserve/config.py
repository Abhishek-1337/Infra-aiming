"""Model configuration parsed from a Hugging Face `config.json`.

Supports Llama-architecture decoder-only models: Llama 2/3/3.x, SmolLM/SmolLM2,
Mistral (no sliding window), Qwen2/2.5 (q/k/v bias).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    qkv_bias: bool = False
    mlp_bias: bool = False
    rope_scaling: dict[str, Any] | None = None
    eos_token_ids: list[int] = field(default_factory=list)
    model_type: str = "llama"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        model_type = d.get("model_type", "llama")
        if model_type not in ("llama", "mistral", "qwen2"):
            raise ValueError(f"tinyserve supports Llama-family models; got model_type={model_type!r}")
        if model_type == "mistral" and d.get("sliding_window"):
            # Sliding-window attention is not implemented; fine as long as prompts stay shorter than the window.
            pass
        num_heads = d["num_attention_heads"]
        eos = d.get("eos_token_id")
        eos_ids = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=d.get("num_key_value_heads", num_heads),
            head_dim=d.get("head_dim") or d["hidden_size"] // num_heads,
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=d.get("rope_theta", 10000.0),
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            qkv_bias=d.get("attention_bias", model_type == "qwen2"),
            mlp_bias=d.get("mlp_bias", False),
            rope_scaling=d.get("rope_scaling"),
            eos_token_ids=eos_ids,
            model_type=model_type,
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ModelConfig":
        cfg = cls.from_dict(json.loads((Path(path) / "config.json").read_text()))
        gen = Path(path) / "generation_config.json"
        if gen.exists():
            g = json.loads(gen.read_text()).get("eos_token_id")
            if g is not None:
                for e in g if isinstance(g, list) else [g]:
                    if e not in cfg.eos_token_ids:
                        cfg.eos_token_ids.append(e)
        return cfg

    def kv_bytes_per_token(self, dtype_bytes: int) -> int:
        """2 (K and V) x layers x kv_heads x head_dim x bytes. Same formula as the site's VRAM calculator."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes
