import os

import pytest
import torch

MODEL = os.environ.get("TINYSERVE_TEST_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")

PROMPTS = [
    "The capital of France is",
    "Write a haiku about GPUs:",
    "def fibonacci(n):",
    "The capital of France is a city that",
    "List three prime numbers and explain why each one is prime. First,",
    "In computer networking, the TCP handshake works as follows:",
]


@pytest.fixture(scope="session")
def loaded():
    from tinyserve.loader import load_model

    model, cfg, path = load_model(MODEL, device="cpu", dtype="float32")
    from transformers import AutoTokenizer

    return model, cfg, path, AutoTokenizer.from_pretrained(path)


@pytest.fixture(scope="session")
def reference(loaded):
    """Greedy outputs from Hugging Face transformers' own Llama implementation (tests only)."""
    from transformers import AutoModelForCausalLM

    _, _, path, tok = loaded
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    out = {}
    for p in PROMPTS:
        ids = tok(p)["input_ids"]
        g = hf.generate(torch.tensor([ids]), max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        out[p] = g[0, len(ids):].tolist()
    return out
