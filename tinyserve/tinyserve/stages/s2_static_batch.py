"""Stage 2: static batching with padding.

    python -m tinyserve.stages.s2_static_batch --batch 8

All prompts are LEFT-padded to the same length and decoded together for max_tokens
steps. One forward pass serves the whole batch, so throughput rises, but everyone waits
for the longest request, and padding wastes compute. Module 07, step 3.
"""

import argparse
import time

import torch

from tinyserve.loader import load_model

PROMPTS = [
    "The capital of France is",
    "Write a haiku about GPUs:",
    "def fibonacci(n):",
    "Three facts about the moon:",
    "Explain TCP in one sentence:",
    "The best way to learn systems programming is",
    "List of prime numbers: 2, 3, 5,",
    "Once upon a time, in a datacenter far away,",
]


def generate_static(model, prompt_ids: list[list[int]], max_tokens: int, pad_id: int):
    B = len(prompt_ids)
    L = max(len(p) for p in prompt_ids)
    dev = model.device
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    valid = torch.zeros(B, L, dtype=torch.bool)
    for b, p in enumerate(prompt_ids):
        ids[b, L - len(p) :] = torch.tensor(p)
        valid[b, L - len(p) :] = True
    ids, valid = ids.to(dev), valid.to(dev)
    positions = (valid.long().cumsum(-1) - 1).clamp(min=0)  # real tokens start at position 0

    # mask[b, q, k]: causal AND key is not padding
    causal = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
    mask = causal[None] & valid[:, None, :]
    mask |= torch.eye(L, dtype=torch.bool, device=dev)[None]  # padding rows attend to themselves (no NaN)
    logits, past = model.forward_simple(ids, positions, None, mask[:, None])
    outs = [[int(t)] for t in logits[:, -1].argmax(-1)]

    for step in range(1, max_tokens):
        last = torch.tensor([[o[-1]] for o in outs], device=dev)
        positions = positions[:, -1:] + 1
        valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        logits, past = model.forward_simple(last, positions, past, valid[:, None, None, :])
        for b in range(B):
            outs[b].append(int(logits[b, -1].argmax()))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, cfg, path = load_model(args.model, args.device)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    prompts = (PROMPTS * ((args.batch + len(PROMPTS) - 1) // len(PROMPTS)))[: args.batch]
    prompt_ids = [tok(p)["input_ids"] for p in prompts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    t = time.perf_counter()
    outs = generate_static(model, prompt_ids, args.max_tokens, pad)
    dt = time.perf_counter() - t
    for p, o in zip(prompts[:3], outs):
        print(repr(p + tok.decode(o))[:100])
    total = args.batch * args.max_tokens
    print(f"\nbatch={args.batch}: {total} tokens in {dt:.2f} s -> {total/dt:.1f} tok/s total, "
          f"{args.max_tokens/dt:.1f} tok/s per sequence")


if __name__ == "__main__":
    main()
