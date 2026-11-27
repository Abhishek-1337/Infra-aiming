"""Stage 1: one sequence with a KV cache.

    python -m tinyserve.stages.s1_kvcache --max-tokens 64

Prefill runs the prompt once and stores every layer's K and V. Each decode step then
feeds ONE token and appends one K/V row per layer. Per-token time becomes ~flat.
Compare with stage 0. Module 07, step 2.
"""

import argparse
import time

import torch

from tinyserve.loader import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--prompt", default="The three most important ideas in computer systems are")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, cfg, path = load_model(args.model, args.device)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(args.prompt)["input_ids"]
    x = torch.tensor([ids], device=model.device)

    t = time.perf_counter()
    logits, past = model.forward_simple(x)  # prefill: whole prompt, fills the cache
    ttft = time.perf_counter() - t
    out = [int(logits[0, -1].argmax())]

    times = []
    for _ in range(args.max_tokens - 1):
        t = time.perf_counter()
        logits, past = model.forward_simple(torch.tensor([[out[-1]]], device=model.device), past=past)
        out.append(int(logits[0, -1].argmax()))
        times.append(time.perf_counter() - t)

    kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in past)
    print(tok.decode(ids + out))
    print(f"\nprefill (TTFT): {ttft*1000:.1f} ms for {len(ids)} tokens | "
          f"decode: {sum(times)/len(times)*1000:.1f} ms/token avg | "
          f"KV cache: {kv_bytes/1e6:.2f} MB for {len(ids)+len(out)-1} tokens "
          f"({kv_bytes/(len(ids)+len(out)-1)/1024:.1f} KiB/token)")


if __name__ == "__main__":
    main()
