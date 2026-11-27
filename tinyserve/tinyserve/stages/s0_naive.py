"""Stage 0: the naive generate loop. Recompute the WHOLE sequence for every new token.

    python -m tinyserve.stages.s0_naive --max-tokens 64

Watch the per-token time grow as the sequence gets longer: work per token is O(length),
so total work is O(length^2). Module 07, step 1.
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
    tokens = torch.tensor([ids], device=model.device)

    times = []
    for _ in range(args.max_tokens):
        t = time.perf_counter()
        logits, _ = model.forward_simple(tokens)  # the entire sequence, every time
        nxt = logits[0, -1].argmax()
        tokens = torch.cat([tokens, nxt.view(1, 1)], dim=1)
        times.append(time.perf_counter() - t)

    print(tok.decode(tokens[0]))
    print(f"\nfirst token: {times[0]*1000:.1f} ms | token 16: {times[min(15, len(times)-1)]*1000:.1f} ms | "
          f"last token: {times[-1]*1000:.1f} ms | total: {sum(times):.2f} s")


if __name__ == "__main__":
    main()
