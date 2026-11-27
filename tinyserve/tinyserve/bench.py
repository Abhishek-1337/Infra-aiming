"""Load generator for ANY OpenAI-compatible server (tinyserve, vLLM, SGLang, Ollama, llama-server).

    python -m tinyserve.bench --base-url http://localhost:8000/v1 --model <name> \
        --num-prompts 200 --concurrency 16 --input-len 256 --output-len 128 --json results.json

Measures, per request, from the client's point of view:
  TTFT  time to first token (first streamed content chunk)
  ITL   inter-token latency (gap between streamed chunks)
  E2E   end-to-end latency
and overall output tokens/s and requests/s. `--rate R` sends requests as a Poisson
process (R req/s on average) instead of keeping a fixed number in flight.

Prompts are random common words, about one token each, so `--input-len` is approximate.
`ignore_eos` is sent so every request generates exactly `--output-len` tokens on servers
that support it (tinyserve, vLLM, SGLang).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field

import httpx

WORDS = (
    "the of and to in is was for on are with as by at be this from or have an they which one you were all "
    "we can her has there been if more when will would who so no time out up use about many then them these "
    "some her make like him into has look two more write go see number way could people my than first water "
    "been call who oil its now find long down day did get come made may part over new sound take only little "
    "work know place year live me back give most very after thing our just name good sentence man think say "
    "great where help through much before line right too mean old any same tell boy follow came want show also "
    "around form three small set put end does another well large must big even such because turn here why ask "
    "went men read need land different home us move try kind hand picture again change off play spell air away "
    "animal house point page letter mother answer found study still learn should world high every near add food "
    "between own below country plant last school father keep tree never start city earth eye light thought head"
).split()


@dataclass
class Result:
    ok: bool
    ttft: float = 0.0
    e2e: float = 0.0
    itls: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str = ""


def make_prompt(rng: random.Random, n: int, shared_prefix: str = "") -> str:
    return shared_prefix + " ".join(rng.choice(WORDS) for _ in range(n))


async def one_request(client: httpx.AsyncClient, args, prompt: str) -> Result:
    url = f"{args.base_url.rstrip('/')}/{'chat/completions' if args.endpoint == 'chat' else 'completions'}"
    body: dict = {
        "model": args.model,
        "max_tokens": args.output_len,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not args.no_ignore_eos:
        body["ignore_eos"] = True
    if args.endpoint == "chat":
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if args.tenant:
        headers["X-Tenant"] = args.tenant
    if args.priority is not None:
        headers["X-Priority"] = str(args.priority)
    r = Result(ok=False)
    t0 = time.perf_counter()
    last = None
    chunks = 0
    try:
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                r.error = f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
                return r
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    r.output_tokens = msg["usage"].get("completion_tokens", 0)
                    r.prompt_tokens = msg["usage"].get("prompt_tokens", 0)
                for ch in msg.get("choices", []):
                    text = ch.get("text") if "text" in ch else (ch.get("delta") or {}).get("content")
                    if not text:
                        continue
                    now = time.perf_counter()
                    if last is None:
                        r.ttft = now - t0
                    else:
                        r.itls.append(now - last)
                    last = now
                    chunks += 1
        r.e2e = time.perf_counter() - t0
        r.output_tokens = r.output_tokens or chunks
        r.ok = True
    except Exception as e:  # network errors, timeouts
        r.error = f"{type(e).__name__}: {e}"
    return r


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


async def run(args) -> dict:
    rng = random.Random(args.seed)
    prefix = make_prompt(random.Random(1234), args.shared_prefix_len) + " | " if args.shared_prefix_len else ""
    prompts = [make_prompt(rng, args.input_len, prefix) for _ in range(args.num_prompts)]
    limits = httpx.Limits(max_connections=max(args.concurrency, 1) + 8)
    timeout = httpx.Timeout(args.timeout)
    sem = asyncio.Semaphore(args.concurrency)
    results: list[Result] = []

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

        async def worker(p: str):
            async with sem:
                results.append(await one_request(client, args, p))

        t0 = time.perf_counter()
        tasks = []
        for p in prompts:
            tasks.append(asyncio.create_task(worker(p)))
            if args.rate:
                await asyncio.sleep(rng.expovariate(args.rate))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok]
    e2e = [r.e2e for r in ok]
    itl = [x for r in ok for x in r.itls]
    out_tokens = sum(r.output_tokens for r in ok)
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "num_prompts": args.num_prompts,
        "concurrency": args.concurrency,
        "rate": args.rate,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "duration_s": wall,
        "request_throughput": len(ok) / wall,
        "output_throughput": out_tokens / wall,
        "total_output_tokens": out_tokens,
    }
    for name, xs in (("ttft", ttft), ("itl", itl), ("e2e", e2e)):
        summary[f"mean_{name}_ms"] = statistics.fmean(xs) * 1000 if xs else float("nan")
        for p in (50, 95, 99):
            summary[f"p{p}_{name}_ms"] = pct(xs, p) * 1000
    errors = [r.error for r in results if not r.ok][:5]
    if errors:
        summary["sample_errors"] = errors
    return summary


def print_summary(s: dict) -> None:
    print(f"\n=== {s['model']} @ {s['base_url']} ===")
    print(f"requests: {s['completed']} ok, {s['failed']} failed in {s['duration_s']:.1f} s "
          f"(concurrency={s['concurrency']}, rate={s['rate'] or 'max'})")
    print(f"throughput: {s['request_throughput']:.2f} req/s, {s['output_throughput']:.1f} output tok/s")
    print(f"{'':6}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}   (ms)")
    for name in ("ttft", "itl", "e2e"):
        print(f"{name.upper():6}" + "".join(f"{s[f'{k}_{name}_ms']:9.1f}" for k in ("mean", "p50", "p95", "p99")))
    for e in s.get("sample_errors", []):
        print("error:", e)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible LLM server")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--endpoint", choices=["completions", "chat"], default="completions")
    ap.add_argument("--num-prompts", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8, help="max requests in flight")
    ap.add_argument("--rate", type=float, default=0.0, help="Poisson arrival rate (req/s); 0 = as fast as concurrency allows")
    ap.add_argument("--input-len", type=int, default=128, help="approximate prompt tokens")
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--shared-prefix-len", type=int, default=0, help="identical prefix words on every prompt (prefix caching tests)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-ignore-eos", action="store_true", help="don't send ignore_eos (e.g. for servers that reject it)")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--tenant", default="")
    ap.add_argument("--priority", type=int, default=None, help="send X-Priority (tinyserve: lower = more important)")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="", help="write the summary to this file")
    args = ap.parse_args()
    s = asyncio.run(run(args))
    print_summary(s)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(s, f, indent=2)


if __name__ == "__main__":
    main()
