"""The disaggregation proxy: an OpenAI-compatible front door that stitches prefill and decode together.

    python -m tinyserve.disagg.proxy --port 8000 \
        --prefill http://127.0.0.1:8001 --decode http://127.0.0.1:8002 \
        [--emulate-gbps 1 --emulate-latency-ms 2]

Per request:
  1. tokenize (chat template for /v1/chat/completions)
  2. POST /prefill   -> first token + KV blob          (TTFT is decided here)
  3. stream the first token to the client immediately
  4. [optional] sleep to emulate a slower network: latency + bytes / bandwidth
  5. POST /decode with the KV blob, re-stream its tokens as OpenAI chunks

GET /stats reports KV bytes per request and per token, and where the time went.
bench.py works against it unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..server import Detokenizer
from .wire import pack_kv, unpack_kv


class Stats:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, row: dict):
        self.rows.append(row)
        del self.rows[:-1000]  # keep the last 1000 requests

    def summary(self) -> dict:
        if not self.rows:
            return {"requests": 0}
        n = len(self.rows)
        mean = lambda k: sum(r.get(k, 0.0) for r in self.rows) / n  # noqa: E731
        tok = sum(r["prompt_tokens"] for r in self.rows)
        return {
            "requests": n,
            "mean_prompt_tokens": round(tok / n, 1),
            "mean_kv_bytes": round(mean("kv_bytes")),
            "kv_bytes_per_prompt_token": round(sum(r["kv_bytes"] for r in self.rows) / max(1, tok)),
            "mean_prefill_http_ms": round(1000 * mean("prefill_http_seconds"), 2),
            "mean_prefill_compute_ms": round(1000 * mean("prefill_seconds"), 2),
            "mean_emulated_network_ms": round(1000 * mean("emulated_seconds"), 2),
            "mean_kv_handoff_ms": round(1000 * mean("handoff_seconds"), 2),
            "mean_kv_import_ms": round(1000 * mean("import_seconds"), 2),
        }


def create_proxy_app(tokenizer, prefill_url: str, decode_url: str, model_name: str = "tinyserve-disagg",
                     emulate_gbps: float = 0.0, emulate_latency_ms: float = 0.0,
                     prefill_client: httpx.AsyncClient | None = None, decode_client: httpx.AsyncClient | None = None) -> FastAPI:
    clients: dict[str, httpx.AsyncClient] = {}

    @asynccontextmanager
    async def lifespan(_app):
        timeout = httpx.Timeout(None, connect=10)
        clients["prefill"] = prefill_client or httpx.AsyncClient(base_url=prefill_url, timeout=timeout)
        clients["decode"] = decode_client or httpx.AsyncClient(base_url=decode_url, timeout=timeout)
        yield
        if prefill_client is None:
            await clients["prefill"].aclose()
        if decode_client is None:
            await clients["decode"].aclose()

    app = FastAPI(title="tinyserve disagg proxy", lifespan=lifespan)
    stats = Stats()
    app.state.stats = stats
    tok = tokenizer
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()

    @app.get("/health")
    async def health():
        return {"status": "ok", "role": "proxy"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "tinyserve"}]}

    @app.get("/stats")
    async def get_stats():
        return stats.summary()

    async def token_stream(ids: list[int], body: dict):
        """Yields (token_ids, finish_reason) for the whole generation, and records stats."""
        row: dict = {"prompt_tokens": len(ids)}
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        temperature = 1.0 if body.get("temperature") is None else float(body["temperature"])
        ignore_eos = bool(body.get("ignore_eos", False))

        t0 = time.perf_counter()
        r = await clients["prefill"].post("/prefill", json={"prompt_token_ids": ids, "temperature": temperature,
                                                            "top_p": body.get("top_p", 1.0), "seed": body.get("seed")})
        if r.status_code != 200:
            raise HTTPException(r.status_code, r.text)
        row["prefill_http_seconds"] = time.perf_counter() - t0
        k, v, meta = unpack_kv(r.content)
        row["kv_bytes"] = len(r.content)
        row["prefill_seconds"] = meta.get("prefill_seconds", 0.0)
        first = int(meta["first_token"])
        done = max_tokens <= 1 or (not ignore_eos and first in eos)
        yield [first], ("length" if max_tokens <= 1 else "stop") if done else None
        if done:
            stats.add(row)
            return

        # Forward the KV to the decode worker. Re-pack with the request's decode metadata.
        dmeta = {"prompt_token_ids": ids, "first_token": first, "max_tokens": max_tokens, "temperature": temperature,
                 "top_p": body.get("top_p", 1.0), "seed": body.get("seed"), "ignore_eos": ignore_eos}
        blob = pack_kv(k, v, dmeta)
        t1 = time.perf_counter()
        emulated = 0.0
        if emulate_gbps or emulate_latency_ms:
            emulated = emulate_latency_ms / 1000 + (len(blob) * 8 / (emulate_gbps * 1e9) if emulate_gbps else 0.0)
            await asyncio.sleep(emulated)
        row["emulated_seconds"] = emulated
        async with clients["decode"].stream("POST", "/decode", content=blob,
                                            headers={"content-type": "application/octet-stream"}) as resp:
            if resp.status_code != 200:
                raise HTTPException(resp.status_code, (await resp.aread()).decode())
            got_header = False
            async for line in resp.aiter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                if not got_header:  # bookkeeping line from the decode worker
                    got_header = True
                    row["handoff_seconds"] = time.perf_counter() - t1
                    row["import_seconds"] = msg.get("import_seconds", 0.0)
                    continue
                yield msg["token_ids"], msg["finish_reason"]
        stats.add(row)

    async def run(request: Request, body: dict, ids: list[int], chat: bool):
        rid = ("chatcmpl-" if chat else "cmpl-") + str(int(time.time() * 1e6))
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))
        out_ids: list[int] = []

        def usage():
            return {"prompt_tokens": len(ids), "completion_tokens": len(out_ids), "total_tokens": len(ids) + len(out_ids)}

        if body.get("stream"):

            async def sse():
                detok = Detokenizer(tok)
                if chat:
                    first = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                    yield f"data: {json.dumps(first)}\n\n"
                async for tids, reason in token_stream(ids, body):
                    out_ids.extend(tids)
                    text = detok.push(tids)
                    if chat:
                        choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": reason}
                        chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [choice]}
                    else:
                        chunk = {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                                 "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                if usage_wanted:
                    yield f"data: {json.dumps({'id': rid, 'object': obj, 'created': created, 'model': model_name, 'choices': [], 'usage': usage()})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        reason = None
        async for tids, r in token_stream(ids, body):
            out_ids.extend(tids)
            reason = r
        text = tok.decode(out_ids, skip_special_tokens=True)
        choice = ({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason} if chat
                  else {"index": 0, "text": text, "logprobs": None, "finish_reason": reason})
        return JSONResponse({"id": rid, "object": obj, "created": created, "model": model_name, "choices": [choice], "usage": usage()})

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            ids = prompt if prompt and isinstance(prompt[0], int) else tok(prompt[0])["input_ids"]
        else:
            ids = tok(prompt)["input_ids"]
        return await run(request, body, ids, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        text = tok.apply_chat_template(body.get("messages", []), add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return await run(request, body, ids, chat=True)

    return app


def main():
    ap = argparse.ArgumentParser(description="tinyserve disaggregation proxy (module 12)")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="only used for the tokenizer")
    ap.add_argument("--served-model-name", default="tinyserve-disagg")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prefill", default="http://127.0.0.1:8001")
    ap.add_argument("--decode", default="http://127.0.0.1:8002")
    ap.add_argument("--emulate-gbps", type=float, default=0.0, help="add bytes*8/(gbps*1e9) seconds per KV transfer")
    ap.add_argument("--emulate-latency-ms", type=float, default=0.0, help="add a fixed latency per KV transfer")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from ..loader import resolve_model_path

    tok = AutoTokenizer.from_pretrained(resolve_model_path(a.model))
    app = create_proxy_app(tok, a.prefill, a.decode, a.served_model_name, a.emulate_gbps, a.emulate_latency_ms)
    print(f"disagg proxy :{a.port} -> prefill {a.prefill}, decode {a.decode}"
          + (f" | emulating {a.emulate_gbps} Gb/s + {a.emulate_latency_ms} ms" if a.emulate_gbps or a.emulate_latency_ms else ""), flush=True)
    import uvicorn

    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
