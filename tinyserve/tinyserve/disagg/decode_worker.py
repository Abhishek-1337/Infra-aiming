"""Decode worker: receives a prompt's KV cache + first token and keeps generating.

    POST /decode   body = safetensors blob from the prefill worker, metadata also carries
                   {prompt_token_ids, first_token, max_tokens, temperature, top_p, seed, ignore_eos}
      -> application/x-ndjson stream, one line per step:
         {"token_ids": [..], "finish_reason": null | "stop" | "length" | ...}
         The first line is {"import_seconds": ..., "kv_tokens": ...} (bookkeeping, no tokens).

It runs the normal engine loop (`server.AsyncEngine`); the only difference is how requests
enter: `engine.import_kv` writes the received K/V into freshly allocated blocks and the
sequence starts life as a decode. If memory gets tight and the sequence is preempted, the
engine falls back to recomputing the prompt locally: slower, still correct.
"""

from __future__ import annotations

import asyncio
import json
import queue
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..engine import LLMEngine, RequestOutput
from ..sampling import SamplingParams
from ..server import AsyncEngine
from .wire import unpack_kv


class DecodeAsyncEngine(AsyncEngine):
    """AsyncEngine that also accepts ("add_kv", (seq, k, v, timing)) in its inbox."""

    def _drain_inbox(self, block: bool) -> None:
        try:
            item = self._inbox.get(timeout=0.05) if block else self._inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            kind, payload = item
            if kind == "add":
                self.engine.add_sequence(payload)
            elif kind == "abort":
                self.engine.abort(payload)
            elif kind == "add_kv":
                seq, k, v, timing = payload
                t0 = time.monotonic()
                ok = self.engine.import_kv(seq, k, v)
                timing["import_seconds"] = time.monotonic() - t0
                if not ok:  # no room right now: queue it to be recomputed locally instead
                    self.engine.add_sequence(seq)
                    timing["fallback_recompute"] = True
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return

    async def generate_with_kv(self, seq, k, v, timing: dict):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._streams[seq.seq_id] = (loop, q)
        self._inbox.put(("add_kv", (seq, k, v, timing)))
        finished = False
        try:
            while not finished:
                out: RequestOutput = await q.get()
                finished = out.finished
                yield out
        finally:
            self._streams.pop(seq.seq_id, None)
            if not finished:
                self._inbox.put(("abort", seq.seq_id))


def create_decode_app(engine: LLMEngine) -> FastAPI:
    aengine = DecodeAsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(_app):
        aengine.start()
        yield
        aengine.stop()

    app = FastAPI(title="tinyserve decode worker", lifespan=lifespan)
    app.state.async_engine = aengine
    app.state.engine = engine

    @app.get("/health")
    async def health():
        return {"status": "ok", "role": "decode", **engine.stats()}

    @app.post("/decode")
    async def decode(request: Request):
        t_recv = time.perf_counter()
        blob = await request.body()
        t_body = time.perf_counter()
        k, v, meta = unpack_kv(blob)
        t_unpack = time.perf_counter()
        prompt = meta["prompt_token_ids"]
        if k.shape[1] != len(prompt):
            raise HTTPException(400, f"KV covers {k.shape[1]} tokens but the prompt has {len(prompt)}")
        params = SamplingParams(
            max_tokens=int(meta.get("max_tokens", 256)),
            temperature=float(meta.get("temperature", 0) or 0),
            top_p=float(meta.get("top_p", 1.0)),
            seed=meta.get("seed"),
            ignore_eos=bool(meta.get("ignore_eos", False)),
        )
        try:
            seq = engine.new_sequence(prompt, params)
        except ValueError as e:
            raise HTTPException(400, str(e))
        seq.output_token_ids.append(int(meta["first_token"]))  # sampled by the prefill worker
        seq.first_token_time = time.monotonic()
        timing = {"body_seconds": t_body - t_recv, "unpack_seconds": t_unpack - t_body, "kv_bytes": len(blob), "kv_tokens": int(k.shape[1])}

        async def stream():
            gen = aengine.generate_with_kv(seq, k, v, timing)
            first = True
            async for out in gen:
                if first:
                    yield json.dumps({k_: v_ for k_, v_ in timing.items()}) + "\n"
                    first = False
                yield json.dumps({"token_ids": out.new_token_ids, "finish_reason": out.finish_reason}) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    return app


def main():
    from ..server import build_arg_parser, engine_config_from_args

    ap = build_arg_parser()
    ap.description = "tinyserve decode worker (module 12)"
    ap.set_defaults(port=8002)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    engine = LLMEngine(engine_config_from_args(a))
    print(f"decode worker: {a.model} on {engine.device} | port {a.port}", flush=True)
    import uvicorn

    uvicorn.run(create_decode_app(engine), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
