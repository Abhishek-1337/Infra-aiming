"""Prefill worker: computes a prompt's KV cache and first token, then ships both back.

    POST /prefill  {"prompt_token_ids": [...], "temperature": 0, "seed": null}
      -> application/octet-stream: safetensors blob with k, v [layers, n, kv_heads, head_dim]
         and metadata {first_token, num_prompt_tokens, prefill_seconds, queue_seconds}

It is an ordinary tinyserve engine (continuous batching, chunked prefill) that stops every
sequence right after its first token: export the KV, abort the sequence, free the blocks.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
import traceback

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from ..engine import LLMEngine
from ..sampling import SamplingParams
from .wire import pack_kv


class PrefillLoop:
    """Engine thread: admit prompts, step, and hand back (first_token, k, v) as soon as each is ready."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.pending: dict[str, tuple] = {}  # seq_id -> (seq, loop, future, t_submit)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="tinyserve-prefill", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=5)

    def submit(self, seq, loop, fut):
        self.inbox.put((seq, loop, fut, time.monotonic()))

    def _drain(self, block: bool):
        try:
            item = self.inbox.get(timeout=0.05) if block else self.inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            seq, loop, fut, t = item
            self.engine.add_sequence(seq)
            self.pending[seq.seq_id] = (seq, loop, fut, t)
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return

    def _run(self):
        e = self.engine
        while not self._stop.is_set():
            self._drain(block=not e.has_unfinished())
            if not e.has_unfinished():
                continue
            try:
                t0 = time.monotonic()
                outs = e.step()
                dt = time.monotonic() - t0
                for out in outs:
                    item = self.pending.pop(out.seq_id, None)
                    if item is None:
                        continue
                    seq, loop, fut, t_submit = item
                    k, v = e.export_kv(seq)  # the prompt's K/V (first token's K/V is not computed yet)
                    e.abort(seq.seq_id)  # frees its blocks: this worker never decodes
                    sched = seq.first_scheduled_time or t_submit
                    res = (out.new_token_ids[0], k, v, {"queue_seconds": sched - t_submit, "prefill_seconds": time.monotonic() - sched, "last_step_seconds": dt})
                    loop.call_soon_threadsafe(fut.set_result, res)
            except Exception as exc:  # fail everything in flight, keep serving
                traceback.print_exc()
                for sid, (seq, loop, fut, _) in list(self.pending.items()):
                    e.abort(sid)
                    loop.call_soon_threadsafe(fut.set_exception, exc)
                self.pending.clear()


def create_prefill_app(engine: LLMEngine, wire_dtype: str = "auto") -> FastAPI:
    from contextlib import asynccontextmanager

    loop_ = PrefillLoop(engine)

    @asynccontextmanager
    async def lifespan(_app):
        loop_.start()
        yield
        loop_.stop()

    app = FastAPI(title="tinyserve prefill worker", lifespan=lifespan)
    app.state.loop = loop_
    app.state.engine = engine

    @app.get("/health")
    async def health():
        return {"status": "ok", "role": "prefill", **engine.stats()}

    @app.post("/prefill")
    async def prefill(request: Request):
        body = await request.json()
        ids = body["prompt_token_ids"]
        # Run one real step past the prompt: max_tokens=2 and ignore_eos so the engine never
        # finishes (and frees) the sequence before we export its KV.
        params = SamplingParams(max_tokens=2, temperature=float(body.get("temperature", 0) or 0),
                                top_p=float(body.get("top_p", 1.0)), seed=body.get("seed"), ignore_eos=True)
        try:
            seq = engine.new_sequence(ids, params)
        except ValueError as e:
            raise HTTPException(400, str(e))
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        loop_.submit(seq, loop, fut)
        first, k, v, timing = await fut
        t0 = time.perf_counter()
        meta = {"first_token": first, "num_prompt_tokens": len(ids), **timing}
        blob = pack_kv(k, v, meta, wire_dtype)
        meta_ser = time.perf_counter() - t0
        return Response(blob, media_type="application/octet-stream", headers={
            "x-kv-bytes": str(len(blob)), "x-serialize-seconds": f"{meta_ser:.6f}", "x-first-token": str(first),
        })

    return app


def main():
    from ..server import build_arg_parser, engine_config_from_args

    ap = build_arg_parser()
    ap.description = "tinyserve prefill worker (module 12)"
    ap.set_defaults(port=8001)
    ap.add_argument("--wire-dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"],
                    help="cast KV before sending (float16 halves the bytes on a float32 CPU engine)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    engine = LLMEngine(engine_config_from_args(a))
    print(f"prefill worker: {a.model} on {engine.device} | port {a.port}", flush=True)
    import uvicorn

    uvicorn.run(create_prefill_app(engine, a.wire_dtype), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
