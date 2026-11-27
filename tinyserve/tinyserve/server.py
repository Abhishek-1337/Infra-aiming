"""OpenAI-compatible HTTP server with streaming.

    python -m tinyserve.server --model HuggingFaceTB/SmolLM2-135M-Instruct --port 8000

Threads: the engine loop runs in ONE background thread (PyTorch work, never blocks the
event loop). FastAPI handlers run on the asyncio loop. Each request gets an asyncio.Queue;
the engine thread pushes tokens into it with loop.call_soon_threadsafe. New requests and
aborts go the other way through a thread-safe queue.Queue (the "inbox").

Endpoints: POST /v1/completions, POST /v1/chat/completions (stream true/false, SSE),
GET /v1/models, GET /health, GET /metrics (only if a metrics module is attached).

Safety limits (module 18), all off by default, see ServerOptions / --help:
  --api-key               require "Authorization: Bearer <key>" on /v1/* (constant-time compare)
  --max-prompt-tokens     reject longer prompts with 400 (max-model-len is always enforced)
  --max-tokens-limit      reject requests asking for more output tokens with 400
  --request-timeout       abort a request (and free its KV cache) after N seconds
Client disconnects always abort the request, so nobody keeps generating for a closed socket.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import math
import os
import queue
import threading
import time
import traceback
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

import torch

from .engine import EngineConfig, LLMEngine, RequestOutput
from .sampling import SamplingParams
from .scheduler import AdmissionRejected
from .sequence import Sequence


@dataclass
class ServerOptions:
    """HTTP-level limits. None = no limit."""

    api_key: str | None = None
    max_prompt_tokens: int | None = None
    max_tokens_limit: int | None = None
    request_timeout: float | None = None  # seconds, whole request (queueing + prefill + decode)
    default_max_tokens: int = 256


class RequestTimeout(Exception):
    pass


class AsyncEngine:
    """Runs LLMEngine.step() in a background thread and fans tokens out to asyncio consumers."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._inbox: queue.Queue = queue.Queue()
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._stop = threading.Event()
        # admission control: requests accepted over HTTP but not yet handed to the engine thread
        self._admitting: dict[str, float] = {}
        self._thread = threading.Thread(target=self._loop, name="tinyserve-engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def reserve(self, seq_id: str) -> None:
        self._admitting[seq_id] = time.monotonic()

    def num_pending(self) -> int:
        """Requests accepted but not yet visible in the scheduler's waiting queue."""
        now = time.monotonic()
        for k, t in list(self._admitting.items()):
            if now - t > 5.0:  # accepted but never streamed (client left early)
                del self._admitting[k]
        return len(self._admitting) + self._inbox.qsize()

    # --- engine thread -----------------------------------------------------------------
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
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._drain_inbox(block=not self.engine.has_unfinished())
            if not self.engine.has_unfinished():
                continue
            try:
                outputs = self.engine.step()
            except Exception:  # keep serving; fail the in-flight requests
                traceback.print_exc()
                outputs = []
                for seq in list(self.engine.scheduler.running) + list(self.engine.scheduler.waiting):
                    self.engine.scheduler.finish(seq, "error")
                    outputs.append(RequestOutput(seq.seq_id, [], True, "error", seq))
            for out in outputs:
                target = self._streams.get(out.seq_id)
                if target:
                    loop, q = target
                    loop.call_soon_threadsafe(q.put_nowait, out)

    # --- asyncio side --------------------------------------------------------------------
    async def generate(
        self,
        seq: Sequence,
        timeout: float | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """Yield this sequence's outputs. Raises RequestTimeout after `timeout` seconds.
        Returns early (silently) if `is_disconnected()` turns true while we wait.
        In both cases, and if the consumer stops iterating, the sequence is aborted
        in the engine so its KV cache blocks are freed."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._streams[seq.seq_id] = (loop, q)
        self._admitting.pop(seq.seq_id, None)
        self._inbox.put(("add", seq))
        deadline = None if timeout is None else loop.time() + timeout
        finished = False
        try:
            while not finished:
                wait = 0.5  # how often we look at the deadline / the client socket
                if deadline is not None:
                    wait = min(wait, deadline - loop.time())
                    if wait <= 0:
                        raise RequestTimeout(f"request exceeded {timeout}s")
                try:
                    out = await asyncio.wait_for(q.get(), wait)
                except asyncio.TimeoutError:
                    if is_disconnected is not None and await is_disconnected():
                        return
                    continue
                finished = out.finished
                yield out
        finally:
            self._streams.pop(seq.seq_id, None)
            if not finished:  # timeout, client went away, or consumer stopped: free its KV cache
                self._inbox.put(("abort", seq.seq_id))


# ----------------------------------------------------------------------------- metrics hook


def attach_metrics(engine: LLMEngine, model_name: str | None = None):
    """HOOK (module 15): if `tinyserve/metrics.py` exists it must define
    `create_metrics(engine) -> obj`, where obj is an EngineObserver with `render() -> str`
    (Prometheus text format). It is registered as an engine observer and served at /metrics."""
    try:
        from . import metrics as metrics_mod  # type: ignore[attr-defined]
    except ImportError:
        return None
    obj = metrics_mod.create_metrics(engine)
    if model_name and hasattr(obj, "model_name"):
        obj.model_name = model_name
    engine.observers.append(obj)
    return obj


# ----------------------------------------------------------------------------- app


def _error(status: int, message: str, type_: str, code: str | None = None) -> JSONResponse:
    """OpenAI-style error body, so client SDKs show a useful message."""
    return JSONResponse({"error": {"message": message, "type": type_, "code": code}}, status_code=status)


def _params_from(body: dict[str, Any], default_max: int) -> SamplingParams:
    return SamplingParams(
        max_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or default_max),
        temperature=1.0 if body.get("temperature") is None else float(body["temperature"]),  # OpenAI default
        top_p=float(body.get("top_p", 1.0)),
        seed=body.get("seed"),
        ignore_eos=bool(body.get("ignore_eos", False)),
    )


class Detokenizer:
    """Incremental detokenization: decode everything so far, emit only the new suffix.
    Holds back text ending in U+FFFD (a partial multi-byte character)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.text = ""

    def push(self, ids: list[int]) -> str:
        self.ids += ids
        full = self.tok.decode(self.ids, skip_special_tokens=True)
        if full.endswith("�"):
            return ""
        delta = full[len(self.text) :]
        self.text = full
        return delta


def create_app(engine: LLMEngine, model_name: str, options: ServerOptions | None = None) -> FastAPI:
    opts = options or ServerOptions()
    aengine = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(_app):
        aengine.start()
        yield
        aengine.stop()

    app = FastAPI(title="tinyserve", lifespan=lifespan)
    tok = engine.tokenizer
    app.state.engine = engine
    app.state.async_engine = aengine
    app.state.metrics = attach_metrics(engine, model_name)
    app.state.options = opts

    @app.middleware("http")
    async def auth(request: Request, call_next):
        # /health and /metrics stay open so probes and Prometheus work; protect them at the
        # network level (NetworkPolicy, private port) instead.
        if opts.api_key and request.url.path.startswith("/v1/"):
            header = request.headers.get("authorization", "")
            given = header[7:] if header.lower().startswith("bearer ") else ""
            # hmac.compare_digest: time taken doesn't depend on how many characters match
            if not hmac.compare_digest(given.encode(), opts.api_key.encode()):
                return _error(401, "invalid or missing API key", "authentication_error", "invalid_api_key")
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ok", **engine.stats()}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "tinyserve"}]}

    @app.get("/metrics")
    async def metrics():
        if app.state.metrics is None:
            raise HTTPException(404, "metrics not enabled (add tinyserve/metrics.py, module 15)")
        return PlainTextResponse(app.state.metrics.render(), media_type="text/plain; version=0.0.4")

    async def _run(request: Request, body: dict, prompt_ids: list[int], chat: bool):
        params = _params_from(body, default_max=opts.default_max_tokens)
        if opts.max_tokens_limit is not None and params.max_tokens > opts.max_tokens_limit:
            raise HTTPException(400, f"max_tokens={params.max_tokens} exceeds this server's limit of {opts.max_tokens_limit}")
        if opts.max_prompt_tokens is not None and len(prompt_ids) > opts.max_prompt_tokens:
            raise HTTPException(400, f"prompt has {len(prompt_ids)} tokens; this server allows {opts.max_prompt_tokens}")
        try:
            engine.scheduler.check_admission(extra_pending=aengine.num_pending())
            seq = engine.new_sequence(
                prompt_ids,
                params,
                priority=int(request.headers.get("x-priority", body.get("priority", 0))),
                tenant=request.headers.get("x-tenant", "default"),
            )
            aengine.reserve(seq.seq_id)
        except AdmissionRejected as e:
            return JSONResponse(
                {"error": {"message": str(e), "type": "server_overloaded"}},
                status_code=429,
                headers={"Retry-After": str(math.ceil(e.retry_after))},
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        rid = ("chatcmpl-" if chat else "cmpl-") + seq.seq_id
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))

        def usage():
            n_out = len(seq.output_token_ids)
            return {"prompt_tokens": len(prompt_ids), "completion_tokens": n_out, "total_tokens": len(prompt_ids) + n_out}

        if body.get("stream"):

            async def sse():
                detok = Detokenizer(tok)
                if chat:
                    first = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                    yield f"data: {json.dumps(first)}\n\n"
                timed_out = False
                try:
                    # aclosing: if we break out early, the generator's `finally` (abort + free KV)
                    # runs now, not whenever the garbage collector gets to it.
                    async with aclosing(aengine.generate(seq, opts.request_timeout, request.is_disconnected)) as stream:
                        async for out in stream:
                            if await request.is_disconnected():
                                break
                            text = detok.push(out.new_token_ids)
                            if chat:
                                choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": out.finish_reason}
                                chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [choice]}
                            else:
                                choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": out.finish_reason}
                                chunk = {"id": rid, "object": "text_completion", "created": created, "model": model_name, "choices": [choice]}
                            yield f"data: {json.dumps(chunk)}\n\n"
                except RequestTimeout:
                    timed_out = True
                if timed_out:  # tell the client why the stream ended early
                    if chat:
                        choice = {"index": 0, "delta": {}, "finish_reason": "timeout"}
                        chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [choice]}
                    else:
                        choice = {"index": 0, "text": "", "logprobs": None, "finish_reason": "timeout"}
                        chunk = {"id": rid, "object": "text_completion", "created": created, "model": model_name, "choices": [choice]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                if usage_wanted:
                    yield f"data: {json.dumps({'id': rid, 'object': obj, 'created': created, 'model': model_name, 'choices': [], 'usage': usage()})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        reason = None
        try:
            async for out in aengine.generate(seq, opts.request_timeout, request.is_disconnected):
                reason = out.finish_reason
        except RequestTimeout:
            return _error(504, f"request timed out after {opts.request_timeout}s", "timeout", "request_timeout")
        text = tok.decode(seq.output_token_ids, skip_special_tokens=True)
        if chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}
        else:
            choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}
        return JSONResponse({"id": rid, "object": obj, "created": created, "model": model_name, "choices": [choice], "usage": usage()})

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], int):
                ids = prompt  # pre-tokenized
            elif len(prompt) == 1:
                ids = tok(prompt[0])["input_ids"]
            else:
                raise HTTPException(400, "batched prompts are not supported; send one request per prompt")
        else:
            ids = tok(prompt)["input_ids"]
        return await _run(request, body, ids, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        text = tok.apply_chat_template(body.get("messages", []), add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return await _run(request, body, ids, chat=True)

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="tinyserve OpenAI-compatible server")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--dtype", default="auto", help="auto | float32 | float16 | bfloat16")
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-num-waiting", type=int, default=0,
                    help="admission control: reject with 429 when this many requests wait (0 = unbounded)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--kv-cache", choices=["paged", "contiguous"], default="paged")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-kv-blocks", default="auto")
    ap.add_argument("--kv-cache-memory-gb", type=float, default=1.0)
    ap.add_argument("--scheduler", default="fcfs")
    ap.add_argument("--enable-prefix-caching", action="store_true")
    # module 09 optimizations
    ap.add_argument("--fuse-projections", action="store_true", help="qkv and gate_up as single GEMMs")
    ap.add_argument("--use-triton-kernels", action="store_true", help="fused RMSNorm and SiLU*mul (Triton on CUDA)")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay decode steps from CUDA graphs (CUDA only)")
    ap.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=None,
        help="size the KV cache so weights + activations + KV use this fraction of device memory "
        "(like vLLM's --gpu-memory-utilization). Overrides --kv-cache-memory-gb. On CPU the "
        "'device memory' is physical RAM; on MPS it is torch.mps.recommended_max_memory().",
    )
    # --- module 19: LoRA
    ap.add_argument("--lora", default=None, help="PEFT LoRA adapter (local dir or HF repo), merged into the weights at load")
    # --- module 18: safety limits
    ap.add_argument("--api-key", default=os.environ.get("TINYSERVE_API_KEY"), help="require Bearer auth on /v1/* (or env TINYSERVE_API_KEY)")
    ap.add_argument("--max-prompt-tokens", type=int, default=None)
    ap.add_argument("--max-tokens-limit", type=int, default=None, help="reject requests with a larger max_tokens")
    ap.add_argument("--request-timeout", type=float, default=None, help="seconds; abort and free KV after this")
    return ap


def server_options_from_args(a: argparse.Namespace) -> ServerOptions:
    return ServerOptions(
        api_key=a.api_key or None,
        max_prompt_tokens=a.max_prompt_tokens,
        max_tokens_limit=a.max_tokens_limit,
        request_timeout=a.request_timeout,
    )


def device_memory_bytes(device: torch.device) -> int:
    """Total memory we consider 'ours' on this device."""
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[1]
    if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        return int(torch.mps.recommended_max_memory())
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")  # CPU: physical RAM


def kv_budget_gb(model, cfg: EngineConfig, fraction: float) -> float:
    """KV cache size for --gpu-memory-fraction, vLLM style:

        kv = fraction * total_memory - weights - activation_reserve

    The activation reserve is a rough upper bound for one step with
    max_num_batched_tokens tokens (MLP intermediate + attention scratch + logits).
    vLLM measures this with a profiling run instead; estimating it is good enough here."""
    if not 0 < fraction <= 1:
        raise SystemExit("--gpu-memory-fraction must be in (0, 1]")
    mc = model.cfg
    elt = next(model.parameters()).element_size()
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    t = cfg.max_num_batched_tokens
    activations = t * (3 * mc.intermediate_size + 8 * mc.hidden_size) * elt + cfg.max_num_seqs * mc.vocab_size * 4
    total = device_memory_bytes(model.device)
    budget = fraction * total - weights - activations
    if model.device.type == "cuda":
        free = torch.cuda.mem_get_info(model.device)[0]
        if budget > free:
            print(f"tinyserve: only {free/1e9:.2f} GB free on the GPU (another process?); shrinking the KV cache", flush=True)
            budget = free - activations
    if budget <= 0:
        raise SystemExit(
            f"--gpu-memory-fraction {fraction}: {fraction*total/1e9:.2f} GB is not enough for "
            f"{weights/1e9:.2f} GB weights + ~{activations/1e9:.2f} GB activations"
        )
    return budget / 1e9


def engine_config_from_args(a: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        model=a.model,
        device=a.device,
        dtype=a.dtype,
        max_num_seqs=a.max_num_seqs,
        max_num_waiting=a.max_num_waiting,
        max_num_batched_tokens=a.max_num_batched_tokens,
        max_model_len=a.max_model_len,
        kv_cache=a.kv_cache,
        block_size=a.block_size,
        num_kv_blocks=a.num_kv_blocks if a.num_kv_blocks == "auto" else int(a.num_kv_blocks),
        kv_cache_memory_gb=a.kv_cache_memory_gb,
        enable_prefix_caching=a.enable_prefix_caching,
        scheduler=a.scheduler,
        fuse_projections=a.fuse_projections,
        use_triton_kernels=a.use_triton_kernels,
        cuda_graphs=a.cuda_graphs,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    from transformers import AutoTokenizer

    from .loader import load_model

    cfg = engine_config_from_args(args)
    # Load the model here (not inside LLMEngine) so we can merge a LoRA adapter and size the
    # KV cache from the memory that is actually left after the weights.
    model, _, path = load_model(args.model, args.device, args.dtype, lora=args.lora)
    if args.gpu_memory_fraction is not None:
        cfg.kv_cache_memory_gb = kv_budget_gb(model, cfg, args.gpu_memory_fraction)
    engine = LLMEngine(cfg, model=model, tokenizer=AutoTokenizer.from_pretrained(path))
    s = engine.stats()
    print(
        f"tinyserve: {args.model} on {engine.device} ({engine.model.dtype}) | kv={args.kv_cache} "
        f"{s['kv_cache_bytes']/1e6:.0f} MB | max_num_seqs={args.max_num_seqs} "
        f"max_num_batched_tokens={args.max_num_batched_tokens} scheduler={args.scheduler}",
        flush=True,
    )
    import uvicorn

    if args.api_key:
        print("tinyserve: API key required on /v1/*", flush=True)
    app = create_app(engine, args.served_model_name or args.model, server_options_from_args(args))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
