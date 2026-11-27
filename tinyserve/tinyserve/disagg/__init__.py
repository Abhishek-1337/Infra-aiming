"""Disaggregated prefill/decode (module 12).

Three processes instead of one:

    client ──► proxy.py (:8000, OpenAI-compatible)
                 │ 1. POST /prefill  {prompt_token_ids}      ──► prefill_worker.py (:8001)
                 │    ◄── first token + the prompt's KV cache (safetensors bytes)
                 │ 2. stream the first token to the client right away (this is TTFT)
                 │ 3. POST /decode   <KV bytes + metadata>    ──► decode_worker.py (:8002)
                 │    ◄── remaining tokens, streamed (NDJSON)
                 ▼
               client sees one normal OpenAI stream

Why: prefill is compute-bound and bursty, decode is memory-bandwidth-bound and steady.
On one engine they interfere (a long prompt stalls everyone's next token). Split them and
each pool can be sized and tuned on its own. The price: the KV cache has to cross the
network, `2 x layers x kv_heads x head_dim x bytes` per prompt token.

Run (three terminals, or see the module 12 lab):

    python -m tinyserve.disagg.prefill_worker --port 8001
    python -m tinyserve.disagg.decode_worker  --port 8002
    python -m tinyserve.disagg.proxy --port 8000 --prefill http://127.0.0.1:8001 --decode http://127.0.0.1:8002
"""
