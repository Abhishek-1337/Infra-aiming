# tinyserve

A small, readable LLM inference engine, the running project of the AI Infra Field Guide
(modules 07 onward). It loads real Llama-family weights and serves concurrent streaming
requests over an OpenAI-compatible API, using the same core ideas as vLLM:

- own Llama forward pass (RMSNorm, RoPE incl. Llama-3 scaling, GQA, SwiGLU): `model.py`
- iteration-level scheduler with **continuous batching** and a per-step token budget (**chunked prefill**): `scheduler.py`
- **contiguous** (reserve `max_model_len` per request) or **paged** KV cache: `kv_cache.py`
- PagedAttention-style **block manager** with ref counts, **preemption** (recompute) and **prefix caching**: `block_manager.py`
- FastAPI **streaming server** (SSE), engine in a background thread: `server.py`
- a **load generator** that works against any OpenAI-compatible server: `bench.py`

Clarity beats speed everywhere. Attention gathers each sequence's K/V into a padded tensor and
calls PyTorch SDPA, and the scheduler is plain Python. Measuring how far that is from vLLM is part of the lesson.

## Quick start

```bash
cd tinyserve
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"

# learning stages (module 07)
python -m tinyserve.stages.s0_naive --max-tokens 256      # recompute everything per token
python -m tinyserve.stages.s1_kvcache --max-tokens 256    # one sequence + KV cache
python -m tinyserve.stages.s2_static_batch --batch 8      # padded static batching

# the engine + server
python -m tinyserve.server --model HuggingFaceTB/SmolLM2-135M-Instruct --port 8000
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"x","messages":[{"role":"user","content":"What is a GPU?"}],"max_tokens":60,"stream":true}'

# load test (works against vLLM / Ollama / llama-server too)
python -m tinyserve.bench --base-url http://localhost:8000/v1 --num-prompts 96 --concurrency 16 \
  --input-len 128 --output-len 64

# correctness: greedy output == Hugging Face generate, in every mode
pytest -q
```

Any Llama-architecture model works: SmolLM2 (135M/360M/1.7B), Llama 3.2 1B/3B, Qwen2.5 0.5B–7B, Mistral 7B.
Device is picked automatically (cuda > mps > cpu); on a T4 the dtype defaults to float16.

## Server flags

| Flag | Default | Meaning |
|---|---|---|
| `--kv-cache paged\|contiguous` | paged | contiguous reserves `max_model_len` slots per running request |
| `--max-num-seqs` | 16 | max running sequences |
| `--max-num-batched-tokens` | 512 | token budget per step; long prompts are split into chunks |
| `--max-model-len` | 2048 | max prompt + output tokens |
| `--block-size` | 16 | tokens per KV block (paged) |
| `--num-kv-blocks` | auto | number of blocks, or `auto` = `--kv-cache-memory-gb` worth (default 1 GB) |
| `--enable-prefix-caching` | off | reuse KV blocks of identical prompt prefixes |
| `--scheduler` | fcfs | policy name (`register_policy` adds more, module 10) |

Memory, LoRA and safety flags (all off by default):

| Flag | What it does | Module |
|---|---|---|
| `--gpu-memory-fraction 0.9` | size the KV cache so weights + activations + KV use this share of device memory (CPU: physical RAM; MPS: `torch.mps.recommended_max_memory()`). Overrides `--kv-cache-memory-gb` | 14 |
| `--lora DIR_OR_REPO` | merge a PEFT LoRA adapter into the weights at load (`lora.py`) | 19 |
| `--api-key KEY` (or env `TINYSERVE_API_KEY`) | require `Authorization: Bearer KEY` on `/v1/*`; `/health` and `/metrics` stay open | 18 |
| `--max-prompt-tokens N` | reject longer prompts (400) | 18 |
| `--max-tokens-limit N` | reject requests asking for more than N output tokens (400) | 18 |
| `--request-timeout S` | abort after S seconds and free the KV cache (504, or `finish_reason: "timeout"` when streaming) | 18 |

Client disconnects always abort the request and free its KV cache.

`/health` returns running/waiting counts, KV usage and the preemption count. `/metrics` serves
Prometheus metrics named like vLLM's (`tinyserve:num_requests_waiting`, `tinyserve:time_to_first_token_seconds`, ...),
see `metrics.py`.

## Extension points (for later modules)

- **Scheduling policies (module 10):** subclass `scheduler.Policy` (`pick_next`, `pick_victim`, `on_scheduled`)
  and `register_policy("priority", PriorityPolicy)`. Requests carry `priority` (header `X-Priority` or body
  `priority`) and `tenant` (header `X-Tenant`).
- **Metrics (module 15):** `tinyserve/metrics.py` (implemented) defines `create_metrics(engine)` returning an
  `engine.EngineObserver` that also has `render() -> str`. `server.attach_metrics` registers it and serves
  `/metrics`. Hooks: `on_request_added`, `on_first_token`, `on_token`, `on_request_finished`, `on_preempted`,
  `on_step(engine, scheduler_output, seconds)`.
- **Tensor parallelism (module 11):** `tp.py` swaps the attention/MLP `nn.Linear`s for column/row-parallel
  versions (2 all-reduces per layer) and shrinks each rank's KV cache to its own heads. The TP size must divide
  the head counts (SmolLM2-135M: tp=3; Qwen2.5-0.5B: tp=2).
  ```bash
  torchrun --nproc-per-node 3 -m tinyserve.tp --device cpu --threads 3 --batch 4   # gloo on CPU
  torchrun --nproc-per-node 2 -m tinyserve.tp --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16  # nccl on 2 GPUs
  ```
- **Disaggregation (module 12):** `engine.export_kv(seq)` / `engine.import_kv(seq, k, v)` move a sequence's KV
  between engines. `disagg/` has a prefill worker, a decode worker and an OpenAI-compatible proxy:
  ```bash
  python -m tinyserve.disagg.prefill_worker --port 8101
  python -m tinyserve.disagg.decode_worker  --port 8102
  python -m tinyserve.disagg.proxy --port 8100 --prefill http://127.0.0.1:8101 --decode http://127.0.0.1:8102 \
      [--emulate-gbps 1 --emulate-latency-ms 1]
  curl localhost:8100/stats   # KV bytes per token, prefill / handoff / import times
  ```
- **Programmatic use:**
  ```python
  from tinyserve.engine import LLMEngine, EngineConfig
  from tinyserve.sampling import SamplingParams
  e = LLMEngine(EngineConfig(kv_cache="paged", enable_prefix_caching=True))
  outs = e.generate([e.tokenizer("Hello")["input_ids"]], SamplingParams(max_tokens=20))
  ```

See `RESULTS.md` for measured numbers.

## Module 09: profiling, kernels, CUDA graphs

```bash
python -m tinyserve.profiling --batch 1 --mode timing --bandwidth-gbs 120      # step breakdown + roofline floor
python -m tinyserve.profiling --batch 1 --mode torch --trace decode.json       # op table + Perfetto trace
nsys profile -t cuda,nvtx,osrt -o decode python -m tinyserve.profiling --mode nvtx   # CUDA
python -m tinyserve.server --fuse-projections --use-triton-kernels --cuda-graphs     # opt-in optimizations
cd tinyserve/kernels/cuda && make run ARCH=sm_75                                     # CUDA C examples
```

- `tinyserve/profiling.py`: `prof_range` (no-op unless profiling) around `schedule` / `prepare` / `forward` / `sample`.
- `tinyserve/kernels/`: PyTorch reference ops, Triton fused RMSNorm and SiLU×mul (used on CUDA when
  `--use-triton-kernels`), `fuse_projections` (qkv and gate_up as single GEMMs), `cuda/` examples.
- `tinyserve/cudagraph.py`: `DecodeGraphRunner`: static buffers, context-length buckets, decode-only capture.
