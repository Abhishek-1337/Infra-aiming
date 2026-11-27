# Measured results

Hardware: Apple M4 (10-core CPU), 16 GB, macOS. Model: `HuggingFaceTB/SmolLM2-135M-Instruct`.
CPU runs use float32, MPS runs use float16. Prompts are about 128 words, outputs are 64 tokens with `ignore_eos`, unless noted otherwise.
Numbers vary run to run by roughly 10%. Re-measure on your own machine.

## Correctness

`pytest -q`: 18 passed. Greedy output equals HF `generate` token for token for contiguous, paged,
paged + prefix caching, chunked prefill (budget 7), one-at-a-time, block size 1, and under forced
preemption (12 blocks × 4 tokens), with and without prefix caching.

## Stages (module 07), CPU

| Stage | Result |
|---|---|
| s0 naive, 256 tokens | 13.17 s total; per-token time grows from ~20 ms to 89 ms |
| s1 KV cache, 256 tokens | 11.7 ms/token, flat → ~3.0 s total (4.4× faster) |
| s2 static batch, 64 tokens | batch 1: 90 tok/s · batch 8: 355 tok/s total (44 per sequence) |
| static vs continuous, 32 requests, output 8–256 tokens, 8 seats | static 121 useful tok/s · continuous 239 useful tok/s (**1.98×**) |

## Server under load, CPU, default flags (paged, 1 GB KV)

| Concurrency | Output tok/s | Req/s | TTFT p50 / p95 | ITL p50 / p95 |
|---|---|---|---|---|
| 1 | 73.9 | 1.16 | 49 / 53 ms | 12.8 / 13.8 ms |
| 4 | 144.7 | 2.26 | 150 / 175 ms | 24.5 / 29.9 ms |
| 16 | 307.9 | 4.81 | 324 / 513 ms | 40.8 / 112.7 ms |

## Memory experiments (module 08), CPU, concurrency 16

Same KV memory (377 MB = 8,192 token slots) in both rows:

| KV design | Output tok/s | TTFT p50 | Note |
|---|---|---|---|
| contiguous, 4 seats × 2,048 tokens | 148 | 5,153 ms | 12 of 16 clients queue |
| paged, 512 blocks × 16 | 326 | 307 ms | all 16 run (they use ~200 tokens each) |
| paged, **40 blocks** (640 slots) | 135 | 5,558 ms | 30 preemptions |

## Chunked prefill, CPU, 512-word prompts, concurrency 8

| `--max-num-batched-tokens` | TTFT p50 / p95 | ITL p50 / p95 | Output tok/s |
|---|---|---|---|
| 512 | 1,164 / 2,059 ms | 49 / **394** ms | 86.5 |
| 32 | 3,842 / 4,526 ms | 51 / **52** ms | 72.8 |

Small chunks protect running streams (no 400 ms stalls when a long prompt arrives) at the cost of TTFT.

## Prefix caching, CPU, 600-word shared prefix + 32 unique words, concurrency 4, 16 output tokens

| | TTFT p50 | Req/s |
|---|---|---|
| off | 813 ms | 2.10 |
| `--enable-prefix-caching` | 103 ms | 5.93 |

## Apple GPU (MPS, float16)

| Concurrency | Output tok/s | ITL p50 |
|---|---|---|
| 1 | 76.9 | 11.8 ms |
| 16 | 396.5 | 31.6 ms |

At batch 1 the GPU is no faster than the CPU. The weights are 270 MB, which at roughly 100 GB/s should take ~3 ms per
token, but we take ~12 ms: per-layer Python and kernel-launch overhead dominates. Module 09 works on this gap.

## Module 09: where a decode step's time goes (M4, batch 1, 128-token prompts)

Measured with `python -m tinyserve.profiling` while other jobs were running on the machine (±15%).

| | CPU fp32 | MPS fp16 |
|---|---|---|
| Decode step (median) | 12.3–14.0 ms | 12–22 ms (35–50 ms under heavy load) |
| Share in `forward` | 99% | ~80% |
| `prepare` (Python + host→device metadata) | 0.06 ms | 3–10 ms |
| Weights read per step / floor at 120 GB/s | 538 MB / 4.5 ms | 269 MB / 2.2 ms |
| Matmuls per step (`--mode torch`) | 211 → 121 with `--fuse-projections` | same |
| `--fuse-projections` | ~2% faster | noisy; no reliable gain |

Triton kernels (`TRITON_INTERPRET=1`, Triton 3.9, Linux arm64 container, CPU): max abs error vs the PyTorch
reference: RMSNorm fp32 9.5e-7, fp16 7.8e-3; SiLU×mul 4.8e-7 (plain and packed). No GPU timings: CUDA
graphs and Triton speed need an NVIDIA GPU. See the module 09 lesson for expected effects.

## Module 11: tensor parallelism (`tp.py`, gloo on CPU)

Apple M4 (10 cores), SmolLM2-135M float32, 64 output tokens per sequence, `ignore_eos`. Same total threads (9 vs 3x3).

| Run | Sequences | Output tok/s | all_reduce share of wall time | all-reduces / rank |
|---|---|---|---|---|
| `python -m tinyserve.tp --device cpu --threads 9 --batch 4` | 16 | 506 | 0% | 0 |
| `torchrun --nproc-per-node 3 -m tinyserve.tp --device cpu --threads 3 --batch 4` | 16 | 319 | 47% | 3,840 (154 MB) |
| same, one prompt, TP=1 | 1 | 41 | 0% | 0 |
| same, one prompt, TP=3 | 1 | 21 | 57% | 3,840 (9 MB), ~0.44 ms each |

TP is slower here: three processes share one DRAM (no extra memory bandwidth), and gloo all-reduces are
latency-bound (~0.44 ms for 2.3 KB). Output is identical to TP=1 / Hugging Face (`tests/test_tp.py`).

## Module 12: disaggregated prefill/decode (`disagg/`)

KV per prompt token measured by the proxy: 46,081 bytes (formula: 2 x 30 x 3 x 64 x 4 = 46,080).
Mixed load = 8 chat users (64-token prompts, 96-token answers) + 2 users with 1,500-token prompts, all on one CPU.
Four setups run back to back; the machine was also busy with other work (load average 4-7), so only
multi-x differences are meaningful.

| Setup | Chat alone tok/s | Chat (mixed) tok/s | Chat ITL p95 / p99 (mixed) | Long TTFT p50 |
|---|---|---|---|---|
| colocated, `--max-num-batched-tokens 2048` | 153 | 52 | 145 / 4,020 ms | 4.4 s |
| colocated, `--max-num-batched-tokens 128` | 273 | 64 | 427 / 465 ms | 6.1 s |
| disaggregated, 5 + 5 threads | 166 | 77 | 308 / 422 ms | 2.5 s |
| disaggregated, proxy `--emulate-gbps 1 --emulate-latency-ms 1` | 185 | 73 | 266 / 363 ms | 1.9 s |

KV handoff (send KV until the first decode token arrives): mean 157 ms on localhost (import ~7 ms), 254 ms with 1 Gb/s emulated.
