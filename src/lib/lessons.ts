// Generated once from the old module files; edit freely.
import type { Lesson } from "./curriculum.ts";

export const lessonList: Omit<Lesson, "id" | "num">[] = [
  {
    "module": "orientation",
    "slug": "the-stack",
    "title": "The AI infra stack in one picture",
    "minutes": 15,
    "kind": "concept",
    "summary": "What AI infrastructure is, the layers from silicon to API, and how these lessons work.",
    "requires": []
  },
  {
    "module": "orientation",
    "slug": "setup",
    "title": "Set up your learning environment (GPU optional)",
    "minutes": 40,
    "kind": "lab",
    "summary": "What you need, the no-GPU options, and a 30-minute setup that runs your first model.",
    "requires": []
  },
  {
    "module": "orientation",
    "slug": "review",
    "title": "Review: your baseline and the roadmap",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "orientation/setup"
    ]
  },
  {
    "module": "linux-containers-drivers",
    "slug": "gpu-software-stack",
    "title": "The GPU software stack and nvidia-smi",
    "minutes": 25,
    "kind": "concept",
    "summary": "Driver, CUDA runtime, toolkit and framework: which layer breaks, the one compatibility rule, and reading nvidia-smi.",
    "requires": []
  },
  {
    "module": "linux-containers-drivers",
    "slug": "containers-envs-weights",
    "title": "GPUs in containers, Python envs and model weights",
    "minutes": 90,
    "kind": "lab",
    "summary": "How a GPU reaches a container, environments that don't hurt, where weights live; inspect a GPU box and break Docker on purpose.",
    "requires": [
      "linux-containers-drivers/gpu-software-stack"
    ]
  },
  {
    "module": "linux-containers-drivers",
    "slug": "debugging-cuda",
    "title": "Debugging \"CUDA not available\"",
    "minutes": 20,
    "kind": "concept",
    "summary": "A checklist for the most common GPU failure, plus a version-compatibility exercise.",
    "requires": [
      "linux-containers-drivers/containers-envs-weights"
    ]
  },
  {
    "module": "linux-containers-drivers",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "linux-containers-drivers/debugging-cuda"
    ]
  },
  {
    "module": "gpu-fundamentals",
    "slug": "gpu-anatomy",
    "title": "A GPU in one picture, and the spec sheet",
    "minutes": 25,
    "kind": "concept",
    "summary": "SMs, tensor cores and HBM, and the three spec-sheet numbers that predict performance.",
    "requires": []
  },
  {
    "module": "gpu-fundamentals",
    "slug": "roofline",
    "title": "The roofline: memory-bound or compute-bound?",
    "minutes": 20,
    "kind": "concept",
    "summary": "Arithmetic intensity, and why LLM decode is bandwidth-bound while prefill is compute-bound.",
    "requires": [
      "gpu-fundamentals/gpu-anatomy"
    ]
  },
  {
    "module": "gpu-fundamentals",
    "slug": "number-formats",
    "title": "Number formats: FP32 to INT4",
    "minutes": 20,
    "kind": "concept",
    "summary": "FP32, BF16, FP16, FP8 and INT4: range, precision and what they cost you.",
    "requires": [
      "gpu-fundamentals/gpu-anatomy"
    ]
  },
  {
    "module": "gpu-fundamentals",
    "slug": "measure-your-gpu",
    "title": "Measure your GPU: TFLOPs and bandwidth",
    "minutes": 60,
    "kind": "lab",
    "summary": "Benchmark matmul throughput and memory bandwidth, then predict decode speed from them.",
    "requires": [
      "gpu-fundamentals/roofline"
    ]
  },
  {
    "module": "gpu-fundamentals",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "gpu-fundamentals/measure-your-gpu"
    ]
  },
  {
    "module": "how-llm-inference-works",
    "slug": "tokens-and-forward-pass",
    "title": "Tokens and one forward pass",
    "minutes": 20,
    "kind": "concept",
    "summary": "The whole pipeline in 30 seconds, tokens as the unit of everything, and what one forward pass does.",
    "requires": []
  },
  {
    "module": "how-llm-inference-works",
    "slug": "prefill-decode-kv-cache",
    "title": "Prefill, decode and the KV cache",
    "minutes": 25,
    "kind": "concept",
    "summary": "Why the two phases have different bottlenecks, and how big the KV cache gets.",
    "requires": [
      "how-llm-inference-works/tokens-and-forward-pass"
    ]
  },
  {
    "module": "how-llm-inference-works",
    "slug": "decode-speed",
    "title": "Putting numbers on decode speed",
    "minutes": 25,
    "kind": "concept",
    "summary": "Estimate tokens/second from first principles, plus a short note on sampling.",
    "requires": [
      "how-llm-inference-works/prefill-decode-kv-cache"
    ]
  },
  {
    "module": "how-llm-inference-works",
    "slug": "inference-metrics",
    "title": "Inference metrics: TTFT, ITL, throughput",
    "minutes": 75,
    "kind": "lab",
    "summary": "The metrics every later lesson uses; count tokens and measure prefill vs decode yourself.",
    "requires": [
      "how-llm-inference-works/prefill-decode-kv-cache"
    ]
  },
  {
    "module": "how-llm-inference-works",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "how-llm-inference-works/inference-metrics"
    ]
  },
  {
    "module": "first-self-hosted-llm",
    "slug": "serving-tools-and-model-files",
    "title": "Serving tools and what's inside a model",
    "minutes": 25,
    "kind": "concept",
    "summary": "The ladder from Ollama to vLLM, and the files a Hugging Face model ships with.",
    "requires": [
      "how-llm-inference-works/tokens-and-forward-pass"
    ]
  },
  {
    "module": "first-self-hosted-llm",
    "slug": "will-it-fit",
    "title": "Will it fit? VRAM math and vLLM flags",
    "minutes": 20,
    "kind": "concept",
    "summary": "Do the memory math before you rent a GPU, and the vLLM flags that control it.",
    "requires": [
      "first-self-hosted-llm/serving-tools-and-model-files",
      "how-llm-inference-works/prefill-decode-kv-cache"
    ]
  },
  {
    "module": "first-self-hosted-llm",
    "slug": "local-ollama-llamacpp",
    "title": "Run a model locally with an OpenAI-compatible API",
    "minutes": 40,
    "kind": "lab",
    "summary": "Ollama and llama.cpp on your laptop, called from any OpenAI client. No GPU needed.",
    "requires": [
      "first-self-hosted-llm/serving-tools-and-model-files"
    ]
  },
  {
    "module": "first-self-hosted-llm",
    "slug": "vllm-on-cloud-gpu",
    "title": "Serve a 7B model with vLLM on a cloud GPU",
    "minutes": 90,
    "kind": "lab",
    "summary": "Rent a GPU, run vLLM, call it, and measure tokens/s under concurrency.",
    "requires": [
      "first-self-hosted-llm/will-it-fit"
    ]
  },
  {
    "module": "first-self-hosted-llm",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "first-self-hosted-llm/vllm-on-cloud-gpu"
    ]
  },
  {
    "module": "quantization",
    "slug": "how-quantization-works",
    "title": "How quantization works",
    "minutes": 20,
    "kind": "concept",
    "summary": "Why quantize, how scales map floats to fewer bits, and what gets quantized.",
    "requires": [
      "gpu-fundamentals/number-formats"
    ]
  },
  {
    "module": "quantization",
    "slug": "formats-and-quality",
    "title": "Formats and measuring quality",
    "minutes": 25,
    "kind": "concept",
    "summary": "GGUF, AWQ, GPTQ and FP8; which runtime wants which; and how to measure quality loss.",
    "requires": [
      "quantization/how-quantization-works"
    ]
  },
  {
    "module": "quantization",
    "slug": "gguf-ladder",
    "title": "Lab: the GGUF quantization ladder",
    "minutes": 60,
    "kind": "lab",
    "summary": "Size, speed and perplexity across GGUF levels on your laptop.",
    "requires": [
      "quantization/formats-and-quality",
      "first-self-hosted-llm/local-ollama-llamacpp"
    ]
  },
  {
    "module": "quantization",
    "slug": "vllm-fp8-awq",
    "title": "Lab: BF16 vs FP8 vs AWQ in vLLM",
    "minutes": 90,
    "kind": "lab",
    "summary": "Compare precisions on a real GPU server under load.",
    "requires": [
      "quantization/formats-and-quality",
      "first-self-hosted-llm/vllm-on-cloud-gpu"
    ]
  },
  {
    "module": "quantization",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "quantization/vllm-fp8-awq"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "serving-metrics",
    "title": "Why naive servers waste GPUs, and what to measure",
    "minutes": 20,
    "kind": "concept",
    "summary": "The idle-GPU problem and the latency/throughput metrics that matter for serving.",
    "requires": [
      "how-llm-inference-works/inference-metrics"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "batching-and-paging",
    "title": "Continuous batching and PagedAttention",
    "minutes": 20,
    "kind": "concept",
    "summary": "How modern engines keep the GPU busy, and why memory is the real batch limit.",
    "requires": [
      "serving-performance/serving-metrics"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "caching-and-speculation",
    "title": "Prefix caching, chunked prefill, speculative decoding",
    "minutes": 25,
    "kind": "concept",
    "summary": "Three techniques that cut latency or wasted compute, and when each pays off.",
    "requires": [
      "serving-performance/batching-and-paging"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "engines-and-benchmarking",
    "title": "Choosing an engine and benchmarking it properly",
    "minutes": 75,
    "kind": "lab",
    "summary": "vLLM, SGLang, TensorRT-LLM and friends; benchmark one and find the knee of the curve.",
    "requires": [
      "serving-performance/batching-and-paging"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "tuning-knobs",
    "title": "Lab: turn the serving knobs",
    "minutes": 90,
    "kind": "lab",
    "summary": "Prefix caching, max-num-seqs and speculative decoding, measured.",
    "requires": [
      "serving-performance/engines-and-benchmarking",
      "serving-performance/caching-and-speculation"
    ]
  },
  {
    "module": "serving-performance",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "serving-performance/tuning-knobs"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "naive-loop-and-kv",
    "title": "Start tinyserve: the naive loop and a KV cache",
    "minutes": 45,
    "kind": "build",
    "summary": "Set up the repo, write the slowest possible generate loop, then add a KV cache.",
    "requires": [
      "how-llm-inference-works/prefill-decode-kv-cache"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "forward-pass",
    "title": "Write the forward pass yourself",
    "minutes": 60,
    "kind": "build",
    "summary": "RMSNorm, RoPE, GQA and SwiGLU: a decoder that loads real weights.",
    "requires": [
      "build-engine-core/naive-loop-and-kv"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "batching",
    "title": "Static batching, then continuous batching",
    "minutes": 60,
    "kind": "build",
    "summary": "Packed batches, a K/V slot pool and an iteration-level scheduler.",
    "requires": [
      "build-engine-core/forward-pass"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "serve-it",
    "title": "Serve it: a streaming OpenAI-compatible server",
    "minutes": 20,
    "kind": "build",
    "summary": "Put the engine behind an async streaming API.",
    "requires": [
      "build-engine-core/batching"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "lab-stages",
    "title": "Lab: stages 0–2, naive to static batching",
    "minutes": 90,
    "kind": "lab",
    "summary": "Implement and benchmark the first three engine stages.",
    "requires": [
      "build-engine-core/batching"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "lab-engine",
    "title": "Lab: the full engine and its benchmark",
    "minutes": 210,
    "kind": "lab",
    "summary": "Continuous batching plus streaming server, measured under concurrency.",
    "requires": [
      "build-engine-core/lab-stages",
      "build-engine-core/serve-it"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "break-it",
    "title": "Break it on purpose",
    "minutes": 30,
    "kind": "concept",
    "summary": "Experiments that expose where your engine's limits come from.",
    "requires": [
      "build-engine-core/lab-engine"
    ]
  },
  {
    "module": "build-engine-core",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "build-engine-core/break-it"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "paged-kv",
    "title": "Paged KV: memory as blocks",
    "minutes": 20,
    "kind": "concept",
    "summary": "The fragmentation problem in the contiguous cache, and the paging idea that fixes it.",
    "requires": [
      "build-engine-core/lab-engine"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "block-manager",
    "title": "The block manager",
    "minutes": 30,
    "kind": "build",
    "summary": "Block tables, allocation, freeing and ref counts.",
    "requires": [
      "build-engine-memory/paged-kv"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "preemption-chunking-prefix",
    "title": "Preemption, chunked prefill, prefix caching",
    "minutes": 30,
    "kind": "build",
    "summary": "What to do when memory runs out, protecting active users, and reusing shared prompts.",
    "requires": [
      "build-engine-memory/block-manager"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "lab-paged",
    "title": "Lab: implement the paged KV cache",
    "minutes": 210,
    "kind": "lab",
    "summary": "Build the block manager, preemption and prefix caching into tinyserve.",
    "requires": [
      "build-engine-memory/preemption-chunking-prefix"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "lab-experiments",
    "title": "Lab: memory pressure, chunk sizes, shared prefixes",
    "minutes": 75,
    "kind": "lab",
    "summary": "Stress the engine and watch each mechanism earn its keep.",
    "requires": [
      "build-engine-memory/lab-paged"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "race-vllm",
    "title": "Race it against vLLM",
    "minutes": 60,
    "kind": "lab",
    "summary": "Same GPU, same benchmark: measure and explain the gap.",
    "requires": [
      "build-engine-memory/lab-experiments"
    ]
  },
  {
    "module": "build-engine-memory",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "build-engine-memory/race-vllm"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "execution-model",
    "title": "The GPU execution model and memory hierarchy",
    "minutes": 25,
    "kind": "concept",
    "summary": "Threads, warps, blocks and the memory levels that decide speed.",
    "requires": [
      "gpu-fundamentals/roofline"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "first-kernels",
    "title": "First CUDA kernels: coalescing and tiling",
    "minutes": 90,
    "kind": "lab",
    "summary": "Write a kernel, see 10× from coalescing, tile with shared memory, race cuBLAS.",
    "requires": [
      "gpu-programming-profiling/execution-model"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "fusion-and-triton",
    "title": "Kernel fusion and Triton",
    "minutes": 75,
    "kind": "lab",
    "summary": "The cheapest speedup for memory-bound ops, written in Python with Triton.",
    "requires": [
      "gpu-programming-profiling/first-kernels"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "profiling",
    "title": "Launch overhead and profiling",
    "minutes": 75,
    "kind": "lab",
    "summary": "Why small-batch decode is slow, and how to read a profiler timeline.",
    "requires": [
      "gpu-programming-profiling/execution-model",
      "build-engine-core/lab-engine"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "cuda-graphs",
    "title": "CUDA graphs for decode",
    "minutes": 75,
    "kind": "lab",
    "summary": "Capture the whole decode step and replay it; prove the speedup.",
    "requires": [
      "gpu-programming-profiling/profiling"
    ]
  },
  {
    "module": "gpu-programming-profiling",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "gpu-programming-profiling/cuda-graphs"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "in-engine-scheduling",
    "title": "Scheduling inside the engine",
    "minutes": 30,
    "kind": "concept",
    "summary": "FCFS, priorities and starvation, fair share across tenants, victim choice, SLO-aware ideas.",
    "requires": [
      "serving-performance/batching-and-paging"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "lab-fairness-priority",
    "title": "Lab: fairness, priority and starvation",
    "minutes": 70,
    "kind": "lab",
    "summary": "One flooding tenant vs fair share; priority with and without aging.",
    "requires": [
      "scheduling-load-balancing/in-engine-scheduling",
      "build-engine-core/lab-engine"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "backpressure",
    "title": "Backpressure and admission control",
    "minutes": 45,
    "kind": "lab",
    "summary": "Saying no on purpose, and measuring an unbounded queue vs admission control.",
    "requires": [
      "scheduling-load-balancing/in-engine-scheduling"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "load-balancing",
    "title": "Load balancing across replicas",
    "minutes": 30,
    "kind": "concept",
    "summary": "L4 vs L7, why round robin fails for LLMs, and prefix-aware routing.",
    "requires": [
      "serving-performance/caching-and-speculation"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "build-router",
    "title": "Build an LLM-aware router",
    "minutes": 90,
    "kind": "lab",
    "summary": "Round robin vs least outstanding vs prefix affinity, across three replicas.",
    "requires": [
      "scheduling-load-balancing/load-balancing"
    ]
  },
  {
    "module": "scheduling-load-balancing",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "scheduling-load-balancing/build-router"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "ways-to-split",
    "title": "The four ways to split a model",
    "minutes": 20,
    "kind": "concept",
    "summary": "Tensor, pipeline, data and expert parallelism, each in one picture.",
    "requires": [
      "gpu-fundamentals/gpu-anatomy"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "interconnects-nccl",
    "title": "Interconnects and NCCL",
    "minutes": 20,
    "kind": "concept",
    "summary": "NVLink vs PCIe, the library doing the talking, and planning before you rent.",
    "requires": [
      "multi-gpu/ways-to-split"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "serving-70b",
    "title": "How 70B+ models get served",
    "minutes": 25,
    "kind": "concept",
    "summary": "Real deployment shapes, with a model of one tensor-parallel decode step.",
    "requires": [
      "multi-gpu/interconnects-nccl"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "lab-topology-tp",
    "title": "Lab: measure the interconnect, serve with TP",
    "minutes": 105,
    "kind": "lab",
    "summary": "nvidia-smi topo, all-reduce benchmarks, then vLLM tensor parallel vs replicas.",
    "requires": [
      "multi-gpu/serving-70b"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "tp-tinyserve",
    "title": "Build tensor-parallel tinyserve",
    "minutes": 90,
    "kind": "lab",
    "summary": "Split tinyserve's layers across processes and measure the all-reduce share.",
    "requires": [
      "multi-gpu/serving-70b",
      "build-engine-core/lab-engine"
    ]
  },
  {
    "module": "multi-gpu",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "multi-gpu/tp-tinyserve"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "network-stack",
    "title": "The network stack for AI clusters",
    "minutes": 25,
    "kind": "concept",
    "summary": "TCP vs RDMA, InfiniBand vs RoCE, rails and fat trees.",
    "requires": [
      "multi-gpu/interconnects-nccl"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "nccl-multi-node",
    "title": "NCCL across machines and multi-node serving",
    "minutes": 30,
    "kind": "concept",
    "summary": "A cost model you can carry in your head, and how multi-node serving is wired.",
    "requires": [
      "distributed-inference-networking/network-stack"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "disaggregation",
    "title": "Disaggregated prefill and decode",
    "minutes": 90,
    "kind": "lab",
    "summary": "Split prefill and decode onto different workers and ship the KV cache between them.",
    "requires": [
      "distributed-inference-networking/nccl-multi-node"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "expert-parallel-netem",
    "title": "Expert parallelism, and TP over a bad network",
    "minutes": 75,
    "kind": "lab",
    "summary": "How MoE models spread experts, then measure TP across containers with injected latency.",
    "requires": [
      "distributed-inference-networking/nccl-multi-node"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "measure-fabric",
    "title": "Lab: measure a real cluster fabric",
    "minutes": 60,
    "kind": "lab",
    "summary": "iperf3, ib_write_bw and nccl-tests on real nodes (or read-along).",
    "requires": [
      "distributed-inference-networking/network-stack"
    ]
  },
  {
    "module": "distributed-inference-networking",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "distributed-inference-networking/measure-fabric"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "gpus-in-pods",
    "title": "How a GPU gets into a pod",
    "minutes": 25,
    "kind": "concept",
    "summary": "When Kubernetes is worth it, device plugins and the GPU Operator, node steering and sharing.",
    "requires": [
      "linux-containers-drivers/containers-envs-weights"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "deploying-llm-server",
    "title": "Deploying an LLM server properly",
    "minutes": 30,
    "kind": "concept",
    "summary": "Probes, resources, model storage and the cold-start problem.",
    "requires": [
      "first-self-hosted-llm/will-it-fit"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "autoscaling",
    "title": "Autoscaling LLM servers, and the ecosystem",
    "minutes": 30,
    "kind": "concept",
    "summary": "Why CPU-based autoscaling fails for LLMs, queue-based scaling, scale-to-zero, and KServe/KubeRay/llm-d.",
    "requires": [
      "kubernetes-gpus/deploying-llm-server"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "lab-cpu-kind",
    "title": "Lab: serve a small LLM on kind (CPU)",
    "minutes": 45,
    "kind": "lab",
    "summary": "A full Kubernetes deployment on your laptop. No GPU needed.",
    "requires": [
      "kubernetes-gpus/deploying-llm-server"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "lab-gpu-autoscale",
    "title": "Lab: GPU Operator, vLLM and queue-based autoscaling",
    "minutes": 180,
    "kind": "lab",
    "summary": "The real thing on a GPU cluster, plus containerizing tinyserve.",
    "requires": [
      "kubernetes-gpus/gpus-in-pods",
      "kubernetes-gpus/autoscaling",
      "kubernetes-gpus/lab-cpu-kind"
    ]
  },
  {
    "module": "kubernetes-gpus",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "kubernetes-gpus/lab-gpu-autoscale"
    ]
  },
  {
    "module": "gpu-sharing-virtualization",
    "slug": "gpu-path-to-process",
    "title": "How a GPU reaches a process, container or VM",
    "minutes": 25,
    "kind": "concept",
    "summary": "Bare metal, containers via CDI, and VMs via passthrough or vGPU.",
    "requires": [
      "linux-containers-drivers/containers-envs-weights"
    ]
  },
  {
    "module": "gpu-sharing-virtualization",
    "slug": "sharing-modes",
    "title": "Sharing modes: time-slicing, MPS, MIG, vGPU",
    "minutes": 30,
    "kind": "concept",
    "summary": "What each mode isolates, and a toy interference model to predict with.",
    "requires": [
      "gpu-sharing-virtualization/gpu-path-to-process"
    ]
  },
  {
    "module": "gpu-sharing-virtualization",
    "slug": "lab-noisy-neighbour",
    "title": "Lab: measure a noisy neighbour",
    "minutes": 90,
    "kind": "lab",
    "summary": "Two tenants on one GPU under time-slicing vs MPS.",
    "requires": [
      "gpu-sharing-virtualization/sharing-modes"
    ]
  },
  {
    "module": "gpu-sharing-virtualization",
    "slug": "lab-mig-passthrough",
    "title": "Lab: MIG partitions and passthrough",
    "minutes": 60,
    "kind": "lab",
    "summary": "Carve an A100/H100 with MIG, and trace a GPU's path into a VM.",
    "requires": [
      "gpu-sharing-virtualization/sharing-modes"
    ]
  },
  {
    "module": "gpu-sharing-virtualization",
    "slug": "review",
    "title": "Review: choosing an isolation model",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "gpu-sharing-virtualization/lab-mig-passthrough"
    ]
  },
  {
    "module": "observability",
    "slug": "llm-slos",
    "title": "What's different about LLM services, and SLOs",
    "minutes": 15,
    "kind": "concept",
    "summary": "Why request latency lies for streaming, and user-facing SLOs on TTFT and inter-token latency.",
    "requires": [
      "how-llm-inference-works/inference-metrics"
    ]
  },
  {
    "module": "observability",
    "slug": "engine-metrics",
    "title": "Engine metrics and histogram percentiles",
    "minutes": 25,
    "kind": "concept",
    "summary": "The vLLM metrics worth graphing, PromQL for them, and how bucket choice changes p99.",
    "requires": [
      "observability/llm-slos"
    ]
  },
  {
    "module": "observability",
    "slug": "gpu-cost-traces",
    "title": "GPU metrics, cost signals, traces and logs",
    "minutes": 20,
    "kind": "concept",
    "summary": "DCGM counters (and which ones mislead), efficiency metrics, and tracing LLM calls.",
    "requires": [
      "observability/engine-metrics"
    ]
  },
  {
    "module": "observability",
    "slug": "lab-metrics-stack",
    "title": "Lab: Prometheus + Grafana for an LLM server",
    "minutes": 75,
    "kind": "lab",
    "summary": "Scrape vLLM (or llama.cpp on CPU) and DCGM, and build a dashboard that helps.",
    "requires": [
      "observability/engine-metrics",
      "first-self-hosted-llm/local-ollama-llamacpp"
    ]
  },
  {
    "module": "observability",
    "slug": "load-testing",
    "title": "Load testing, the knee, and alerts",
    "minutes": 75,
    "kind": "lab",
    "summary": "Ramp load, find where latency explodes, and write SLO alerts.",
    "requires": [
      "observability/lab-metrics-stack"
    ]
  },
  {
    "module": "observability",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "observability/load-testing"
    ]
  },
  {
    "module": "gateways-rag-infra",
    "slug": "gateways",
    "title": "AI gateways: rate limits, routing, caching",
    "minutes": 30,
    "kind": "concept",
    "summary": "What a gateway does, token-based rate limiting, smarter routing and response caching.",
    "requires": [
      "first-self-hosted-llm/local-ollama-llamacpp"
    ]
  },
  {
    "module": "gateways-rag-infra",
    "slug": "lab-litellm",
    "title": "Lab: LiteLLM with keys, quotas and fallbacks",
    "minutes": 60,
    "kind": "lab",
    "summary": "Put a gateway in front of your models and watch fallback and limits work.",
    "requires": [
      "gateways-rag-infra/gateways"
    ]
  },
  {
    "module": "gateways-rag-infra",
    "slug": "rag-infra",
    "title": "RAG infrastructure: embeddings and vector search",
    "minutes": 30,
    "kind": "concept",
    "summary": "Sizing a vector store, and exact vs approximate search.",
    "requires": [
      "how-llm-inference-works/tokens-and-forward-pass"
    ]
  },
  {
    "module": "gateways-rag-infra",
    "slug": "lab-rag-stack",
    "title": "Lab: a self-hosted RAG stack",
    "minutes": 75,
    "kind": "lab",
    "summary": "TEI embeddings + Qdrant + your LLM, timed end to end.",
    "requires": [
      "gateways-rag-infra/rag-infra",
      "first-self-hosted-llm/local-ollama-llamacpp"
    ]
  },
  {
    "module": "gateways-rag-infra",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "gateways-rag-infra/lab-rag-stack"
    ]
  },
  {
    "module": "cost-capacity",
    "slug": "unit-economics",
    "title": "The cost formula: $ per million tokens",
    "minutes": 20,
    "kind": "concept",
    "summary": "The core formula, why input tokens cost too, and a simulator to predict with.",
    "requires": [
      "how-llm-inference-works/inference-metrics"
    ]
  },
  {
    "module": "cost-capacity",
    "slug": "self-host-vs-api",
    "title": "Self-host vs API, GPU choice, pricing models",
    "minutes": 20,
    "kind": "concept",
    "summary": "When self-hosting wins, how to pick a GPU, and on-demand vs reserved vs spot.",
    "requires": [
      "cost-capacity/unit-economics"
    ]
  },
  {
    "module": "cost-capacity",
    "slug": "lab-unit-cost",
    "title": "Lab: the real $/1M tokens of your deployment",
    "minutes": 75,
    "kind": "lab",
    "summary": "Measure goodput on a live server and compute break-even against an API.",
    "requires": [
      "cost-capacity/unit-economics",
      "first-self-hosted-llm/vllm-on-cloud-gpu"
    ]
  },
  {
    "module": "cost-capacity",
    "slug": "capacity-planning",
    "title": "Capacity planning and right-sizing",
    "minutes": 60,
    "kind": "lab",
    "summary": "How many replicas for a target load and SLO, a capacity plan exercise, and a right-sizing checklist.",
    "requires": [
      "cost-capacity/unit-economics"
    ]
  },
  {
    "module": "cost-capacity",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "cost-capacity/capacity-planning"
    ]
  },
  {
    "module": "security-reliability",
    "slug": "threat-model",
    "title": "Threat-model an LLM endpoint",
    "minutes": 25,
    "kind": "concept",
    "summary": "The two sides of trust, a threat model for a self-hosted endpoint, and why prompt injection is an architecture problem.",
    "requires": []
  },
  {
    "module": "security-reliability",
    "slug": "supply-chain-isolation",
    "title": "Model supply chain and runtime isolation",
    "minutes": 75,
    "kind": "lab",
    "summary": "Safe model downloads, sandboxed runtimes, then find and fix the holes in a deployment.",
    "requires": [
      "security-reliability/threat-model"
    ]
  },
  {
    "module": "security-reliability",
    "slug": "failure-modes",
    "title": "How LLM services fail: retries, backoff, breakers",
    "minutes": 30,
    "kind": "concept",
    "summary": "OOMs, wedged GPUs, overload and slow tails, and the client patterns that contain them.",
    "requires": []
  },
  {
    "module": "security-reliability",
    "slug": "lab-chaos",
    "title": "Lab: break your own LLM service (gently)",
    "minutes": 75,
    "kind": "lab",
    "summary": "Kill pods, fill memory, overload the queue, and see what your users would see.",
    "requires": [
      "security-reliability/failure-modes",
      "observability/load-testing"
    ]
  },
  {
    "module": "security-reliability",
    "slug": "production-checklist",
    "title": "A minimal production checklist",
    "minutes": 30,
    "kind": "concept",
    "summary": "The short list to clear before real users arrive, and hardening tinyserve.",
    "requires": [
      "security-reliability/threat-model",
      "security-reliability/failure-modes"
    ]
  },
  {
    "module": "security-reliability",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "security-reliability/production-checklist"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "training-memory-lora",
    "title": "Training memory, LoRA and QLoRA",
    "minutes": 25,
    "kind": "concept",
    "summary": "Why training needs ~4× inference memory, and how adapters avoid most of it.",
    "requires": [
      "gpu-fundamentals/number-formats"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "compute-6nd",
    "title": "Where the time goes: 6·N·D",
    "minutes": 20,
    "kind": "concept",
    "summary": "Estimating training compute and time from parameters and tokens.",
    "requires": [
      "finetuning-training-infra/training-memory-lora"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "lab-qlora",
    "title": "Lab: QLoRA fine-tune and serve the adapter",
    "minutes": 90,
    "kind": "lab",
    "summary": "Fine-tune a small model on a free GPU and serve the result with vLLM.",
    "requires": [
      "finetuning-training-infra/training-memory-lora"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "training-at-scale",
    "title": "Training at scale: the infra view",
    "minutes": 60,
    "kind": "lab",
    "summary": "FSDP/ZeRO, schedulers, checkpoints and failure; kill a run and resume it.",
    "requires": [
      "finetuning-training-infra/lab-qlora"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "serving-finetuned",
    "title": "Serving fine-tuned models",
    "minutes": 40,
    "kind": "build",
    "summary": "The training → serving handoff, and serving your own adapter with tinyserve.",
    "requires": [
      "finetuning-training-infra/lab-qlora"
    ]
  },
  {
    "module": "finetuning-training-infra",
    "slug": "review",
    "title": "Module review: notes, quiz and going deeper",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "finetuning-training-infra/serving-finetuned"
    ]
  },
  {
    "module": "capstone",
    "slug": "brief",
    "title": "The brief and target architecture",
    "minutes": 30,
    "kind": "concept",
    "summary": "What you'll ship, the no-GPU edition, and the architecture with tinyserve as one backend.",
    "requires": []
  },
  {
    "module": "capstone",
    "slug": "m1-baseline",
    "title": "M1 · Single-model baseline on a GPU VM",
    "minutes": 150,
    "kind": "lab",
    "summary": "One model, one VM, measured.",
    "requires": [
      "capstone/brief"
    ]
  },
  {
    "module": "capstone",
    "slug": "m2-kubernetes",
    "title": "M2 · Move it to Kubernetes",
    "minutes": 210,
    "kind": "lab",
    "summary": "Manifests locally, then the real run.",
    "requires": [
      "capstone/m1-baseline"
    ]
  },
  {
    "module": "capstone",
    "slug": "m3-gateway",
    "title": "M3 · Gateway, second model and fallback",
    "minutes": 150,
    "kind": "lab",
    "summary": "Two models behind one API with failover.",
    "requires": [
      "capstone/m2-kubernetes"
    ]
  },
  {
    "module": "capstone",
    "slug": "m4-observability",
    "title": "M4 · Metrics, dashboards and SLOs",
    "minutes": 180,
    "kind": "lab",
    "summary": "kube-prometheus-stack, DCGM and SLOs for your platform.",
    "requires": [
      "capstone/m3-gateway"
    ]
  },
  {
    "module": "capstone",
    "slug": "m5-load-autoscale",
    "title": "M5 · Load test and autoscaling",
    "minutes": 210,
    "kind": "lab",
    "summary": "Find the knee and scale on the right signal.",
    "requires": [
      "capstone/m4-observability"
    ]
  },
  {
    "module": "capstone",
    "slug": "m6-report",
    "title": "M6 · Cost report, design doc and benchmark",
    "minutes": 180,
    "kind": "lab",
    "summary": "Write it up like an engineer would at work.",
    "requires": [
      "capstone/m5-load-autoscale"
    ]
  },
  {
    "module": "capstone",
    "slug": "templates-rubric",
    "title": "Stretch goals, templates and self-review",
    "minutes": 30,
    "kind": "concept",
    "summary": "Design-doc and benchmark-report templates, plus the rubric to grade yourself.",
    "requires": [
      "capstone/m6-report"
    ]
  },
  {
    "module": "capstone",
    "slug": "review",
    "title": "Where to go next",
    "minutes": 15,
    "kind": "review",
    "summary": "Record your numbers, test yourself, and pick where to dig deeper.",
    "requires": [
      "capstone/templates-rubric"
    ]
  }
];
