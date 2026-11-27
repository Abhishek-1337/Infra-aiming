export type Phase = {
  id: string;
  title: string;
  tagline: string;
};

export type ModuleMeta = {
  slug: string;
  num: number;
  phase: Phase["id"];
  title: string;
  summary: string;
  duration: string;
  outcomes: string[];
  tools: string[];
  sims?: string[];
};

export const phases: Phase[] = [
  {
    id: "foundations",
    title: "Phase 1 · Foundations",
    tagline: "The machine under the model: Linux, containers, drivers and GPUs.",
  },
  {
    id: "inference",
    title: "Phase 2 · Self-hosting LLMs",
    tagline: "How inference really works, then serve models yourself and make them fast.",
  },
  {
    id: "engine",
    title: "Phase 3 · Build your own engine",
    tagline: "Write tinyserve from scratch, then profile it, write kernels for it and route traffic to it.",
  },
  {
    id: "scale",
    title: "Phase 4 · Scale out",
    tagline: "Split models across GPUs and machines, and the networking that makes it possible.",
  },
  {
    id: "platform",
    title: "Phase 5 · Production platform",
    tagline: "Kubernetes, GPU sharing, observability, gateways, cost and security: run it for other people.",
  },
  {
    id: "beyond",
    title: "Phase 6 · Beyond inference",
    tagline: "Fine-tuning and training infra, then put it all together in a capstone.",
  },
];

export const modules: ModuleMeta[] = [
  {
    slug: "orientation",
    num: 0,
    phase: "foundations",
    title: "Orientation: what AI infra actually is",
    summary:
      "The map of the field, what you need (and don't need) to start, how to get a GPU cheaply, and how to use this guide.",
    duration: "45 min",
    outcomes: [
      "Explain the layers of the AI infra stack, from silicon to API",
      "Choose a learning setup: laptop, Colab, or rented cloud GPU",
      "Set up a lab notebook to record experiments",
    ],
    tools: ["Colab", "RunPod / Lambda / Vast.ai", "Hugging Face"],
  },
  {
    slug: "linux-containers-drivers",
    num: 1,
    phase: "foundations",
    title: "Linux, containers & the GPU software stack",
    summary:
      "Driver → CUDA → container toolkit → framework. Learn the layers that break most often and how to debug them.",
    duration: "2–3 h",
    outcomes: [
      "Explain the driver / CUDA runtime / toolkit split and version compatibility",
      "Run GPU workloads inside Docker with the NVIDIA Container Toolkit",
      "Debug the classic 'CUDA not available' failures",
    ],
    tools: ["Docker", "nvidia-smi", "NVIDIA Container Toolkit", "uv / venv"],
  },
  {
    slug: "gpu-fundamentals",
    num: 2,
    phase: "foundations",
    title: "GPU fundamentals for infra engineers",
    summary:
      "SMs, tensor cores, HBM, bandwidth vs FLOPs, number formats. Just enough hardware to reason about performance.",
    duration: "2–3 h",
    outcomes: [
      "Read a GPU spec sheet and pick out the numbers that matter",
      "Use the roofline idea to tell compute-bound from memory-bound work",
      "Know FP32 / BF16 / FP16 / FP8 / INT4 and their trade-offs",
    ],
    tools: ["nvidia-smi", "PyTorch", "nvtop"],
    sims: ["DecodeSpeedSim"],
  },
  {
    slug: "how-llm-inference-works",
    num: 3,
    phase: "inference",
    title: "How LLM inference works",
    summary:
      "Tokens, prefill vs decode, the KV cache, and why generating text is a memory-bandwidth problem.",
    duration: "2–3 h",
    outcomes: [
      "Explain prefill vs decode and why they have different bottlenecks",
      "Calculate KV cache size for any model and context length",
      "Estimate tokens/second from first principles",
    ],
    tools: ["transformers", "tokenizers"],
    sims: ["VramCalculator", "DecodeSpeedSim"],
  },
  {
    slug: "first-self-hosted-llm",
    num: 4,
    phase: "inference",
    title: "Your first self-hosted LLM",
    summary:
      "From Ollama on a laptop to vLLM on a rented GPU, serving an OpenAI-compatible API you can call from any app.",
    duration: "3–4 h",
    outcomes: [
      "Run a model locally with Ollama / llama.cpp",
      "Deploy vLLM on a cloud GPU with an OpenAI-compatible endpoint",
      "Understand model files: safetensors, configs, tokenizers, chat templates",
    ],
    tools: ["Ollama", "llama.cpp", "vLLM", "huggingface-cli"],
    sims: ["VramCalculator"],
  },
  {
    slug: "quantization",
    num: 5,
    phase: "inference",
    title: "Quantization & model formats",
    summary:
      "Fit bigger models on smaller GPUs. GGUF, AWQ, GPTQ, FP8: what they do, what they cost in quality, when to use each.",
    duration: "2–3 h",
    outcomes: [
      "Explain how quantization maps floats to fewer bits and where error comes from",
      "Choose a quantization format for a given runtime and GPU",
      "Measure the quality/speed trade-off yourself",
    ],
    tools: ["llama.cpp", "AutoAWQ / llm-compressor", "lm-eval-harness"],
    sims: ["QuantExplorer", "VramCalculator"],
  },
  {
    slug: "serving-performance",
    num: 6,
    phase: "inference",
    title: "High-throughput serving",
    summary:
      "Continuous batching, PagedAttention, prefix caching, speculative decoding, and how to benchmark properly.",
    duration: "3–4 h",
    outcomes: [
      "Explain continuous batching and why it multiplies throughput",
      "Measure TTFT, TPOT/ITL, throughput and goodput under load",
      "Tune the key vLLM / SGLang knobs and read the effect",
    ],
    tools: ["vLLM", "SGLang", "TensorRT-LLM", "guidellm / vllm bench"],
    sims: ["BatchingSim"],
  },
  {
    slug: "build-engine-core",
    num: 7,
    phase: "engine",
    title: "Build an engine I: generate loop to continuous batching",
    summary:
      "Write tinyserve: a minimal Llama forward pass, a KV cache, static then continuous batching, and a streaming OpenAI-compatible server.",
    duration: "5–7 h",
    outcomes: [
      "Implement a decoder-only forward pass (RMSNorm, RoPE, GQA, SwiGLU) that loads real weights",
      "Write an iteration-level scheduler that does continuous batching",
      "Serve streaming completions to many concurrent clients and measure it",
    ],
    tools: ["PyTorch", "safetensors", "FastAPI / asyncio", "tinyserve"],
    sims: ["BatchingSim"],
  },
  {
    slug: "build-engine-memory",
    num: 8,
    phase: "engine",
    title: "Build an engine II: paged KV cache, preemption, chunked prefill",
    summary:
      "Give tinyserve a PagedAttention-style block manager, preemption under memory pressure, chunked prefill and prefix caching. Then race it against vLLM.",
    duration: "5–7 h",
    outcomes: [
      "Implement a block manager with block tables, allocation, freeing and ref counts",
      "Handle KV memory pressure with preemption and recompute",
      "Explain every vLLM scheduler knob because you built a smaller version of it",
    ],
    tools: ["PyTorch", "tinyserve", "vLLM (for comparison)"],
    sims: ["VramCalculator"],
  },
  {
    slug: "gpu-programming-profiling",
    num: 9,
    phase: "engine",
    title: "GPU programming & profiling",
    summary:
      "Write CUDA and Triton kernels, learn coalescing, shared memory and fusion, use CUDA graphs, and profile tinyserve and vLLM with real profilers.",
    duration: "5–6 h",
    outcomes: [
      "Write, launch and benchmark CUDA and Triton kernels",
      "Read a Nsight Systems / PyTorch profiler timeline and name the bottleneck",
      "Speed up tinyserve with a fused kernel and CUDA graphs, and prove it with numbers",
    ],
    tools: ["CUDA C++ / nvcc", "Triton", "PyTorch profiler", "Nsight Systems / Compute", "CUDA graphs"],
    sims: ["DecodeSpeedSim"],
  },
  {
    slug: "scheduling-load-balancing",
    num: 10,
    phase: "engine",
    title: "Request scheduling & load balancing",
    summary:
      "Scheduling inside an engine (FCFS, priorities, fairness, admission control) and across replicas (round-robin, least-loaded, prefix-aware routing). Build a router and measure it.",
    duration: "4–5 h",
    outcomes: [
      "Implement and compare scheduling policies for latency, throughput and fairness",
      "Build an LLM-aware router and measure its effect on TTFT and cache hits",
      "Protect a service with admission control and backpressure",
    ],
    tools: ["tinyserve", "Python asyncio / httpx", "vLLM", "Envoy / llm-d (reading)"],
    sims: ["CapacitySim"],
  },
  {
    slug: "multi-gpu",
    num: 11,
    phase: "scale",
    title: "Multi-GPU & big models",
    summary:
      "Tensor, pipeline, data and expert parallelism; NVLink vs PCIe; NCCL. How 70B+ and MoE models get served.",
    duration: "2–3 h",
    outcomes: [
      "Pick a parallelism strategy for a model / GPU combination",
      "Explain why interconnect bandwidth matters for tensor parallelism",
      "Serve a model split across multiple GPUs",
    ],
    tools: ["vLLM (tensor-parallel-size)", "NCCL", "nccl-tests"],
    sims: ["ParallelismViz"],
  },
  {
    slug: "distributed-inference-networking",
    num: 12,
    phase: "scale",
    title: "Distributed inference & networking",
    summary:
      "Multi-node serving, NCCL and the network underneath (RDMA, InfiniBand, RoCE), disaggregated prefill/decode, expert parallelism for MoE models.",
    duration: "5–6 h",
    outcomes: [
      "Run a model across two machines and measure what the network costs",
      "Explain RDMA, GPUDirect and NCCL tuning knobs",
      "Build a toy disaggregated prefill/decode setup and move a KV cache over the network",
    ],
    tools: ["Ray", "vLLM multi-node", "NCCL / nccl-tests", "torch.distributed", "iperf3", "llm-d / Dynamo (reading)"],
  },
  {
    slug: "kubernetes-gpus",
    num: 13,
    phase: "platform",
    title: "Kubernetes for GPU workloads",
    summary:
      "Device plugins, GPU Operator, scheduling, model storage, autoscaling and scale-to-zero for LLM servers.",
    duration: "4–5 h",
    outcomes: [
      "Run a GPU pod on Kubernetes and understand how the GPU gets there",
      "Deploy an LLM server with health checks, model caching and autoscaling",
      "Know the ecosystem: KServe, KubeRay, llm-d, Kueue",
    ],
    tools: ["kind / k3s", "NVIDIA GPU Operator", "Helm", "KEDA", "KServe"],
    sims: ["CapacitySim"],
  },
  {
    slug: "gpu-sharing-virtualization",
    num: 14,
    phase: "platform",
    title: "GPU sharing & virtualization",
    summary:
      "Containers vs VMs, PCIe passthrough, vGPU, MIG, MPS and time-slicing. Measure noisy neighbours and choose an isolation model.",
    duration: "3–4 h",
    outcomes: [
      "Explain how a GPU gets into a container and into a VM",
      "Compare time-slicing, MPS, MIG and vGPU on isolation and utilization",
      "Measure interference between two tenants on one GPU",
    ],
    tools: ["KVM / QEMU / VFIO", "MIG (nvidia-smi mig)", "MPS", "GPU Operator time-slicing", "cgroups"],
  },
  {
    slug: "observability",
    num: 15,
    phase: "platform",
    title: "Observability & load testing",
    summary:
      "What to measure for LLM services, how to scrape it, dashboards that actually help, and SLOs for token streams.",
    duration: "3 h",
    outcomes: [
      "Scrape vLLM and DCGM metrics with Prometheus and graph them in Grafana",
      "Define SLOs for TTFT and inter-token latency",
      "Load-test and find the knee of the latency curve",
    ],
    tools: ["Prometheus", "Grafana", "DCGM exporter", "OpenTelemetry", "k6 / locust"],
    sims: ["CapacitySim"],
  },
  {
    slug: "gateways-rag-infra",
    num: 16,
    phase: "platform",
    title: "Gateways, routing & RAG infrastructure",
    summary:
      "Put an AI gateway in front of your models, route between them, cache, rate-limit, and serve embeddings + vector search.",
    duration: "3–4 h",
    outcomes: [
      "Deploy an OpenAI-compatible gateway with keys, quotas and fallbacks",
      "Serve an embedding model and a vector database",
      "Understand prefix-aware / KV-aware routing",
    ],
    tools: ["LiteLLM", "Envoy AI Gateway", "TEI", "Qdrant / pgvector"],
  },
  {
    slug: "cost-capacity",
    num: 17,
    phase: "platform",
    title: "Cost & capacity planning",
    summary:
      "Cost per million tokens, self-host vs API break-even, GPU choice, spot instances and right-sizing.",
    duration: "2 h",
    outcomes: [
      "Compute $/1M tokens for your deployment",
      "Decide when self-hosting beats an API and when it doesn't",
      "Plan capacity for a target load and SLO",
    ],
    tools: ["Spreadsheet", "your benchmark numbers"],
    sims: ["CostCalculator", "CapacitySim"],
  },
  {
    slug: "security-reliability",
    num: 18,
    phase: "platform",
    title: "Security & reliability",
    summary:
      "Isolation, secrets, model supply chain, prompt-injection blast radius, multi-tenancy, failure modes and graceful degradation.",
    duration: "2 h",
    outcomes: [
      "Threat-model a self-hosted LLM endpoint",
      "Secure model downloads and runtimes",
      "Design for GPU failures, OOMs and overload",
    ],
    tools: ["NetworkPolicies", "Sigstore / model signing", "Trivy"],
  },
  {
    slug: "finetuning-training-infra",
    num: 19,
    phase: "beyond",
    title: "Fine-tuning & training infrastructure",
    summary:
      "LoRA/QLoRA on one GPU, then the infra of training at scale: FSDP/ZeRO, checkpointing, schedulers, data pipelines.",
    duration: "3–4 h",
    outcomes: [
      "Fine-tune a small model with LoRA and serve the adapter",
      "Estimate training memory (weights + grads + optimizer + activations)",
      "Know how clusters run training: Slurm, Ray, checkpointing, failures",
    ],
    tools: ["PEFT / TRL", "Unsloth", "Axolotl", "FSDP / DeepSpeed", "Ray", "Slurm"],
    sims: ["TrainingMemoryCalc"],
  },
  {
    slug: "capstone",
    num: 20,
    phase: "beyond",
    title: "Capstone: your own LLM platform",
    summary:
      "Build a small but real platform: multi-model serving behind a gateway, with metrics, autoscaling, a load test and a cost report.",
    duration: "1–2 weekends",
    outcomes: [
      "Ship an end-to-end self-hosted LLM platform",
      "Write a short design doc and a benchmark report",
      "Have a portfolio project for AI infra roles",
    ],
    tools: ["Everything so far"],
  },
];

export function getModule(slug: string) {
  return modules.find((m) => m.slug === slug);
}

export function getNeighbors(slug: string) {
  const i = modules.findIndex((m) => m.slug === slug);
  return {
    prev: i > 0 ? modules[i - 1] : undefined,
    next: i >= 0 && i < modules.length - 1 ? modules[i + 1] : undefined,
  };
}
