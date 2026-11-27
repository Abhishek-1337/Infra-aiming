import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Resources",
  description: "A curated library for going deeper into AI infrastructure: books, docs, papers, repos and communities.",
};

type R = { title: string; url: string; note: string };

const groups: { title: string; blurb: string; items: R[] }[] = [
  {
    title: "Books & long-form guides",
    blurb: "Start here when you want depth.",
    items: [
      { title: "Machine Learning Engineering Open Book (Stas Bekman)", url: "https://github.com/stas00/ml-engineering", note: "Hardware, networking, storage, debugging, training at scale. The practitioner's bible." },
      { title: "The Ultra-Scale Playbook (Hugging Face)", url: "https://huggingface.co/spaces/nanotron/ultrascale-playbook", note: "Interactive book on training LLMs on GPU clusters: every parallelism explained with benchmarks." },
      { title: "How to Scale Your Model (Google DeepMind)", url: "https://jax-ml.github.io/scaling-book/", note: "Rooflines, sharding and TPU/GPU math. Excellent for building intuition." },
      { title: "AI Engineering (Chip Huyen, O'Reilly)", url: "https://www.oreilly.com/library/view/ai-engineering/9781098166298/", note: "Building applications on foundation models, including the inference and platform side." },
      { title: "Programming Massively Parallel Processors (Hwu, Kirk, El Hajj)", url: "https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0", note: "The CUDA textbook, for when you want to write kernels." },
    ],
  },
  {
    title: "Inference engines & serving docs",
    blurb: "The tools you'll actually run.",
    items: [
      { title: "vLLM documentation", url: "https://docs.vllm.ai", note: "The most widely used open-source LLM server. Read the engine args and the design docs." },
      { title: "SGLang documentation", url: "https://docs.sglang.ai", note: "Fast serving with RadixAttention prefix caching and structured generation." },
      { title: "TensorRT-LLM", url: "https://github.com/NVIDIA/TensorRT-LLM", note: "NVIDIA's highly optimized engine. More setup, often top performance on NVIDIA GPUs." },
      { title: "llama.cpp", url: "https://github.com/ggml-org/llama.cpp", note: "CPU/Apple/consumer-GPU inference, GGUF quantization. Great for learning on a laptop." },
      { title: "Ollama", url: "https://ollama.com", note: "The easiest way to run models locally." },
      { title: "nano-vllm", url: "https://github.com/GeeeekExplorer/nano-vllm", note: "A compact re-implementation of vLLM's core. Read it after you build tinyserve." },
      { title: "Hugging Face Text Embeddings Inference", url: "https://github.com/huggingface/text-embeddings-inference", note: "Production server for embedding and reranker models." },
    ],
  },
  {
    title: "Kubernetes & platform",
    blurb: "Running it for other people.",
    items: [
      { title: "NVIDIA GPU Operator", url: "https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html", note: "Drivers, device plugin, DCGM and more on Kubernetes, managed for you." },
      { title: "KServe", url: "https://kserve.github.io/website/", note: "Model serving on Kubernetes, with LLM-specific runtimes." },
      { title: "llm-d", url: "https://github.com/llm-d/llm-d", note: "Kubernetes-native distributed inference: KV-aware routing, disaggregated prefill/decode." },
      { title: "NVIDIA Dynamo", url: "https://github.com/ai-dynamo/dynamo", note: "Datacenter-scale distributed inference framework." },
      { title: "KubeRay", url: "https://github.com/ray-project/kuberay", note: "Ray on Kubernetes, common for training and batch inference." },
      { title: "Kueue", url: "https://kueue.sigs.k8s.io", note: "Job queueing and quota for batch/GPU workloads on Kubernetes." },
      { title: "LiteLLM", url: "https://docs.litellm.ai", note: "OpenAI-compatible gateway with keys, budgets, fallbacks and routing." },
    ],
  },
  {
    title: "Papers worth reading",
    blurb: "Short list. Each one changed how systems are built.",
    items: [
      { title: "Attention Is All You Need (2017)", url: "https://arxiv.org/abs/1706.03762", note: "The transformer. Read it for the shapes, not the math." },
      { title: "Efficient Memory Management for LLM Serving with PagedAttention (vLLM, 2023)", url: "https://arxiv.org/abs/2309.06180", note: "KV cache as virtual memory pages." },
      { title: "FlashAttention (2022)", url: "https://arxiv.org/abs/2205.14135", note: "IO-aware attention. A masterclass in thinking about memory hierarchy." },
      { title: "Fast Inference from Transformers via Speculative Decoding (2022)", url: "https://arxiv.org/abs/2211.17192", note: "Use a small model to guess, a big one to verify." },
      { title: "Megatron-LM (2019)", url: "https://arxiv.org/abs/1909.08053", note: "Tensor parallelism for transformers." },
      { title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (2019)", url: "https://arxiv.org/abs/1910.02054", note: "The idea behind DeepSpeed ZeRO and PyTorch FSDP." },
      { title: "QLoRA (2023)", url: "https://arxiv.org/abs/2305.14314", note: "Fine-tune big models on one GPU with 4-bit base weights." },
      { title: "DistServe: Disaggregating Prefill and Decoding (2024)", url: "https://arxiv.org/abs/2401.09670", note: "Why prefill and decode want different machines." },
    ],
  },
  {
    title: "Courses & talks",
    blurb: "When you'd rather watch or follow along.",
    items: [
      { title: "GPU MODE (lectures + community)", url: "https://github.com/gpu-mode/lectures", note: "Lectures on CUDA, Triton and performance, with an active Discord." },
      { title: "Hugging Face LLM course", url: "https://huggingface.co/learn/llm-course", note: "Transformers, tokenizers and fine-tuning fundamentals." },
      { title: "CUDA C++ Programming Guide (NVIDIA)", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/", note: "The reference for the CUDA programming model, memory hierarchy and performance." },
      { title: "Triton tutorials", url: "https://triton-lang.org/main/getting-started/tutorials/index.html", note: "Write fast GPU kernels in Python: vector add, fused softmax, matmul." },
      { title: "Andrej Karpathy: Neural Networks Zero to Hero", url: "https://karpathy.ai/zero-to-hero.html", note: "Build GPT from scratch. Demystifies what you're serving." },
      { title: "Full Stack Deep Learning: LLM Bootcamp", url: "https://fullstackdeeplearning.com/llm-bootcamp/", note: "Practical deployment and LLMOps talks." },
    ],
  },
  {
    title: "Benchmarks, numbers & tools",
    blurb: "Keep your intuition calibrated.",
    items: [
      { title: "NVIDIA data center GPU specs", url: "https://www.nvidia.com/en-us/data-center/products/", note: "Memory, bandwidth and FLOPs for each GPU." },
      { title: "nccl-tests", url: "https://github.com/NVIDIA/nccl-tests", note: "Measure real collective bandwidth between GPUs." },
      { title: "lm-evaluation-harness", url: "https://github.com/EleutherAI/lm-evaluation-harness", note: "Check quality after quantization or fine-tuning." },
      { title: "GuideLLM", url: "https://github.com/vllm-project/guidellm", note: "Load-test LLM endpoints and measure TTFT, ITL and throughput." },
      { title: "DCGM exporter", url: "https://github.com/NVIDIA/dcgm-exporter", note: "GPU metrics for Prometheus." },
    ],
  },
];

export default function ResourcesPage() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-muted">Library</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">Where to go deeper</h1>
      <p className="mt-3 max-w-3xl text-lg text-muted">
        This guide gives you the map. These resources are the territory. Each module also ends with a focused
        &quot;Go deeper&quot; list for its topic.
      </p>
      <div className="mt-10 space-y-12">
        {groups.map((g) => (
          <section key={g.title}>
            <h2 className="text-2xl font-bold tracking-tight">{g.title}</h2>
            <p className="text-muted">{g.blurb}</p>
            <ul className="mt-4 divide-y divide-line rounded-lg border border-line bg-panel">
              {g.items.map((i) => (
                <li key={i.url} className="px-5 py-3">
                  <a href={i.url} target="_blank" rel="noreferrer" className="font-medium text-accent underline-offset-2 hover:underline">
                    {i.title}
                  </a>
                  <p className="mt-0.5 text-sm text-muted">{i.note}</p>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </div>
  );
}
