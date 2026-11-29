import { modules, phases, type ModuleMeta } from "./modules.ts";
import { lessonList } from "./lessons.ts";

export type LessonKind = "concept" | "lab" | "build" | "review";

export type Lesson = {
  /** "module/slug" — stable id used for progress and prerequisites */
  id: string;
  module: string;
  slug: string;
  /** 1-based position inside its module */
  num: number;
  title: string;
  summary: string;
  minutes: number;
  kind: LessonKind;
  /** lesson ids you should have done (or already know) first */
  requires: string[];
};

export type Track = {
  id: string;
  title: string;
  /** who it's for, in one line */
  forWho: string;
  /** what you can do at the end */
  outcome: string;
  /** what this track deliberately leaves out */
  skips?: string;
  lessons: string[];
};

export const kindLabel: Record<LessonKind, string> = {
  concept: "Concept",
  lab: "Lab",
  build: "Build",
  review: "Review",
};

export const lessons: Lesson[] = (() => {
  const order = new Map(modules.map((m, i) => [m.slug, i]));
  const counters: Record<string, number> = {};
  return lessonList
    .slice()
    .sort((a, b) => order.get(a.module)! - order.get(b.module)!)
    .map((l) => ({ ...l, id: `${l.module}/${l.slug}`, num: (counters[l.module] = (counters[l.module] ?? 0) + 1) }) as Lesson);
})();

const byId = new Map(lessons.map((l) => [l.id, l]));

export function getLesson(id: string) {
  return byId.get(id);
}

export function lessonsOf(moduleSlug: string) {
  return lessons.filter((l) => l.module === moduleSlug);
}

export function lessonHref(l: Pick<Lesson, "module" | "slug">) {
  return `/learn/${l.module}/${l.slug}`;
}

export function lessonCode(l: Lesson) {
  const m = modules.find((x) => x.slug === l.module)!;
  return `${String(m.num).padStart(2, "0")}.${l.num}`;
}

export function moduleOf(l: Lesson): ModuleMeta {
  return modules.find((m) => m.slug === l.module)!;
}

export function phaseOf(m: ModuleMeta) {
  return phases.find((p) => p.id === m.phase)!;
}

export function totalMinutes(ls: Lesson[]) {
  return ls.reduce((a, l) => a + l.minutes, 0);
}

export function formatMinutes(min: number) {
  if (min < 60) return `${min} min`;
  const h = min / 60;
  return h < 10 ? `${Math.round(h * 2) / 2} h` : `${Math.round(h)} h`;
}

/* ------------------------------------------------------------------ */
/* Tracks: goal-based paths. Each one picks only the lessons it needs. */
/* ------------------------------------------------------------------ */

const m = (mod: string, ...slugs: string[]) => slugs.map((s) => `${mod}/${s}`);

export const tracks: Track[] = [
  {
    id: "deploy-operate",
    title: "Deploy & operate AI apps",
    forWho: "App, backend and DevOps engineers putting LLM features into production.",
    outcome:
      "Serve a model behind an OpenAI-compatible API, deploy it on Kubernetes behind a gateway, watch it with real dashboards and SLOs, and know what it costs.",
    skips: "GPU hardware, CUDA kernels, building an engine, multi-GPU, training.",
    lessons: [
      ...m("orientation", "the-stack"),
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache", "inference-metrics"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "will-it-fit", "local-ollama-llamacpp", "vllm-on-cloud-gpu"),
      ...m("serving-performance", "serving-metrics", "batching-and-paging", "caching-and-speculation", "engines-and-benchmarking"),
      ...m("kubernetes-gpus", "deploying-llm-server", "autoscaling", "lab-cpu-kind"),
      ...m("gateways-rag-infra", "gateways", "lab-litellm"),
      ...m("observability", "llm-slos", "engine-metrics", "gpu-cost-traces", "lab-metrics-stack", "load-testing"),
      ...m("security-reliability", "threat-model", "failure-modes", "lab-chaos", "production-checklist"),
      ...m("cost-capacity", "unit-economics", "self-host-vs-api", "capacity-planning"),
    ],
  },
  {
    id: "observability",
    title: "Observability & reliability for LLM services",
    forWho: "SREs and on-call engineers who already run (or inherit) an LLM service.",
    outcome:
      "Pick the right metrics and SLOs for token streams, build the Prometheus/Grafana stack, find the knee with a load test, and survive failures gracefully.",
    skips: "Everything about building or optimizing the model server itself.",
    lessons: [
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache", "inference-metrics"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "local-ollama-llamacpp"),
      ...m("observability", "llm-slos", "engine-metrics", "gpu-cost-traces", "lab-metrics-stack", "load-testing", "review"),
      ...m("security-reliability", "threat-model", "failure-modes", "lab-chaos", "production-checklist"),
      ...m("cost-capacity", "unit-economics", "capacity-planning"),
    ],
  },
  {
    id: "self-host",
    title: "Self-host open models, fast and cheap",
    forWho: "Developers who want open-weight models on their own hardware instead of an API.",
    outcome:
      "Choose a model and GPU that fit, quantize it, serve it with vLLM, tune it for throughput, and compute its real $/1M tokens.",
    skips: "Kubernetes, kernels, multi-node clusters, building your own engine.",
    lessons: [
      ...m("orientation", "the-stack", "setup"),
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache", "decode-speed", "inference-metrics"),
      ...m("gpu-fundamentals", "gpu-anatomy", "number-formats"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "will-it-fit", "local-ollama-llamacpp", "vllm-on-cloud-gpu"),
      ...m("quantization", "how-quantization-works", "formats-and-quality", "gguf-ladder", "vllm-fp8-awq"),
      ...m("serving-performance", "serving-metrics", "batching-and-paging", "caching-and-speculation", "engines-and-benchmarking", "tuning-knobs"),
      ...m("cost-capacity", "unit-economics", "self-host-vs-api", "lab-unit-cost", "capacity-planning"),
    ],
  },
  {
    id: "rag-gateway",
    title: "AI gateways & RAG infrastructure",
    forWho: "Platform engineers building the shared layer that many AI apps call into.",
    outcome:
      "Run a gateway with keys, token quotas and fallbacks, and a self-hosted embeddings + vector search stack, with the numbers to size them.",
    skips: "GPU internals, engine internals and training.",
    lessons: [
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache", "inference-metrics"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "local-ollama-llamacpp"),
      ...m("gateways-rag-infra", "gateways", "lab-litellm", "rag-infra", "lab-rag-stack", "review"),
      ...m("serving-performance", "serving-metrics", "batching-and-paging", "caching-and-speculation"),
      ...m("scheduling-load-balancing", "in-engine-scheduling", "load-balancing"),
      ...m("security-reliability", "threat-model", "failure-modes"),
    ],
  },
  {
    id: "inference-engineer",
    title: "Build an inference engine",
    forWho: "Engineers who want to understand vLLM-class engines by writing one.",
    outcome:
      "Write tinyserve from scratch: forward pass, continuous batching, paged KV cache, kernels, CUDA graphs and an LLM-aware router — then race it against vLLM.",
    skips: "Kubernetes, gateways and platform operations.",
    lessons: [
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache", "decode-speed", "inference-metrics"),
      ...m("gpu-fundamentals", "gpu-anatomy", "roofline", "number-formats", "measure-your-gpu"),
      ...m("serving-performance", "serving-metrics", "batching-and-paging", "caching-and-speculation"),
      ...m("build-engine-core", "naive-loop-and-kv", "forward-pass", "batching", "serve-it", "lab-stages", "lab-engine", "break-it"),
      ...m("build-engine-memory", "paged-kv", "block-manager", "preemption-chunking-prefix", "lab-paged", "lab-experiments", "race-vllm"),
      ...m("gpu-programming-profiling", "execution-model", "first-kernels", "fusion-and-triton", "profiling", "cuda-graphs"),
      ...m("scheduling-load-balancing", "in-engine-scheduling", "lab-fairness-priority", "backpressure", "load-balancing", "build-router"),
    ],
  },
  {
    id: "gpu-platform",
    title: "GPU platform & clusters",
    forWho: "Infra and platform engineers who run GPU machines and clusters for other teams.",
    outcome:
      "Debug the driver/CUDA/container stack, run GPUs on Kubernetes, share them safely between tenants, and plan multi-GPU and multi-node serving.",
    skips: "Engine internals, gateways and RAG.",
    lessons: [
      ...m("orientation", "the-stack"),
      ...m("linux-containers-drivers", "gpu-software-stack", "containers-envs-weights", "debugging-cuda"),
      ...m("gpu-fundamentals", "gpu-anatomy", "roofline", "measure-your-gpu"),
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "will-it-fit"),
      ...m("kubernetes-gpus", "gpus-in-pods", "deploying-llm-server", "autoscaling", "lab-cpu-kind", "lab-gpu-autoscale"),
      ...m("gpu-sharing-virtualization", "gpu-path-to-process", "sharing-modes", "lab-noisy-neighbour", "lab-mig-passthrough", "review"),
      ...m("multi-gpu", "ways-to-split", "interconnects-nccl", "serving-70b", "lab-topology-tp"),
      ...m("distributed-inference-networking", "network-stack", "nccl-multi-node", "measure-fabric"),
    ],
  },
  {
    id: "fine-tuning",
    title: "Fine-tune and serve your own model",
    forWho: "Developers who want a model adapted to their data, served like any other.",
    outcome: "Estimate training memory and time, QLoRA fine-tune on a free GPU, survive failures, and serve the adapter.",
    skips: "Serving optimization, kernels and clusters beyond what fine-tuning needs.",
    lessons: [
      ...m("how-llm-inference-works", "tokens-and-forward-pass", "prefill-decode-kv-cache"),
      ...m("gpu-fundamentals", "gpu-anatomy", "number-formats"),
      ...m("first-self-hosted-llm", "serving-tools-and-model-files", "will-it-fit", "vllm-on-cloud-gpu"),
      ...m("finetuning-training-infra", "training-memory-lora", "compute-6nd", "lab-qlora", "training-at-scale", "serving-finetuned", "review"),
    ],
  },
  {
    id: "full",
    title: "The whole field guide, start to finish",
    forWho: "Anyone aiming for an AI infrastructure role who wants the complete map.",
    outcome: "Every lesson, in the recommended order, ending with your own LLM platform as a portfolio project.",
    lessons: lessons.map((l) => l.id),
  },
];

export function getTrack(id: string) {
  return tracks.find((t) => t.id === id);
}

export function trackLessons(t: Track) {
  return t.lessons.map((id) => byId.get(id)!).filter(Boolean);
}

/** Tracks that include a lesson. */
export function tracksWith(lessonId: string) {
  return tracks.filter((t) => t.id !== "full" && t.lessons.includes(lessonId));
}
