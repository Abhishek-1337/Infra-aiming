import type { Metadata } from "next";
import Link from "next/link";
import { modules, phases } from "@/lib/modules";
import { formatMinutes, lessonsOf, totalMinutes } from "@/lib/curriculum";
import { ModuleDot } from "@/components/site/ModuleStatus";
import { RoadmapProgress } from "@/components/site/RoadmapProgress";

export const metadata: Metadata = {
  title: "Roadmap",
  description: "The AI infrastructure learning roadmap: four phases from GPUs to a production LLM platform.",
};

const milestones: Record<string, string> = {
  foundations: "Milestone: run a PyTorch matmul benchmark inside a GPU container and explain the number you got.",
  inference: "Milestone: serve a quantized model with vLLM, benchmark it under load, and explain throughput vs latency.",
  engine: "Milestone: tinyserve serves many concurrent streaming users with continuous batching and a paged KV cache, behind your own router, with a profiler trace that explains its speed.",
  scale: "Milestone: one model served across two GPUs or two machines, with a measured cost of the communication.",
  platform: "Milestone: an autoscaled LLM service on Kubernetes behind a gateway, with dashboards, isolation and a cost estimate.",
  beyond: "Milestone: fine-tune a LoRA adapter, serve it, and ship the capstone platform with a design doc.",
};

const schedules = [
  { name: "Sprint", pace: "~15 h/week", weeks: "6–7 weeks", note: "Full-time-ish. About 3 lessons a day." },
  { name: "Steady", pace: "~7 h/week", weeks: "4 months", note: "Evenings + one weekend block for labs." },
  { name: "Slow burn", pace: "~3 h/week", weeks: "8–9 months", note: "One or two lessons a week. Still gets you there." },
];

export default function RoadmapPage() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-muted">Roadmap</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">From GPU basics to your own LLM platform</h1>
      <p className="mt-3 max-w-3xl text-lg text-muted">
        Not a perfect curriculum, a useful one. This is the full order we&apos;d recommend; if you have a narrower goal,{" "}
        <Link href="/tracks" className="text-accent hover:underline">a track</Link> picks just the lessons you need. Each
        phase ends with a milestone you can show someone.
      </p>

      <RoadmapProgress />

      <div className="mt-6 rounded-lg border border-info bg-info-soft p-5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-info px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-white dark:text-black">
            No GPU?
          </span>
          <span className="font-semibold">The whole roadmap still works.</span>
        </div>
        <p className="mt-2 text-sm">
          Every GPU lab has a blue <b>No GPU?</b> box with a free alternative: Colab or Kaggle (free T4s, even 2× T4 for
          multi-GPU), your laptop&apos;s CPU or Apple Silicon (Ollama, llama.cpp, MLX), fake GPUs on Kubernetes, and a
          vLLM simulator for load tests and dashboards.{" "}
          <Link href="/learn/orientation/setup#no-gpu-guide" className="font-medium text-info underline-offset-2 hover:underline">
            Read the no-GPU guide →
          </Link>
        </p>
      </div>

      <div className="mt-10 grid gap-3 md:grid-cols-3">
        {schedules.map((s) => (
          <div key={s.name} className="rounded-lg border border-line bg-panel p-4">
            <div className="flex items-baseline justify-between">
              <span className="font-semibold">{s.name}</span>
              <span className="font-mono text-xs text-muted">{s.pace}</span>
            </div>
            <div className="mt-1 text-2xl font-bold">{s.weeks}</div>
            <p className="mt-1 text-sm text-muted">{s.note}</p>
          </div>
        ))}
      </div>

      <ol className="relative mt-12 border-l-2 border-line pl-8">
        {phases.map((p) => (
          <li key={p.id} className="mb-14">
            <span className="absolute -left-[9px] mt-1.5 h-4 w-4 rounded-full border-2 border-fg bg-bg" />
            <h2 className="text-2xl font-bold tracking-tight">{p.title}</h2>
            <p className="mt-1 text-muted">{p.tagline}</p>
            <div className="mt-5 grid gap-3">
              {modules
                .filter((m) => m.phase === p.id)
                .map((m) => (
                  <Link key={m.slug} href={`/learn/${m.slug}`} className="group rounded-lg border border-line bg-panel p-5 hover:border-fg/40">
                    <div className="flex flex-wrap items-center gap-3">
                      <ModuleDot slug={m.slug} />
                      <span className="font-mono text-sm text-muted">{String(m.num).padStart(2, "0")}</span>
                      <span className="text-lg font-semibold group-hover:text-accent">{m.title}</span>
                      <span className="ml-auto font-mono text-xs text-muted">
                        {lessonsOf(m.slug).length} lessons · ~{formatMinutes(totalMinutes(lessonsOf(m.slug)))}
                      </span>
                    </div>
                    <p className="mt-2 text-sm text-muted">{m.summary}</p>
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {m.tools.map((t) => (
                        <span key={t} className="rounded border border-line bg-panel-2 px-1.5 py-0.5 font-mono text-[11px]">
                          {t}
                        </span>
                      ))}
                    </div>
                  </Link>
                ))}
            </div>
            <div className="mt-4 rounded-lg border border-accent bg-accent-soft px-4 py-3 text-sm">
              <span className="mb-1 block font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                Phase milestone
              </span>
              {milestones[p.id]}
            </div>
          </li>
        ))}
      </ol>

      <section className="rounded-lg border border-line bg-panel p-6">
        <h2 className="text-xl font-bold">After the roadmap: pick a direction</h2>
        <div className="mt-4 grid gap-4 md:grid-cols-3">
          <div>
            <div className="font-semibold">Inference engineer</div>
            <p className="mt-1 text-sm text-muted">
              Go deep on vLLM/SGLang internals, CUDA and Triton kernels, speculative decoding, disaggregated
              prefill/decode.
            </p>
          </div>
          <div>
            <div className="font-semibold">ML platform engineer</div>
            <p className="mt-1 text-sm text-muted">
              Kubernetes operators, multi-tenant scheduling (Kueue), gateways, model registries, developer experience.
            </p>
          </div>
          <div>
            <div className="font-semibold">GPU cluster / HPC</div>
            <p className="mt-1 text-sm text-muted">
              InfiniBand/RoCE networking, Slurm, NCCL tuning, storage for training, failure handling at thousands of
              GPUs.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
