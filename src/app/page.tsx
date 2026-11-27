import Link from "next/link";
import { modules, phases } from "@/lib/modules";
import { ModuleDot } from "@/components/site/ModuleStatus";

const loop = [
  { k: "Predict", d: "Use a simulator to guess: will it fit? how fast? how much?" },
  { k: "Measure", d: "Run the lab on a real GPU or your laptop and get the real number." },
  { k: "Explain", d: "Close the gap between guess and reality. That's where the learning is." },
  { k: "Wander", d: "Follow a curiosity prompt somewhere the lesson didn't go." },
];

const sims = [
  { name: "VRAM calculator", d: "Will a 70B fit on two 48 GB cards? With what context?", href: "/playground#vram" },
  { name: "Decode speed roofline", d: "Why generation is bandwidth-bound and what batching buys you.", href: "/playground#decode" },
  { name: "Batching simulator", d: "Static vs continuous batching, request by request.", href: "/playground#batching" },
  { name: "Quantization explorer", d: "Squash weights into 4 bits and watch the error.", href: "/playground#quant" },
  { name: "Parallelism planner", d: "Tensor vs pipeline parallel, NVLink vs PCIe.", href: "/playground#parallel" },
  { name: "Capacity & queueing", d: "Find the knee where latency explodes.", href: "/playground#capacity" },
  { name: "Cost per 1M tokens", d: "Self-host vs API break-even.", href: "/playground#cost" },
  { name: "Training memory", d: "Full fine-tune vs LoRA vs QLoRA, ZeRO stages.", href: "/playground#training" },
  { name: "Python in the browser", d: "Scratchpad with numpy, no install.", href: "/playground#python" },
];

export default function Home() {
  return (
    <div>
      <section className="grid-bg border-b border-line">
        <div className="mx-auto max-w-7xl px-4 py-16 md:py-24">
          <div className="max-w-3xl rounded-lg border border-line bg-bg/95 p-6 md:p-10">
            <div className="font-mono text-xs uppercase tracking-widest text-accent">A field guide for software engineers</div>
            <h1 className="mt-3 text-4xl font-bold leading-[1.05] tracking-tight md:text-6xl">
              Learn AI infrastructure by running it yourself.
            </h1>
            <p className="mt-5 text-lg text-muted">
              From <code className="rounded bg-panel-2 px-1 font-mono text-base">nvidia-smi</code> to a multi-model LLM
              platform on Kubernetes. Short explanations, browser simulators, hands-on labs on real GPUs, and plenty of
              &quot;what happens if…?&quot;
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/learn/orientation" className="rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90">
                Start at module 00 →
              </Link>
              <Link href="/roadmap" className="rounded-md border border-line bg-panel px-5 py-2.5 font-semibold hover:bg-panel-2">
                See the roadmap
              </Link>
              <Link href="/playground" className="rounded-md border border-line bg-panel px-5 py-2.5 font-semibold hover:bg-panel-2">
                Just let me play
              </Link>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-16">
        <h2 className="font-mono text-xs uppercase tracking-widest text-muted">How you learn here</h2>
        <div className="mt-4 grid gap-px overflow-hidden rounded-lg border border-line bg-line md:grid-cols-4">
          {loop.map((s, i) => (
            <div key={s.k} className="bg-panel p-5">
              <div className="font-mono text-xs text-muted">0{i + 1}</div>
              <div className="mt-1 text-xl font-semibold">{s.k}</div>
              <p className="mt-2 text-sm text-muted">{s.d}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 pb-16">
        <div className="flex items-end justify-between gap-4">
          <h2 className="text-2xl font-bold tracking-tight">The path: {modules.length} modules, {phases.length} phases</h2>
          <Link href="/roadmap" className="text-sm text-accent hover:underline">
            Full roadmap →
          </Link>
        </div>
        <div className="mt-6 grid gap-6 md:grid-cols-2 lg:grid-cols-3">
          {phases.map((p) => (
            <div key={p.id} className="rounded-lg border border-line bg-panel">
              <div className="border-b border-line p-4">
                <div className="font-semibold">{p.title}</div>
                <p className="mt-1 text-sm text-muted">{p.tagline}</p>
              </div>
              <ul className="p-2">
                {modules
                  .filter((m) => m.phase === p.id)
                  .map((m) => (
                    <li key={m.slug}>
                      <Link href={`/learn/${m.slug}`} className="flex items-start gap-2 rounded-md px-2 py-2 text-sm hover:bg-panel-2">
                        <span className="mt-1.5">
                          <ModuleDot slug={m.slug} />
                        </span>
                        <span className="font-mono text-xs text-muted">{String(m.num).padStart(2, "0")}</span>
                        <span>{m.title}</span>
                      </Link>
                    </li>
                  ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      <section className="border-y border-line bg-panel">
        <div className="mx-auto max-w-7xl px-4 py-16">
          <h2 className="text-2xl font-bold tracking-tight">Simulators: break things without a GPU bill</h2>
          <p className="mt-2 max-w-2xl text-muted">
            Every simulator is a back-of-envelope model you can poke at. They&apos;re deliberately simple, so you can
            see the mechanism, then check it against reality in the labs.
          </p>
          <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {sims.map((s) => (
              <Link key={s.name} href={s.href} className="group rounded-lg border border-line bg-bg p-4 hover:border-accent">
                <div className="font-semibold group-hover:text-accent">{s.name}</div>
                <p className="mt-1 text-sm text-muted">{s.d}</p>
              </Link>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-16">
        <div className="grid gap-8 md:grid-cols-2">
          <div>
            <h2 className="text-2xl font-bold tracking-tight">Who this is for</h2>
            <p className="mt-3 text-muted">
              Software engineers who can write code, use a terminal and have touched Docker, and who want to own the
              infrastructure that runs AI models: deploy LLMs yourself, make them fast and cheap, and keep them up.
              No ML research background needed. We cover the model internals you need, and stop there.
            </p>
            <p className="mt-3 text-muted">
              <b className="text-fg">No GPU? No problem.</b> Every GPU lab has a free alternative: Colab or Kaggle
              GPUs, your laptop&apos;s CPU or Apple Silicon, or simulated GPUs.{" "}
              <Link href="/learn/orientation#no-gpu-guide" className="text-accent underline-offset-2 hover:underline">
                See the no-GPU guide →
              </Link>
            </p>
          </div>
          <div>
            <h2 className="text-2xl font-bold tracking-tight">What it isn&apos;t</h2>
            <p className="mt-3 text-muted">
              Not a deep course on any single tool, and not the final word. Each module ends with <b>Go deeper</b> links
              to the docs, papers and books where the real depth lives. Think of this as the map, plus enough hands-on
              time that the map makes sense.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
