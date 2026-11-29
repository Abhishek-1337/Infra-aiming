import Link from "next/link";
import { modules, phases } from "@/lib/modules";
import { formatMinutes, lessons, lessonsOf, totalMinutes, trackLessons, tracks } from "@/lib/curriculum";
import { ModuleDot } from "@/components/site/ModuleStatus";
import { ContinueLearning } from "@/components/site/ContinueLearning";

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
      <section className="border-b border-line">
        <div className="mx-auto max-w-7xl px-4 py-14 md:py-20">
          <div className="max-w-3xl">
            <div className="font-mono text-xs uppercase tracking-widest text-accent">
              A friendly field guide · no GPU required to start
            </div>
            <h1 className="mt-3 text-4xl font-bold leading-[1.05] tracking-tight md:text-6xl">
              Understand the machines behind AI, one small experiment at a time.
            </h1>
            <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted">
              What actually happens when you chat with an AI? This guide answers that with short lessons, playful
              simulators that run in your browser, and hands-on labs — most of which work on the laptop you already
              have.
            </p>
            <div className="mt-4 flex flex-wrap gap-x-6 gap-y-1 font-mono text-xs text-muted">
              <span>{lessons.length} lessons</span>
              <span>{modules.length} modules</span>
              <span>{tracks.length - 1} goal tracks</span>
              <span>{phases.length} phases</span>
              <span>{sims.length} simulators</span>
              <span>1 capstone project</span>
            </div>
            <div className="mt-7 flex flex-wrap gap-3">
              <Link
                href="/tracks"
                className="rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90"
              >
                Pick a track →
              </Link>
              <Link
                href="/learn/orientation/the-stack"
                className="rounded-md border border-line bg-panel px-5 py-2.5 font-semibold hover:bg-panel-2"
              >
                Start at lesson 00.1
              </Link>
            </div>
            <p className="mt-4 text-sm text-muted">
              Every lesson fits in one sitting and lists what it builds on, so you can start wherever your goal is.
              Only here to deploy and monitor AI apps? You never have to touch GPUs or kernels.
            </p>
          </div>
          <div className="mt-10 max-w-3xl">
            <ContinueLearning />
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 pt-12">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold tracking-tight">Start where you are</h2>
            <p className="mt-1 text-sm text-muted">Pick a goal. Each track takes only the lessons that goal needs.</p>
          </div>
          <Link href="/tracks" className="shrink-0 text-sm text-accent hover:underline">
            All tracks →
          </Link>
        </div>
        <ul className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {tracks
            .filter((t) => t.id !== "full")
            .map((t) => {
              const ls = trackLessons(t);
              return (
                <li key={t.id}>
                  <Link
                    href={`/tracks/${t.id}`}
                    className="group flex h-full flex-col rounded-lg border border-line bg-panel p-4 hover:border-accent"
                  >
                    <span className="font-semibold leading-snug group-hover:text-accent">{t.title}</span>
                    <span className="mt-1 text-sm text-muted">{t.forWho}</span>
                    <span className="mt-auto pt-3 font-mono text-xs text-muted">
                      {ls.length} lessons · ~{formatMinutes(totalMinutes(ls))}
                    </span>
                  </Link>
                </li>
              );
            })}
        </ul>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-12">
        <h2 className="font-mono text-xs uppercase tracking-widest text-muted">How you learn here</h2>
        <ol className="mt-4 grid gap-px overflow-hidden rounded-lg border border-line bg-line md:grid-cols-4">
          {loop.map((s, i) => (
            <li key={s.k} className="bg-panel p-5">
              <div className="font-mono text-xs text-muted">0{i + 1}</div>
              <div className="mt-1 text-xl font-semibold">{s.k}</div>
              <p className="mt-2 text-sm leading-relaxed text-muted">{s.d}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="mx-auto max-w-7xl px-4 pb-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold tracking-tight">The syllabus</h2>
            <p className="mt-1 text-sm text-muted">
              21 modules, each split into short lessons. Start at the top, or jump straight to the module you need.
            </p>
          </div>
          <Link href="/roadmap" className="shrink-0 text-sm text-accent hover:underline">
            Full roadmap →
          </Link>
        </div>
        <div className="mt-6 space-y-10">
          {phases.map((p, pi) => (
            <div key={p.id}>
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <span className="font-mono text-xs text-muted">Phase {pi + 1}</span>
                <h3 className="text-lg font-bold tracking-tight">{p.title.replace(/^Phase \d+ · /, "")}</h3>
              </div>
              <p className="mt-1 text-sm text-muted">{p.tagline}</p>
              <ol className="mt-3 divide-y divide-line overflow-hidden rounded-lg border border-line bg-panel">
                {modules
                  .filter((m) => m.phase === p.id)
                  .map((m) => (
                    <li key={m.slug}>
                      <Link
                        href={`/learn/${m.slug}`}
                        className="group flex items-center gap-3 px-4 py-3 hover:bg-panel-2"
                      >
                        <ModuleDot slug={m.slug} />
                        <span className="w-7 shrink-0 font-mono text-xs text-muted">
                          {String(m.num).padStart(2, "0")}
                        </span>
                        <span className="min-w-0 flex-1 truncate font-medium group-hover:text-accent">
                          {m.title}
                        </span>
                        <span className="hidden shrink-0 font-mono text-xs text-muted sm:inline">
                          {lessonsOf(m.slug).length} lessons · {formatMinutes(totalMinutes(lessonsOf(m.slug)))}
                        </span>
                        <span aria-hidden className="shrink-0 text-muted transition-transform group-hover:translate-x-0.5">
                          →
                        </span>
                      </Link>
                    </li>
                  ))}
              </ol>
            </div>
          ))}
        </div>
      </section>

      <section className="border-y border-line bg-panel">
        <div className="mx-auto max-w-7xl px-4 py-14">
          <h2 className="text-2xl font-bold tracking-tight">Simulators: break things without a GPU bill</h2>
          <p className="mt-2 max-w-2xl leading-relaxed text-muted">
            Every simulator is a back-of-envelope model you can poke at. They&apos;re deliberately simple, so you can
            see the mechanism, then check it against reality in the labs.
          </p>
          <ul className="mt-8 grid gap-x-8 gap-y-1 sm:grid-cols-2 lg:grid-cols-3">
            {sims.map((s) => (
              <li key={s.name} className="border-b border-line">
                <Link href={s.href} className="group flex items-baseline justify-between gap-3 py-3">
                  <span>
                    <span className="font-medium group-hover:text-accent">{s.name}</span>
                    <span className="mt-0.5 block text-sm text-muted">{s.d}</span>
                  </span>
                  <span aria-hidden className="shrink-0 text-muted transition-transform group-hover:translate-x-0.5">
                    →
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-14">
        <div className="grid max-w-5xl gap-8 md:grid-cols-2">
          <div>
            <h2 className="text-2xl font-bold tracking-tight">Who this is for</h2>
            <p className="mt-3 leading-relaxed text-muted">
              Curious builders: if you can write a little code and open a terminal, you&apos;re ready. You&apos;ll
              learn how the machines behind AI work — running real models yourself, making them fast and affordable,
              and keeping them up. No ML degree needed; every new term is explained where it first appears.
            </p>
            <p className="mt-3 leading-relaxed text-muted">
              <b className="text-fg">No GPU? No problem.</b> Every GPU lab has a free alternative: Colab or Kaggle
              GPUs, your laptop&apos;s CPU or Apple Silicon, or simulated GPUs.{" "}
              <Link href="/learn/orientation/setup#no-gpu-guide" className="text-accent underline-offset-2 hover:underline">
                See the no-GPU guide →
              </Link>
            </p>
          </div>
          <div>
            <h2 className="text-2xl font-bold tracking-tight">What it isn&apos;t</h2>
            <p className="mt-3 leading-relaxed text-muted">
              Not a deep course on any single tool, and not the final word. Each module ends with a review lesson of <b>Go deeper</b> links
              to the docs, papers and books where the real depth lives. Think of this as the map, plus enough hands-on
              time that the map makes sense.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
