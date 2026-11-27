import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getModule, getNeighbors, modules, phases } from "@/lib/modules";
import { MarkComplete, ModuleDot } from "@/components/site/ModuleStatus";
import { ReadingProgress } from "@/components/site/ReadingProgress";
import { TocRail } from "@/components/site/TocRail";

export function generateStaticParams() {
  return modules.map((m) => ({ slug: m.slug }));
}

export const dynamicParams = false;

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const m = getModule(slug);
  return m ? { title: m.title, description: m.summary } : {};
}

export default async function LessonPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const mod = getModule(slug);
  if (!mod) notFound();
  const { default: Content } = await import(`@/content/modules/${slug}.mdx`);
  const { prev, next } = getNeighbors(slug);
  const phase = phases.find((p) => p.id === mod.phase)!;
  const phaseIndex = phases.findIndex((p) => p.id === mod.phase);

  return (
    <div>
      <div className="sticky top-14 z-30">
        <ReadingProgress />
      </div>

      <div className="mx-auto grid max-w-7xl gap-10 px-4 py-8 lg:grid-cols-[15rem_minmax(0,1fr)] xl:grid-cols-[15rem_minmax(0,1fr)_11rem]">
        <aside className="sticky top-20 hidden h-[calc(100vh-6rem)] overflow-y-auto pr-2 lg:block" aria-label="Curriculum">
          {phases.map((p, pi) => {
            const items = modules.filter((m) => m.phase === p.id);
            return (
              <div key={p.id} className="mb-6">
                <div className="mb-1.5 flex items-baseline justify-between gap-2">
                  <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                    {pi + 1} · {p.title.replace(/^Phase \d+ · /, "")}
                  </span>
                  <span className="font-mono text-[11px] text-muted">{items.length}</span>
                </div>
                <ul className="space-y-0.5">
                  {items.map((m) => {
                    const current = m.slug === slug;
                    return (
                      <li key={m.slug}>
                        <Link
                          href={`/learn/${m.slug}`}
                          aria-current={current ? "page" : undefined}
                          className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-sm ${
                            current
                              ? "border-l-2 border-accent bg-panel-2 font-semibold"
                              : "border-l-2 border-transparent text-muted hover:bg-panel-2 hover:text-fg"
                          }`}
                        >
                          <ModuleDot slug={m.slug} />
                          <span className="font-mono text-[11px] text-muted">{String(m.num).padStart(2, "0")}</span>
                          <span className="truncate">{m.title.split(":")[0]}</span>
                        </Link>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}
        </aside>

        <article id="lesson-article" className="min-w-0 max-w-[68ch] scroll-mt-20">
          <p className="font-mono text-xs uppercase tracking-wider text-muted">
            Phase {phaseIndex + 1} · {phase.title.replace(/^Phase \d+ · /, "")} · Module{" "}
            {String(mod.num).padStart(2, "0")} · {mod.duration}
          </p>
          <h1 className="mt-3 text-3xl font-bold leading-tight tracking-tight md:text-[2.75rem] md:leading-[1.1]">
            {mod.title}
          </h1>
          <p className="mt-4 text-xl leading-relaxed text-muted">{mod.summary}</p>

          <div className="mt-8 rounded-lg border border-line bg-panel">
            <div className="grid gap-6 p-5 md:grid-cols-[1.2fr_1fr] md:p-6">
              <div>
                <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                  In this module you will
                </div>
                <ul className="mt-3 space-y-2 text-[15px] leading-snug">
                  {mod.outcomes.map((o, i) => (
                    <li key={o} className="flex gap-2.5">
                      <span className="font-mono text-xs text-accent">{String(i + 1).padStart(2, "0")}</span>
                      <span>{o}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div className="border-t border-line pt-5 md:border-l md:border-t-0 md:pl-6 md:pt-0">
                <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Tools you&apos;ll touch
                </div>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {mod.tools.map((t) => (
                    <span key={t} className="rounded border border-line bg-panel-2 px-2 py-0.5 font-mono text-xs">
                      {t}
                    </span>
                  ))}
                </div>
                {prev && (
                  <Link
                    href={`/learn/${prev.slug}`}
                    className="mt-5 inline-block text-sm text-accent underline-offset-2 hover:underline"
                  >
                    ← back to {prev.title.split(":")[0]}
                  </Link>
                )}
              </div>
            </div>
          </div>

          <div className="lesson prose mt-2 max-w-none dark:prose-invert prose-headings:tracking-tight prose-a:underline-offset-2">
            <Content />
          </div>

          <div className="mt-12 flex flex-col gap-6 border-t border-line pt-6">
            <MarkComplete slug={slug} />
            <nav className="grid gap-3 sm:grid-cols-2" aria-label="More modules">
              {prev ? (
                <Link
                  href={`/learn/${prev.slug}`}
                  className="group rounded-lg border border-line bg-panel p-4 hover:border-accent"
                >
                  <div className="font-mono text-[11px] uppercase tracking-wider text-muted">← Previous module</div>
                  <div className="mt-1 font-medium leading-snug group-hover:text-accent">{prev.title}</div>
                </Link>
              ) : (
                <span />
              )}
              {next && (
                <Link
                  href={`/learn/${next.slug}`}
                  className="group rounded-lg border border-line bg-panel p-4 text-right hover:border-accent"
                >
                  <div className="font-mono text-[11px] uppercase tracking-wider text-muted">Next module →</div>
                  <div className="mt-1 font-medium leading-snug group-hover:text-accent">{next.title}</div>
                </Link>
              )}
            </nav>
          </div>
        </article>

        <aside className="sticky top-20 hidden h-fit xl:block">
          <TocRail />
        </aside>
      </div>
    </div>
  );
}
