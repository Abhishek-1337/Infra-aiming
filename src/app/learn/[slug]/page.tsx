import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getModule, getNeighbors, modules, phases } from "@/lib/modules";
import { MarkComplete, ModuleDot } from "@/components/site/ModuleStatus";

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

  return (
    <div className="mx-auto flex max-w-7xl gap-10 px-4 py-8">
      <aside className="sticky top-20 hidden h-[calc(100vh-6rem)] w-64 shrink-0 overflow-y-auto pr-2 lg:block">
        {phases.map((p) => (
          <div key={p.id} className="mb-5">
            <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">{p.title}</div>
            <ul>
              {modules
                .filter((m) => m.phase === p.id)
                .map((m) => (
                  <li key={m.slug}>
                    <Link
                      href={`/learn/${m.slug}`}
                      className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-sm ${
                        m.slug === slug ? "bg-panel-2 font-semibold" : "text-muted hover:text-fg"
                      }`}
                    >
                      <ModuleDot slug={m.slug} />
                      <span className="font-mono text-[11px] text-muted">{String(m.num).padStart(2, "0")}</span>
                      <span className="truncate">{m.title.split(":")[0]}</span>
                    </Link>
                  </li>
                ))}
            </ul>
          </div>
        ))}
      </aside>

      <article className="min-w-0 flex-1">
        <div className="mb-8 border-b border-line pb-6">
          <div className="font-mono text-xs uppercase tracking-wider text-muted">
            {phase.title} · Module {String(mod.num).padStart(2, "0")} · {mod.duration}
          </div>
          <h1 className="mt-2 text-3xl font-bold tracking-tight md:text-4xl">{mod.title}</h1>
          <p className="mt-3 max-w-3xl text-lg text-muted">{mod.summary}</p>
          <div className="mt-5 grid gap-4 md:grid-cols-2">
            <div className="rounded-md border border-line bg-panel p-4">
              <div className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">After this you can</div>
              <ul className="space-y-1 text-sm">
                {mod.outcomes.map((o) => (
                  <li key={o} className="flex gap-2">
                    <span className="text-accent">→</span>
                    {o}
                  </li>
                ))}
              </ul>
            </div>
            <div className="rounded-md border border-line bg-panel p-4">
              <div className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">Tools you&apos;ll touch</div>
              <div className="flex flex-wrap gap-1.5">
                {mod.tools.map((t) => (
                  <span key={t} className="rounded border border-line bg-panel-2 px-2 py-0.5 font-mono text-xs">
                    {t}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="lesson prose max-w-3xl dark:prose-invert prose-headings:tracking-tight prose-a:underline-offset-2">
          <Content />
        </div>

        <div className="mt-12 flex max-w-3xl flex-col gap-6 border-t border-line pt-6">
          <MarkComplete slug={slug} />
          <div className="grid gap-3 sm:grid-cols-2">
            {prev ? (
              <Link href={`/learn/${prev.slug}`} className="rounded-md border border-line p-4 hover:bg-panel">
                <div className="font-mono text-[11px] uppercase text-muted">← Previous</div>
                <div className="font-medium">{prev.title}</div>
              </Link>
            ) : (
              <span />
            )}
            {next && (
              <Link href={`/learn/${next.slug}`} className="rounded-md border border-line p-4 text-right hover:bg-panel">
                <div className="font-mono text-[11px] uppercase text-muted">Next →</div>
                <div className="font-medium">{next.title}</div>
              </Link>
            )}
          </div>
        </div>
      </article>
    </div>
  );
}
