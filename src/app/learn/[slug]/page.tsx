import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getModule, getNeighbors, modules, phases } from "@/lib/modules";
import {
  formatMinutes,
  getLesson,
  kindLabel,
  lessonCode,
  lessonHref,
  lessonsOf,
  totalMinutes,
  tracks,
} from "@/lib/curriculum";
import { DoneCount, LessonDot } from "@/components/site/ModuleStatus";

export function generateStaticParams() {
  return modules.map((m) => ({ slug: m.slug }));
}

export const dynamicParams = false;

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const m = getModule(slug);
  return m ? { title: m.title, description: m.summary } : {};
}

export default async function ModulePage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const mod = getModule(slug);
  if (!mod) notFound();
  const ls = lessonsOf(slug);
  const { prev, next } = getNeighbors(slug);
  const phaseIndex = phases.findIndex((p) => p.id === mod.phase);
  const phase = phases[phaseIndex];
  const ids = new Set(ls.map((l) => l.id));
  // lessons outside this module that this module's lessons build on
  const external = [...new Set(ls.flatMap((l) => l.requires).filter((r) => !ids.has(r)))]
    .map((r) => getLesson(r)!)
    .filter(Boolean);
  const inTracks = tracks.filter((t) => t.id !== "full" && t.lessons.some((id) => ids.has(id)));

  return (
    <div className="mx-auto max-w-4xl px-4 py-10">
      <nav aria-label="Breadcrumb" className="font-mono text-xs uppercase tracking-wider text-muted">
        <Link href="/learn" className="hover:text-fg hover:underline">
          All lessons
        </Link>
        <span aria-hidden> / </span>
        Phase {phaseIndex + 1} · {phase.title.replace(/^Phase \d+ · /, "")}
      </nav>
      <h1 className="mt-3 text-3xl font-bold leading-tight tracking-tight md:text-[2.75rem] md:leading-[1.1]">
        <span className="mr-2 font-mono text-[0.55em] font-medium text-muted">Module {String(mod.num).padStart(2, "0")}</span>
        <br className="sm:hidden" />
        {mod.title}
      </h1>
      <p className="mt-4 text-xl leading-relaxed text-muted">{mod.summary}</p>
      <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-xs text-muted">
        <span>{ls.length} lessons</span>
        <span>~{formatMinutes(totalMinutes(ls))}</span>
        <DoneCount ids={ls.map((l) => l.id)} suffix=" done" />
      </div>
      <div className="mt-6">
        <Link href={lessonHref(ls[0])} className="inline-block rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90">
          Start lesson 1 →
        </Link>
      </div>

      <div className="mt-10 rounded-lg border border-line bg-panel">
        <div className="grid gap-6 p-5 md:grid-cols-[1.2fr_1fr] md:p-6">
          <div>
            <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
              By the end you can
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
            <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">Tools you&apos;ll touch</div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {mod.tools.map((t) => (
                <span key={t} className="rounded border border-line bg-panel-2 px-2 py-0.5 font-mono text-xs">
                  {t}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="mt-8 grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-line p-4">
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">Builds on</div>
          {external.length === 0 ? (
            <p className="mt-2 text-sm">Nothing. You can start this module cold.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-sm">
              {external.map((r) => (
                <li key={r.id}>
                  <Link href={lessonHref(r)} className="hover:text-accent hover:underline">
                    <span className="font-mono text-xs text-muted">{lessonCode(r)}</span> {r.title}
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="rounded-lg border border-line p-4">
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">Appears in tracks</div>
          {inTracks.length === 0 ? (
            <p className="mt-2 text-sm">Only the full course.</p>
          ) : (
            <ul className="mt-2 flex flex-wrap gap-1.5 text-sm">
              {inTracks.map((t) => (
                <li key={t.id}>
                  <Link href={`/tracks/${t.id}`} className="inline-block rounded border border-line px-2 py-0.5 hover:border-accent">
                    {t.title}
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <h2 className="mt-12 text-2xl font-bold tracking-tight">Lessons</h2>
      <ol className="mt-4 divide-y divide-line overflow-hidden rounded-lg border border-line bg-panel">
        {ls.map((l) => (
          <li key={l.id}>
            <Link href={lessonHref(l)} className="group flex items-start gap-3 px-4 py-3.5 hover:bg-panel-2">
              <span className="mt-1.5">
                <LessonDot id={l.id} />
              </span>
              <span className="w-9 shrink-0 pt-0.5 font-mono text-xs text-muted">{lessonCode(l)}</span>
              <span className="min-w-0 flex-1">
                <span className="block font-medium leading-snug group-hover:text-accent">{l.title}</span>
                <span className="mt-0.5 block text-sm text-muted">{l.summary}</span>
              </span>
              <span className="hidden shrink-0 flex-col items-end gap-1 pt-0.5 font-mono text-xs text-muted sm:flex">
                <span>{kindLabel[l.kind]}</span>
                <span>{formatMinutes(l.minutes)}</span>
              </span>
            </Link>
          </li>
        ))}
      </ol>

      <nav className="mt-10 grid gap-3 sm:grid-cols-2" aria-label="Neighbouring modules">
        {prev ? (
          <Link href={`/learn/${prev.slug}`} className="group rounded-lg border border-line bg-panel p-4 hover:border-accent">
            <div className="font-mono text-[11px] uppercase tracking-wider text-muted">← Previous module</div>
            <div className="mt-1 font-medium leading-snug group-hover:text-accent">{prev.title}</div>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link href={`/learn/${next.slug}`} className="group rounded-lg border border-line bg-panel p-4 text-right hover:border-accent">
            <div className="font-mono text-[11px] uppercase tracking-wider text-muted">Next module →</div>
            <div className="mt-1 font-medium leading-snug group-hover:text-accent">{next.title}</div>
          </Link>
        )}
      </nav>
    </div>
  );
}
