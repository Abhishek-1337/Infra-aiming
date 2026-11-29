import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import {
  formatMinutes,
  getTrack,
  kindLabel,
  lessonCode,
  lessonHref,
  totalMinutes,
  trackLessons,
  tracks,
  type Lesson,
} from "@/lib/curriculum";
import { modules } from "@/lib/modules";
import { LessonDot } from "@/components/site/ModuleStatus";
import { FollowTrack, TrackProgressBar } from "@/components/site/TrackControls";

export function generateStaticParams() {
  return tracks.map((t) => ({ id: t.id }));
}

export const dynamicParams = false;

export async function generateMetadata({ params }: { params: Promise<{ id: string }> }): Promise<Metadata> {
  const { id } = await params;
  const t = getTrack(id);
  return t ? { title: t.title, description: t.outcome } : {};
}

export default async function TrackPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const t = getTrack(id);
  if (!t) notFound();
  const ls = trackLessons(t);
  const groups: { module: string; items: Lesson[] }[] = [];
  for (const l of ls) {
    const g = groups.at(-1);
    if (g && g.module === l.module) g.items.push(l);
    else groups.push({ module: l.module, items: [l] });
  }
  const labs = ls.filter((l) => l.kind === "lab" || l.kind === "build").length;
  let step = 0;

  return (
    <div className="mx-auto max-w-4xl px-4 py-10">
      <nav className="font-mono text-xs uppercase tracking-widest text-muted">
        <Link href="/tracks" className="hover:text-fg hover:underline">
          Tracks
        </Link>
      </nav>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">{t.title}</h1>
      <p className="mt-3 text-lg text-muted">{t.forWho}</p>

      <div className="mt-6 grid gap-4 rounded-lg border border-line bg-panel p-5 md:grid-cols-[1.4fr_1fr]">
        <div>
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">You&apos;ll be able to</div>
          <p className="mt-2 leading-relaxed">{t.outcome}</p>
        </div>
        <div className="border-t border-line pt-4 md:border-l md:border-t-0 md:pl-5 md:pt-0">
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">At a glance</div>
          <ul className="mt-2 space-y-1 text-sm">
            <li>
              {ls.length} lessons · {labs} hands-on
            </li>
            <li>~{formatMinutes(totalMinutes(ls))} total</li>
            {t.skips && (
              <li className="text-muted">
                <span className="font-semibold text-fg">Leaves out:</span> {t.skips}
              </li>
            )}
          </ul>
        </div>
      </div>

      <div className="mt-6 space-y-4">
        <FollowTrack id={t.id} />
        <TrackProgressBar id={t.id} />
      </div>

      <ol className="mt-10 space-y-8">
        {groups.map((g, gi) => {
          const mod = modules.find((m) => m.slug === g.module)!;
          return (
            <li key={`${g.module}-${gi}`}>
              <div className="flex flex-wrap items-baseline gap-x-3">
                <span className="font-mono text-xs text-muted">Module {String(mod.num).padStart(2, "0")}</span>
                <Link href={`/learn/${mod.slug}`} className="font-semibold hover:text-accent hover:underline">
                  {mod.title}
                </Link>
              </div>
              <ol className="mt-2 divide-y divide-line overflow-hidden rounded-lg border border-line bg-panel">
                {g.items.map((l) => {
                  step += 1;
                  return (
                    <li key={l.id}>
                      <Link href={lessonHref(l)} className="group flex items-start gap-3 px-4 py-3 hover:bg-panel-2">
                        <span className="mt-1.5">
                          <LessonDot id={l.id} />
                        </span>
                        <span className="w-6 shrink-0 pt-0.5 text-right font-mono text-xs text-muted">{step}</span>
                        <span className="min-w-0 flex-1">
                          <span className="block font-medium leading-snug group-hover:text-accent">{l.title}</span>
                          <span className="mt-0.5 block text-sm text-muted">{l.summary}</span>
                        </span>
                        <span className="hidden shrink-0 flex-col items-end gap-1 pt-0.5 font-mono text-xs text-muted sm:flex">
                          <span>
                            {lessonCode(l)} · {kindLabel[l.kind]}
                          </span>
                          <span>{formatMinutes(l.minutes)}</span>
                        </span>
                      </Link>
                    </li>
                  );
                })}
              </ol>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
