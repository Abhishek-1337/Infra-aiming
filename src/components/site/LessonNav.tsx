"use client";

import Link from "next/link";
import {
  getLesson,
  getTrack,
  kindLabel,
  lessonCode,
  lessonHref,
  lessons,
  lessonsOf,
  trackLessons,
  tracksWith,
  type Lesson,
} from "@/lib/curriculum";
import { modules, phases } from "@/lib/modules";
import { isLessonDone, useProgress } from "@/lib/progress";
import { LessonDot, MarkLessonComplete, ModuleDot } from "./ModuleStatus";

/**
 * Where am I, and what's next? If the learner follows a track that contains this lesson,
 * prev/next walk the track; otherwise they walk the course order.
 */
function useLessonContext(lessonId: string) {
  const { progress, setTrack } = useProgress();
  const track = progress.track ? getTrack(progress.track) : undefined;
  const inTrack = !!track && track.lessons.includes(lessonId);
  const list: Lesson[] = inTrack ? trackLessons(track!) : lessons;
  const i = list.findIndex((l) => l.id === lessonId);
  return {
    progress,
    setTrack,
    track: inTrack ? track : undefined,
    /** a track is active but this lesson isn't in it */
    offTrack: !!track && !inTrack ? track : undefined,
    list,
    index: i,
    prev: i > 0 ? list[i - 1] : undefined,
    next: i >= 0 && i < list.length - 1 ? list[i + 1] : undefined,
  };
}

export function TrackBanner({ lessonId }: { lessonId: string }) {
  const { track, offTrack, list, index, setTrack } = useLessonContext(lessonId);
  const also = tracksWith(lessonId);
  if (track) {
    return (
      <div className="mb-6 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-accent/40 bg-accent-soft px-3 py-2 text-sm">
        <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-accent">Track</span>
        <Link href={`/tracks/${track.id}`} className="font-medium hover:underline">
          {track.title}
        </Link>
        <span className="font-mono text-xs text-muted">
          lesson {index + 1} of {list.length}
        </span>
        <button type="button" onClick={() => setTrack(undefined)} className="ml-auto text-xs text-muted hover:text-fg">
          leave track
        </button>
      </div>
    );
  }
  if (offTrack) {
    return (
      <div className="mb-6 rounded-md border border-line bg-panel px-3 py-2 text-sm text-muted">
        This lesson is a side trip from your track{" "}
        <Link href={`/tracks/${offTrack.id}`} className="font-medium text-fg hover:underline">
          {offTrack.title}
        </Link>
        . Prev/next follow the full course order here.
      </div>
    );
  }
  if (also.length === 0) return null;
  return (
    <div className="mb-6 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-xs text-muted">
      <span>Part of:</span>
      {also.map((t) => (
        <Link key={t.id} href={`/tracks/${t.id}`} className="rounded border border-line px-1.5 py-0.5 hover:border-accent hover:text-fg">
          {t.title}
        </Link>
      ))}
    </div>
  );
}

export function LessonSidebar({ lessonId }: { lessonId: string }) {
  const { track, list } = useLessonContext(lessonId);
  const current = getLesson(lessonId)!;

  if (track) {
    const groups: { module: string; items: Lesson[] }[] = [];
    for (const l of list) {
      const g = groups.at(-1);
      if (g && g.module === l.module) g.items.push(l);
      else groups.push({ module: l.module, items: [l] });
    }
    return (
      <nav aria-label="Track lessons">
        <Link href={`/tracks/${track.id}`} className="mb-4 block text-sm font-semibold leading-snug hover:text-accent">
          {track.title}
        </Link>
        {groups.map((g, gi) => {
          const mod = modules.find((m) => m.slug === g.module)!;
          return (
            <div key={`${g.module}-${gi}`} className="mb-4">
              <div className="mb-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                {String(mod.num).padStart(2, "0")} · {mod.title.split(":")[0]}
              </div>
              <LessonLinks items={g.items} currentId={lessonId} />
            </div>
          );
        })}
      </nav>
    );
  }

  return (
    <nav aria-label="Curriculum">
      {phases.map((p, pi) => (
        <div key={p.id} className="mb-5">
          <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
            {pi + 1} · {p.title.replace(/^Phase \d+ · /, "")}
          </div>
          <ul className="space-y-0.5">
            {modules
              .filter((m) => m.phase === p.id)
              .map((m) => {
                const open = m.slug === current.module;
                return (
                  <li key={m.slug}>
                    <Link
                      href={`/learn/${m.slug}`}
                      className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-sm ${
                        open ? "font-semibold" : "text-muted hover:bg-panel-2 hover:text-fg"
                      }`}
                    >
                      <ModuleDot slug={m.slug} />
                      <span className="font-mono text-[11px] text-muted">{String(m.num).padStart(2, "0")}</span>
                      <span className="truncate">{m.title.split(":")[0]}</span>
                    </Link>
                    {open && (
                      <div className="mb-2 ml-4 border-l border-line pl-2">
                        <LessonLinks items={lessonsOf(m.slug)} currentId={lessonId} />
                      </div>
                    )}
                  </li>
                );
              })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

function LessonLinks({ items, currentId }: { items: Lesson[]; currentId: string }) {
  return (
    <ul className="space-y-0.5">
      {items.map((l) => {
        const current = l.id === currentId;
        return (
          <li key={l.id}>
            <Link
              href={lessonHref(l)}
              aria-current={current ? "page" : undefined}
              className={`flex items-start gap-2 rounded-md px-2 py-1 text-[13px] leading-snug ${
                current
                  ? "border-l-2 border-accent bg-panel-2 font-semibold"
                  : "border-l-2 border-transparent text-muted hover:bg-panel-2 hover:text-fg"
              }`}
            >
              <span className="mt-1">
                <LessonDot id={l.id} />
              </span>
              <span>{l.title}</span>
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

/** "Before this lesson" box: prerequisites with their done state. */
export function Prerequisites({ lessonId }: { lessonId: string }) {
  const { progress } = useProgress();
  const l = getLesson(lessonId)!;
  const reqs = l.requires.map((id) => getLesson(id)!).filter(Boolean);
  if (reqs.length === 0) {
    return (
      <p className="mt-6 text-sm text-muted">
        <span className="font-mono text-[11px] font-semibold uppercase tracking-wider">Prerequisites</span> · none. You
        can start here.
      </p>
    );
  }
  const missing = reqs.filter((r) => !isLessonDone(progress, r.id)).length;
  return (
    <div className="mt-6 rounded-lg border border-line bg-panel px-4 py-3">
      <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
        Before this lesson {missing === 0 ? "· all done ✓" : "· skip any you already know"}
      </div>
      <ul className="mt-2 space-y-1 text-sm">
        {reqs.map((r) => (
          <li key={r.id} className="flex items-start gap-2">
            <span className="mt-1.5">
              <LessonDot id={r.id} />
            </span>
            <Link href={lessonHref(r)} className="hover:text-accent hover:underline">
              <span className="font-mono text-xs text-muted">{lessonCode(r)}</span> {r.title}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function LessonFooterNav({ lessonId }: { lessonId: string }) {
  const { prev, next, track } = useLessonContext(lessonId);
  const unit = track ? "in track" : "lesson";
  return (
    <div className="mt-12 flex flex-col gap-6 border-t border-line pt-6">
      <MarkLessonComplete id={lessonId} nextHref={next && lessonHref(next)} nextTitle={next?.title} />
      <nav className="grid gap-3 sm:grid-cols-2" aria-label="More lessons">
        {prev ? (
          <Link href={lessonHref(prev)} className="group rounded-lg border border-line bg-panel p-4 hover:border-accent">
            <div className="font-mono text-[11px] uppercase tracking-wider text-muted">
              ← Previous {unit} · {lessonCode(prev)}
            </div>
            <div className="mt-1 font-medium leading-snug group-hover:text-accent">{prev.title}</div>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link href={lessonHref(next)} className="group rounded-lg border border-line bg-panel p-4 text-right hover:border-accent">
            <div className="font-mono text-[11px] uppercase tracking-wider text-muted">
              Next {unit} · {lessonCode(next)} · {kindLabel[next.kind]} →
            </div>
            <div className="mt-1 font-medium leading-snug group-hover:text-accent">{next.title}</div>
          </Link>
        )}
      </nav>
    </div>
  );
}
