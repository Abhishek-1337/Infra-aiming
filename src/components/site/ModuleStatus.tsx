"use client";

import Link from "next/link";
import { lessonsOf } from "@/lib/curriculum";
import { isLessonDone, useProgress } from "@/lib/progress";

/** Empty, half or full dot for a single lesson or a set of lessons. */
function Dot({ done, total, label }: { done: number; total: number; label: string }) {
  const full = total > 0 && done === total;
  const part = done > 0 && !full;
  return (
    <span
      aria-label={label}
      title={total > 1 ? `${done}/${total} lessons done` : undefined}
      className={`relative inline-block h-2.5 w-2.5 shrink-0 overflow-hidden rounded-full border ${
        full ? "border-accent bg-accent" : part ? "border-accent" : "border-muted"
      }`}
    >
      {part && <span className="absolute inset-y-0 left-0 bg-accent" style={{ width: `${(done / total) * 100}%` }} />}
    </span>
  );
}

export function LessonDot({ id }: { id: string }) {
  const { progress } = useProgress();
  const done = isLessonDone(progress, id);
  return <Dot done={done ? 1 : 0} total={1} label={done ? "completed" : "not completed"} />;
}

export function ModuleDot({ slug }: { slug: string }) {
  const { progress } = useProgress();
  const ls = lessonsOf(slug);
  const done = ls.filter((l) => isLessonDone(progress, l.id)).length;
  return <Dot done={done} total={ls.length} label={`${done} of ${ls.length} lessons completed`} />;
}

/** "3/5" counter for a module or track. */
export function DoneCount({ ids, suffix = "" }: { ids: string[]; suffix?: string }) {
  const { progress } = useProgress();
  const done = ids.filter((id) => isLessonDone(progress, id)).length;
  return (
    <span className="font-mono text-xs text-muted">
      {done}/{ids.length}
      {suffix}
    </span>
  );
}

export function MarkLessonComplete({ id, nextHref, nextTitle }: { id: string; nextHref?: string; nextTitle?: string }) {
  const { progress, setLesson } = useProgress();
  const done = isLessonDone(progress, id);
  return (
    <div className="flex flex-wrap items-center gap-3">
      <button
        type="button"
        onClick={() => setLesson(id, !done)}
        className={`rounded-md px-4 py-2 text-sm font-semibold transition-colors ${
          done ? "border border-accent bg-accent-soft text-accent" : "bg-fg text-bg hover:opacity-90"
        }`}
      >
        {done ? "✓ Lesson complete" : "Mark lesson complete"}
      </button>
      {done && nextHref && (
        <Link href={nextHref} className="text-sm text-accent underline-offset-2 hover:underline">
          Up next: {nextTitle} →
        </Link>
      )}
    </div>
  );
}
