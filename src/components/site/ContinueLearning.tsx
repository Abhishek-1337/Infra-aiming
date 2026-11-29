"use client";

import Link from "next/link";
import { getTrack, lessonCode, lessonHref, lessons, trackLessons } from "@/lib/curriculum";
import { isLessonDone, useProgress } from "@/lib/progress";

/** Course-home banner: resume the followed track (or the course), or point at the tracks. */
export function ContinueLearning() {
  const { progress } = useProgress();
  const track = progress.track ? getTrack(progress.track) : undefined;
  const list = track ? trackLessons(track) : lessons;
  const doneCount = list.filter((l) => isLessonDone(progress, l.id)).length;
  const next = list.find((l) => !isLessonDone(progress, l.id)) ?? list[0];
  const started = doneCount > 0 || !!track;

  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 rounded-lg border border-line bg-panel p-5">
      <div className="min-w-0 flex-1">
        <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
          {track ? `Track · ${track.title}` : "Your progress"} ·{" "}
          {started ? `${doneCount} of ${list.length} lessons` : "not started yet"}
        </div>
        <div className="mt-1 truncate font-semibold">
          {started ? (
            <>
              Up next: <span className="font-mono text-sm text-muted">{lessonCode(next)}</span> · {next.title}
            </>
          ) : (
            "Pick a track below, or start with the map of the whole field"
          )}
        </div>
        {started && (
          <div className="mt-2 h-1.5 w-full max-w-md overflow-hidden rounded-full bg-panel-2">
            <div className="h-full rounded-full bg-accent" style={{ width: `${(doneCount / list.length) * 100}%` }} />
          </div>
        )}
      </div>
      <Link href={lessonHref(next)} className="shrink-0 rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90">
        {started ? "Continue →" : "Start lesson 00.1 →"}
      </Link>
    </div>
  );
}
