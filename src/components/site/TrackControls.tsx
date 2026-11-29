"use client";

import { useRouter } from "next/navigation";
import { getTrack, lessonHref, trackLessons } from "@/lib/curriculum";
import { isLessonDone, useProgress } from "@/lib/progress";

/** Follow a track: makes prev/next on lesson pages walk this track, then jumps to the next unfinished lesson. */
export function FollowTrack({ id }: { id: string }) {
  const { progress, setTrack } = useProgress();
  const router = useRouter();
  const track = getTrack(id)!;
  const ls = trackLessons(track);
  const next = ls.find((l) => !isLessonDone(progress, l.id)) ?? ls[0];
  const following = progress.track === id;
  const started = ls.some((l) => isLessonDone(progress, l.id));
  return (
    <div className="flex flex-wrap items-center gap-3">
      <button
        type="button"
        onClick={() => {
          setTrack(id);
          router.push(lessonHref(next));
        }}
        className="rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90"
      >
        {following && started ? "Continue track →" : started ? "Follow & continue →" : "Follow this track →"}
      </button>
      {following ? (
        <button type="button" onClick={() => setTrack(undefined)} className="text-sm text-muted hover:text-fg">
          ✓ Following · stop
        </button>
      ) : (
        <span className="text-sm text-muted">Lesson pages will step through this track.</span>
      )}
    </div>
  );
}

export function TrackProgressBar({ id }: { id: string }) {
  const { progress } = useProgress();
  const ls = trackLessons(getTrack(id)!);
  const done = ls.filter((l) => isLessonDone(progress, l.id)).length;
  return (
    <div className="flex items-center gap-3">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-panel-2">
        <div className="h-full rounded-full bg-accent transition-all" style={{ width: `${(done / ls.length) * 100}%` }} />
      </div>
      <span className="shrink-0 font-mono text-xs text-muted">
        {done}/{ls.length}
      </span>
    </div>
  );
}

export function FollowingBadge({ id }: { id: string }) {
  const { progress } = useProgress();
  if (progress.track !== id) return null;
  return (
    <span className="rounded bg-accent px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-white dark:text-black">
      Following
    </span>
  );
}

