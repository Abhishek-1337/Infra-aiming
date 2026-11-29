"use client";

import Link from "next/link";
import { lessons } from "@/lib/curriculum";
import { isLessonDone, useProgress } from "@/lib/progress";

export function ProgressPill() {
  const { progress } = useProgress();
  const done = lessons.filter((l) => isLessonDone(progress, l.id)).length;
  return (
    <Link href="/learn" className="hidden rounded-md border border-line px-2 py-1 font-mono text-xs sm:block hover:bg-panel-2">
      {done}/{lessons.length} lessons
    </Link>
  );
}
