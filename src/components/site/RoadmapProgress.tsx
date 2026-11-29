"use client";

import { lessons } from "@/lib/curriculum";
import { modules } from "@/lib/modules";
import { isLessonDone, useProgress } from "@/lib/progress";

export function RoadmapProgress() {
  const { progress, reset } = useProgress();
  const done = lessons.filter((l) => isLessonDone(progress, l.id)).length;
  const modulesDone = modules.filter((m) => lessons.filter((l) => l.module === m.slug).every((l) => isLessonDone(progress, l.id))).length;
  const labs = Object.values(progress.labs).filter(Boolean).length;
  const quizzes = Object.values(progress.quizzes);
  const pct = Math.round((done / lessons.length) * 100);
  return (
    <div className="mt-8 rounded-lg border border-line bg-panel p-5">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
        <span>
          <b className="font-mono">{done}</b>/{lessons.length} lessons
        </span>
        <span>
          <b className="font-mono">{modulesDone}</b>/{modules.length} modules
        </span>
        <span>
          <b className="font-mono">{labs}</b> labs done
        </span>
        <span>
          <b className="font-mono">{quizzes.length}</b> quizzes taken
          {quizzes.length > 0 && (
            <span className="text-muted">
              {" "}
              (avg {Math.round((quizzes.reduce((a, q) => a + q.score / q.total, 0) / quizzes.length) * 100)}%)
            </span>
          )}
        </span>
        <button
          type="button"
          onClick={() => {
            if (window.confirm("Reset all progress, quiz scores and notes saved in this browser?")) reset();
          }}
          className="ml-auto text-xs text-muted underline-offset-2 hover:underline"
        >
          reset progress
        </button>
      </div>
      <div className="mt-3 h-2 overflow-hidden rounded-full bg-panel-2">
        <div className="h-full bg-accent transition-all" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}
