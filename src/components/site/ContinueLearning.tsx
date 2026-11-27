"use client";

import Link from "next/link";
import { modules } from "@/lib/modules";
import { useProgress } from "@/lib/progress";

/** Course-home banner: resume the first unfinished module, or start at the beginning. */
export function ContinueLearning() {
  const { progress } = useProgress();
  const doneCount = modules.filter((m) => progress.modules[m.slug]).length;
  const next = modules.find((m) => !progress.modules[m.slug]) ?? modules[0];
  const started = doneCount > 0;

  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 rounded-lg border border-line bg-panel p-5">
      <div className="min-w-0 flex-1">
        <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
          {started ? `Your progress · ${doneCount} of ${modules.length} modules` : "Your progress · not started yet"}
        </div>
        <div className="mt-1 truncate font-semibold">
          {started ? (
            <>
              Up next:{" "}
              <span className="font-mono text-sm text-muted">{String(next.num).padStart(2, "0")}</span> ·{" "}
              {next.title}
            </>
          ) : (
            "Start with the map of the whole field"
          )}
        </div>
        {started && (
          <div className="mt-2 h-1.5 w-full max-w-md overflow-hidden rounded-full bg-panel-2">
            <div className="h-full rounded-full bg-accent" style={{ width: `${(doneCount / modules.length) * 100}%` }} />
          </div>
        )}
      </div>
      <Link
        href={`/learn/${next.slug}`}
        className="shrink-0 rounded-md bg-fg px-5 py-2.5 font-semibold text-bg hover:opacity-90"
      >
        {started ? "Continue →" : "Start at module 00 →"}
      </Link>
    </div>
  );
}
