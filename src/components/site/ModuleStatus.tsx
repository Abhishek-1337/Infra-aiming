"use client";

import { useProgress } from "@/lib/progress";

export function ModuleDot({ slug }: { slug: string }) {
  const { progress } = useProgress();
  const done = !!progress.modules[slug];
  return (
    <span
      aria-label={done ? "completed" : "not completed"}
      className={`inline-block h-2.5 w-2.5 shrink-0 rounded-full border ${done ? "border-accent bg-accent" : "border-muted"}`}
    />
  );
}

export function MarkComplete({ slug }: { slug: string }) {
  const { progress, setModule } = useProgress();
  const done = !!progress.modules[slug];
  return (
    <button
      type="button"
      onClick={() => setModule(slug, !done)}
      className={`rounded-md px-4 py-2 text-sm font-semibold transition-colors ${
        done ? "border border-accent bg-accent-soft text-accent" : "bg-fg text-bg hover:opacity-90"
      }`}
    >
      {done ? "✓ Module complete" : "Mark module complete"}
    </button>
  );
}
