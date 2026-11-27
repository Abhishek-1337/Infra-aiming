"use client";

import Link from "next/link";
import { modules } from "@/lib/modules";
import { useProgress } from "@/lib/progress";

export function ProgressPill() {
  const { progress } = useProgress();
  const done = modules.filter((m) => progress.modules[m.slug]).length;
  return (
    <Link href="/roadmap" className="hidden rounded-md border border-line px-2 py-1 font-mono text-xs sm:block hover:bg-panel-2">
      {done}/{modules.length} modules
    </Link>
  );
}
