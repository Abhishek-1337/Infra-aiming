"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { formatMinutes, kindLabel, lessonCode, lessonHref, lessons, totalMinutes, tracks, type LessonKind } from "@/lib/curriculum";
import { modules, phases } from "@/lib/modules";
import { isLessonDone, useProgress } from "@/lib/progress";
import { LessonDot } from "./ModuleStatus";

const kinds: (LessonKind | "all")[] = ["all", "concept", "lab", "build", "review"];
const field =
  "rounded-md border border-line bg-panel px-2.5 py-1.5 text-sm focus:border-accent focus:outline-none";

export function LessonCatalog() {
  const { progress } = useProgress();
  const [track, setTrack] = useState("all");
  const [kind, setKind] = useState<LessonKind | "all">("all");
  const [status, setStatus] = useState<"all" | "todo" | "done">("all");
  const [q, setQ] = useState("");

  const shown = useMemo(() => {
    const t = tracks.find((x) => x.id === track);
    const inTrack = t ? new Set(t.lessons) : undefined;
    const needle = q.trim().toLowerCase();
    return lessons.filter((l) => {
      if (inTrack && !inTrack.has(l.id)) return false;
      if (kind !== "all" && l.kind !== kind) return false;
      const done = isLessonDone(progress, l.id);
      if (status === "done" && !done) return false;
      if (status === "todo" && done) return false;
      if (needle) {
        const m = modules.find((x) => x.slug === l.module)!;
        const hay = `${l.title} ${l.summary} ${m.title} ${m.tools.join(" ")}`.toLowerCase();
        if (!needle.split(/\s+/).every((w) => hay.includes(w))) return false;
      }
      return true;
    });
  }, [track, kind, status, q, progress]);

  return (
    <div>
      <div className="sticky top-14 z-20 -mx-4 border-b border-line bg-bg/95 px-4 py-3 backdrop-blur">
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="search"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search lessons, tools…"
            aria-label="Search lessons"
            className={`${field} min-w-0 flex-1 basis-48`}
          />
          <select value={track} onChange={(e) => setTrack(e.target.value)} aria-label="Track" className={field}>
            <option value="all">All tracks</option>
            {tracks
              .filter((t) => t.id !== "full")
              .map((t) => (
                <option key={t.id} value={t.id}>
                  {t.title}
                </option>
              ))}
          </select>
          <select value={kind} onChange={(e) => setKind(e.target.value as LessonKind | "all")} aria-label="Lesson type" className={field}>
            {kinds.map((k) => (
              <option key={k} value={k}>
                {k === "all" ? "All types" : kindLabel[k]}
              </option>
            ))}
          </select>
          <select value={status} onChange={(e) => setStatus(e.target.value as "all" | "todo" | "done")} aria-label="Progress" className={field}>
            <option value="all">All progress</option>
            <option value="todo">Not done</option>
            <option value="done">Done</option>
          </select>
        </div>
        <div className="mt-2 font-mono text-xs text-muted">
          {shown.length} lessons · ~{formatMinutes(totalMinutes(shown))}
        </div>
      </div>

      {shown.length === 0 && <p className="mt-10 text-muted">No lessons match. Try clearing a filter.</p>}

      <div className="mt-6 space-y-10">
        {phases.map((p, pi) => {
          const mods = modules.filter((m) => m.phase === p.id && shown.some((l) => l.module === m.slug));
          if (mods.length === 0) return null;
          return (
            <section key={p.id}>
              <h2 className="font-mono text-xs font-semibold uppercase tracking-widest text-muted">
                Phase {pi + 1} · {p.title.replace(/^Phase \d+ · /, "")}
              </h2>
              <div className="mt-3 space-y-5">
                {mods.map((m) => (
                  <div key={m.slug}>
                    <Link href={`/learn/${m.slug}`} className="font-semibold hover:text-accent hover:underline">
                      <span className="mr-2 font-mono text-xs text-muted">{String(m.num).padStart(2, "0")}</span>
                      {m.title}
                    </Link>
                    <ul className="mt-2 divide-y divide-line overflow-hidden rounded-lg border border-line bg-panel">
                      {shown
                        .filter((l) => l.module === m.slug)
                        .map((l) => (
                          <li key={l.id}>
                            <Link href={lessonHref(l)} className="group flex items-center gap-3 px-4 py-2.5 hover:bg-panel-2">
                              <LessonDot id={l.id} />
                              <span className="w-10 shrink-0 font-mono text-xs text-muted">{lessonCode(l)}</span>
                              <span className="min-w-0 flex-1 truncate group-hover:text-accent">{l.title}</span>
                              <span className="hidden w-16 shrink-0 font-mono text-xs text-muted sm:inline">{kindLabel[l.kind]}</span>
                              <span className="w-12 shrink-0 text-right font-mono text-xs text-muted">{formatMinutes(l.minutes)}</span>
                            </Link>
                          </li>
                        ))}
                    </ul>
                  </div>
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}
