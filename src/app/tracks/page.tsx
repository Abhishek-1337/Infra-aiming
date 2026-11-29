import type { Metadata } from "next";
import Link from "next/link";
import { formatMinutes, totalMinutes, trackLessons, tracks } from "@/lib/curriculum";
import { modules } from "@/lib/modules";
import { FollowingBadge, TrackProgressBar } from "@/components/site/TrackControls";

export const metadata: Metadata = {
  title: "Tracks",
  description: "Goal-based paths through the field guide. Pick what you want to be able to do; skip the rest.",
};

export default function TracksPage() {
  const goalTracks = tracks.filter((t) => t.id !== "full");
  const full = tracks.find((t) => t.id === "full")!;
  return (
    <div className="mx-auto max-w-5xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-muted">Tracks</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">Start from your goal, not from page one</h1>
      <p className="mt-3 max-w-3xl text-lg text-muted">
        Every lesson is small and lists exactly what it builds on. A track strings together only the lessons one goal
        needs. Want to deploy and monitor AI apps? You never have to touch CUDA. Prefer to wander? Every lesson is
        also open on its own from the <Link href="/learn" className="text-accent hover:underline">lesson index</Link>.
      </p>

      <div className="mt-10 grid gap-4 md:grid-cols-2">
        {goalTracks.map((t) => {
          const ls = trackLessons(t);
          const mods = new Set(ls.map((l) => l.module)).size;
          return (
            <Link
              key={t.id}
              href={`/tracks/${t.id}`}
              className="group flex flex-col rounded-lg border border-line bg-panel p-5 hover:border-accent"
            >
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-semibold leading-snug group-hover:text-accent">{t.title}</h2>
                <FollowingBadge id={t.id} />
              </div>
              <p className="mt-1 text-sm text-muted">{t.forWho}</p>
              <p className="mt-3 text-sm leading-relaxed">{t.outcome}</p>
              {t.skips && (
                <p className="mt-2 text-xs text-muted">
                  <span className="font-semibold">Skips:</span> {t.skips}
                </p>
              )}
              <div className="mt-auto pt-4">
                <div className="mb-2 flex gap-4 font-mono text-xs text-muted">
                  <span>{ls.length} lessons</span>
                  <span>{mods} modules</span>
                  <span>~{formatMinutes(totalMinutes(ls))}</span>
                </div>
                <TrackProgressBar id={t.id} />
              </div>
            </Link>
          );
        })}
      </div>

      <Link
        href={`/tracks/${full.id}`}
        className="group mt-6 block rounded-lg border border-dashed border-line p-5 hover:border-accent"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold group-hover:text-accent">{full.title}</h2>
          <span className="font-mono text-xs text-muted">
            {full.lessons.length} lessons · {modules.length} modules · ~{formatMinutes(totalMinutes(trackLessons(full)))}
          </span>
        </div>
        <p className="mt-1 text-sm text-muted">{full.outcome}</p>
      </Link>
    </div>
  );
}
