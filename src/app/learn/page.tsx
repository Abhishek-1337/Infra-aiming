import type { Metadata } from "next";
import Link from "next/link";
import { lessons } from "@/lib/curriculum";
import { modules } from "@/lib/modules";
import { LessonCatalog } from "@/components/site/LessonCatalog";

export const metadata: Metadata = {
  title: "All lessons",
  description: "Every lesson in the field guide, filterable by track, type and progress.",
};

export default function LessonsIndex() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-muted">Lesson index</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">All {lessons.length} lessons</h1>
      <p className="mt-3 max-w-3xl text-lg text-muted">
        {modules.length} modules, cut into lessons you can finish in one sitting. Each lesson says what it builds on,
        so you can open any of them directly. Not sure where to begin?{" "}
        <Link href="/tracks" className="text-accent hover:underline">
          Pick a track
        </Link>
        .
      </p>
      <div className="mt-6">
        <LessonCatalog />
      </div>
    </div>
  );
}
