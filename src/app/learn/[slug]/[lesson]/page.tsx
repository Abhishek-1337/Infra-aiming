import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { formatMinutes, getLesson, kindLabel, lessonCode, lessons, lessonsOf, moduleOf, phaseOf } from "@/lib/curriculum";
import { phases } from "@/lib/modules";
import { LessonFooterNav, LessonSidebar, Prerequisites, TrackBanner } from "@/components/site/LessonNav";
import { ReadingProgress } from "@/components/site/ReadingProgress";
import { TocRail } from "@/components/site/TocRail";

type Params = { slug: string; lesson: string };

export function generateStaticParams() {
  return lessons.map((l) => ({ slug: l.module, lesson: l.slug }));
}

export const dynamicParams = false;

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { slug, lesson } = await params;
  const l = getLesson(`${slug}/${lesson}`);
  return l ? { title: l.title, description: l.summary } : {};
}

export default async function LessonPage({ params }: { params: Promise<Params> }) {
  const { slug, lesson } = await params;
  const l = getLesson(`${slug}/${lesson}`);
  if (!l) notFound();
  const { default: Content } = await import(`@/content/lessons/${slug}/${lesson}.mdx`);
  const mod = moduleOf(l);
  const phase = phaseOf(mod);
  const phaseIndex = phases.indexOf(phase);
  const siblings = lessonsOf(mod.slug);

  return (
    <div>
      <div className="sticky top-14 z-30">
        <ReadingProgress key={l.id} />
      </div>

      <div className="mx-auto grid max-w-7xl gap-10 px-4 py-8 lg:grid-cols-[16rem_minmax(0,1fr)] xl:grid-cols-[16rem_minmax(0,1fr)_11rem]">
        <aside className="sticky top-20 hidden h-[calc(100vh-6rem)] overflow-y-auto pr-2 lg:block">
          <LessonSidebar lessonId={l.id} />
        </aside>

        <article id="lesson-article" className="min-w-0 max-w-[68ch] scroll-mt-20">
          <TrackBanner lessonId={l.id} />
          <nav aria-label="Breadcrumb" className="font-mono text-xs uppercase tracking-wider text-muted">
            <span>Phase {phaseIndex + 1}</span>
            <span aria-hidden> / </span>
            <Link href={`/learn/${mod.slug}`} className="hover:text-fg hover:underline">
              Module {String(mod.num).padStart(2, "0")} · {mod.title.split(":")[0]}
            </Link>
            <span aria-hidden> / </span>
            <span>
              Lesson {l.num} of {siblings.length}
            </span>
          </nav>
          <h1 className="mt-3 text-3xl font-bold leading-tight tracking-tight md:text-[2.5rem] md:leading-[1.12]">
            <span className="mr-2 font-mono text-[0.55em] font-medium text-muted">{lessonCode(l)}</span>
            {l.title}
          </h1>
          <p className="mt-4 text-xl leading-relaxed text-muted">{l.summary}</p>
          <div className="mt-4 flex flex-wrap gap-2 font-mono text-xs">
            <span className="rounded border border-line bg-panel-2 px-2 py-0.5">{kindLabel[l.kind]}</span>
            <span className="rounded border border-line bg-panel-2 px-2 py-0.5">~{formatMinutes(l.minutes)}</span>
          </div>

          <Prerequisites lessonId={l.id} />

          <div className="lesson prose mt-2 max-w-none dark:prose-invert prose-headings:tracking-tight prose-a:underline-offset-2">
            <Content />
          </div>

          <LessonFooterNav lessonId={l.id} />
        </article>

        <aside className="sticky top-20 hidden h-fit xl:block">
          <TocRail key={l.id} />
        </aside>
      </div>
    </div>
  );
}
