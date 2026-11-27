import type { Metadata } from "next";
import Link from "next/link";
import Content from "@/content/project.mdx";

export const metadata: Metadata = {
  title: "tinyserve: the running project",
  description: "Build a small LLM inference engine from scratch, then profile, scale, deploy and secure it across the guide.",
};

export default function ProjectPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-warn">The running project</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">tinyserve: build an inference engine, then run it like production</h1>
      <p className="mt-3 text-lg text-muted">
        One project that grows with you from module 03 to the capstone. Every concept gets applied to code you wrote.
      </p>
      <div className="mt-4">
        <Link href="/learn/build-engine-core" className="inline-block rounded-md bg-fg px-4 py-2 text-sm font-semibold text-bg hover:opacity-90">
          Start building in module 07 →
        </Link>
      </div>
      <div className="lesson prose mt-10 max-w-none dark:prose-invert prose-headings:tracking-tight">
        <Content />
      </div>
    </div>
  );
}
