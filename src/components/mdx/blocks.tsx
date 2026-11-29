import Link from "next/link";
import type { ReactNode } from "react";

type CalloutKind = "info" | "tip" | "warn" | "danger";

const calloutStyle: Record<CalloutKind, { box: string; label: string }> = {
  info: { box: "border-info bg-info-soft", label: "Note" },
  tip: { box: "border-accent bg-accent-soft", label: "Tip" },
  warn: { box: "border-warn bg-warn-soft", label: "Watch out" },
  danger: { box: "border-danger bg-danger-soft", label: "Danger" },
};

export function Callout({
  type = "info",
  title,
  children,
}: {
  type?: CalloutKind;
  title?: string;
  children: ReactNode;
}) {
  const s = calloutStyle[type];
  return (
    <div className={`not-prose my-6 rounded-lg border px-4 py-3 ${s.box}`}>
      <div className="mb-1 font-mono text-xs font-semibold uppercase tracking-wider text-muted">
        {title ?? s.label}
      </div>
      <div className="lesson prose prose-sm max-w-none dark:prose-invert [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
        {children}
      </div>
    </div>
  );
}

/** "Rabbit hole" prompts that invite the learner to explore on their own. */
export function Curiosity({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div className="not-prose my-8 rounded-lg border border-dashed border-violet bg-violet-soft px-5 py-4">
      <div className="mb-2 flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-violet">
        <span aria-hidden>?</span> {title ?? "Curiosity corner: what happens if…"}
      </div>
      <div className="lesson prose prose-sm max-w-none dark:prose-invert [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
        {children}
      </div>
    </div>
  );
}

type Link = {
  title: string;
  url: string;
  type?: "docs" | "paper" | "video" | "book" | "repo" | "blog" | "course";
  note?: string;
};

export function GoDeeper({ links, title }: { links: Link[]; title?: string }) {
  return (
    <div className="not-prose my-8 rounded-lg border border-line bg-panel">
      <div className="border-b border-line px-5 py-3 font-mono text-xs font-semibold uppercase tracking-wider text-muted">
        {title ?? "Go deeper: learn next"}
      </div>
      <ul className="divide-y divide-line">
        {links.map((l) => (
          <li key={l.url} className="flex gap-3 px-5 py-3">
            <span className="mt-0.5 h-fit shrink-0 rounded border border-line bg-panel-2 px-1.5 py-0.5 font-mono text-[10px] uppercase text-muted">
              {l.type ?? "link"}
            </span>
            <div className="min-w-0">
              <a
                href={l.url}
                target="_blank"
                rel="noreferrer"
                className="font-medium text-accent underline-offset-2 hover:underline"
              >
                {l.title}
              </a>
              {l.note && <p className="mt-0.5 text-sm text-muted">{l.note}</p>}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** A checkpoint in the running tinyserve project. */
export function Project({ stage, title, children }: { stage?: string; title: string; children: ReactNode }) {
  return (
    <section className="not-prose my-10 overflow-hidden rounded-lg border border-line bg-panel">
      <header className="flex flex-wrap items-center gap-2 border-b border-line bg-warn-soft px-5 py-3">
        <span className="rounded bg-warn px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-white dark:text-black">
          tinyserve{stage ? ` · ${stage}` : ""}
        </span>
        <h3 className="text-base font-semibold">{title}</h3>
        <Link href="/project" className="ml-auto text-xs text-warn underline-offset-2 hover:underline">
          project overview →
        </Link>
      </header>
      <div className="lesson prose prose-sm max-w-none px-5 py-4 dark:prose-invert [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
        {children}
      </div>
    </section>
  );
}

/** Alternative path for learners without GPU access. */
export function NoGpu({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div className="not-prose my-6 rounded-md border border-info bg-info-soft">
      <div className="flex flex-wrap items-center gap-2 border-b border-info/30 px-4 py-2">
        <span className="rounded bg-info px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-white dark:text-black">
          No GPU?
        </span>
        <span className="text-sm font-semibold">{title ?? "Do this instead"}</span>
        <Link href="/learn/orientation/setup#no-gpu-guide" className="ml-auto text-xs text-info underline-offset-2 hover:underline">
          all no-GPU options →
        </Link>
      </div>
      <div className="lesson prose prose-sm max-w-none px-4 py-3 dark:prose-invert [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
        {children}
      </div>
    </div>
  );
}

export function KeyIdea({ children }: { children: ReactNode }) {
  return (
    <div className="not-prose my-6 rounded-lg bg-accent-soft px-5 py-4 text-lg font-medium leading-snug">
      {children}
    </div>
  );
}

export function Hint({ children, title }: { children: ReactNode; title?: string }) {
  return (
    <details className="not-prose group my-3 rounded-md border border-line bg-panel-2">
      <summary className="cursor-pointer select-none px-4 py-2 text-sm font-medium text-warn">
        {title ?? "Hint"}
      </summary>
      <div className="lesson prose prose-sm max-w-none px-4 pb-3 dark:prose-invert [&>*:first-child]:mt-0">
        {children}
      </div>
    </details>
  );
}

export function Solution({ children, title }: { children: ReactNode; title?: string }) {
  return (
    <details className="not-prose group my-3 rounded-md border border-line bg-panel-2">
      <summary className="cursor-pointer select-none px-4 py-2 text-sm font-medium text-accent">
        {title ?? "Show solution"}
      </summary>
      <div className="lesson prose prose-sm max-w-none px-4 pb-3 dark:prose-invert [&>*:first-child]:mt-0">
        {children}
      </div>
    </details>
  );
}

export function Step({ n, title, children }: { n?: number; title: string; children: ReactNode }) {
  return (
    <div className="not-prose my-4 flex gap-3">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-line bg-panel-2 font-mono text-xs">
        {n ?? "›"}
      </div>
      <div className="min-w-0 flex-1">
        <div className="mb-1 font-semibold">{title}</div>
        <div className="lesson prose prose-sm max-w-none dark:prose-invert [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
          {children}
        </div>
      </div>
    </div>
  );
}
