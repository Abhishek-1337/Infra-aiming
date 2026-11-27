"use client";

import { useRef, useState, type ReactNode, type ComponentProps } from "react";
import { useProgress } from "@/lib/progress";

/* ---------- Lab ---------- */

const levelColor: Record<string, string> = {
  beginner: "text-accent border-accent",
  intermediate: "text-warn border-warn",
  advanced: "text-danger border-danger",
};

export function Lab({
  id,
  title,
  level = "beginner",
  time,
  env,
  children,
}: {
  id: string;
  title: string;
  level?: "beginner" | "intermediate" | "advanced";
  time?: string;
  env?: string;
  children: ReactNode;
}) {
  const { progress, setLab } = useProgress();
  const done = !!progress.labs[id];
  return (
    <section
      id={`lab-${id}`}
      className={`not-prose my-10 scroll-mt-20 overflow-hidden rounded-lg border-2 ${
        done ? "border-accent" : "border-fg/80"
      } bg-panel`}
    >
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line bg-panel-2 px-5 py-3">
        <span className="font-mono text-xs font-bold uppercase tracking-wider">Lab</span>
        <h3 className="mr-auto text-base font-semibold">{title}</h3>
        <span
          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase ${
            levelColor[level] ?? ""
          }`}
        >
          {level}
        </span>
        {time && <span className="font-mono text-xs text-muted">⏱ {time}</span>}
      </header>
      {env && (
        <div className="border-b border-line px-5 py-2 font-mono text-xs text-muted">
          needs: {env}
        </div>
      )}
      <div className="lesson prose prose-sm max-w-none px-5 py-4 dark:prose-invert">{children}</div>
      <footer className="flex items-center justify-between border-t border-line px-5 py-3">
        <span className="text-xs text-muted">
          Write down what you saw. Surprises are where learning happens.
        </span>
        <label className="flex cursor-pointer items-center gap-2 text-sm font-medium">
          <input
            type="checkbox"
            className="h-4 w-4 accent-[var(--accent)]"
            checked={done}
            onChange={(e) => setLab(id, e.target.checked)}
          />
          {done ? "Done ✓" : "Mark lab done"}
        </label>
      </footer>
    </section>
  );
}

/* ---------- Quiz ---------- */

export type QuizQuestion = {
  q: string;
  options: string[];
  answer: number;
  explain?: string;
};

export function Quiz({ id, questions, title }: { id: string; questions: QuizQuestion[]; title?: string }) {
  const { progress, setQuiz } = useProgress();
  const [picked, setPicked] = useState<(number | null)[]>(() => questions.map(() => null));
  const [submitted, setSubmitted] = useState(false);
  const best = progress.quizzes[id];

  const score = picked.reduce<number>((acc, p, i) => acc + (p === questions[i].answer ? 1 : 0), 0);

  return (
    <section className="not-prose my-10 rounded-lg border border-line bg-panel">
      <header className="flex items-center justify-between border-b border-line px-5 py-3">
        <span className="font-mono text-xs font-bold uppercase tracking-wider">
          {title ?? "Check yourself"}
        </span>
        {best && (
          <span className="font-mono text-xs text-muted">
            last score: {best.score}/{best.total}
          </span>
        )}
      </header>
      <ol className="divide-y divide-line">
        {questions.map((qq, qi) => (
          <li key={qi} className="px-5 py-4">
            <p className="mb-3 font-medium">
              <span className="mr-2 font-mono text-muted">{qi + 1}.</span>
              {qq.q}
            </p>
            <div className="grid gap-2">
              {qq.options.map((opt, oi) => {
                const isPicked = picked[qi] === oi;
                const isRight = oi === qq.answer;
                let cls = "border-line hover:border-fg/40";
                if (submitted && isRight) cls = "border-accent bg-accent-soft";
                else if (submitted && isPicked && !isRight) cls = "border-danger bg-danger-soft";
                else if (isPicked) cls = "border-fg bg-panel-2";
                return (
                  <button
                    key={oi}
                    type="button"
                    disabled={submitted}
                    onClick={() =>
                      setPicked((p) => p.map((v, i) => (i === qi ? oi : v)))
                    }
                    className={`rounded-md border px-3 py-2 text-left text-sm transition-colors ${cls}`}
                  >
                    {opt}
                  </button>
                );
              })}
            </div>
            {submitted && qq.explain && (
              <p className="mt-3 rounded bg-panel-2 px-3 py-2 text-sm text-muted">{qq.explain}</p>
            )}
          </li>
        ))}
      </ol>
      <footer className="flex items-center gap-3 border-t border-line px-5 py-3">
        {!submitted ? (
          <button
            type="button"
            disabled={picked.some((p) => p === null)}
            onClick={() => {
              setSubmitted(true);
              setQuiz(id, score, questions.length);
            }}
            className="rounded-md bg-fg px-4 py-1.5 text-sm font-medium text-bg disabled:opacity-40"
          >
            Check answers
          </button>
        ) : (
          <>
            <span className="text-sm font-semibold">
              {score}/{questions.length} correct
            </span>
            <button
              type="button"
              onClick={() => {
                setSubmitted(false);
                setPicked(questions.map(() => null));
              }}
              className="rounded-md border border-line px-3 py-1.5 text-sm"
            >
              Retry
            </button>
          </>
        )}
      </footer>
    </section>
  );
}

/* ---------- Code block with copy ---------- */

export function Pre(props: ComponentProps<"pre">) {
  const ref = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);
  return (
    <div className="not-prose group relative my-5">
      <pre
        ref={ref}
        {...props}
        className="overflow-x-auto rounded-md border border-line bg-code-bg p-4 font-mono text-[13px] leading-relaxed text-code-fg"
      />
      <button
        type="button"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(ref.current?.innerText ?? "");
            setCopied(true);
            setTimeout(() => setCopied(false), 1200);
          } catch {
            /* clipboard blocked */
          }
        }}
        className="absolute right-2 top-2 rounded border border-white/15 bg-white/5 px-2 py-0.5 font-mono text-[11px] text-white/70 opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100"
      >
        {copied ? "copied" : "copy"}
      </button>
    </div>
  );
}

/* ---------- Lab notebook ---------- */

export function Notebook({ id, prompt }: { id: string; prompt?: string }) {
  const { progress, setNote } = useProgress();
  return (
    <div className="not-prose my-6 rounded-lg border border-line bg-panel">
      <div className="border-b border-line px-4 py-2 font-mono text-xs font-semibold uppercase tracking-wider text-muted">
        Your lab notebook · saved in this browser
      </div>
      {prompt && <p className="px-4 pt-3 text-sm text-muted">{prompt}</p>}
      <textarea
        value={progress.notes[id] ?? ""}
        onChange={(e) => setNote(id, e.target.value)}
        rows={5}
        placeholder="Numbers you measured, things that surprised you, questions to chase…"
        className="w-full resize-y bg-transparent px-4 py-3 font-mono text-sm outline-none"
      />
    </div>
  );
}
