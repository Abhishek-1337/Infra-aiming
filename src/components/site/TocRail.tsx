"use client";

import { useEffect, useState } from "react";

type Heading = { id: string; text: string };

/** "On this page" rail built from the article's own h2s (ids come from rehype-slug). */
export function TocRail({ targetId = "lesson-article" }: { targetId?: string }) {
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [active, setActive] = useState<string>("");

  useEffect(() => {
    const root = document.getElementById(targetId);
    if (!root) return;
    const els = Array.from(root.querySelectorAll("h2[id]")) as HTMLHeadingElement[];
    if (els.length === 0) return;

    const obs = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) setActive(e.target.id);
        }
      },
      { rootMargin: "-20% 0px -70% 0px" }
    );
    els.forEach((h) => obs.observe(h));
    // Read layout in a separate task so this effect stays subscription-only.
    const raf = requestAnimationFrame(() => {
      setHeadings(els.map((h) => ({ id: h.id, text: h.textContent ?? "" })));
    });
    return () => {
      cancelAnimationFrame(raf);
      obs.disconnect();
    };
  }, [targetId]);

  if (headings.length < 2) return null;

  return (
    <nav aria-label="On this page" className="text-sm">
      <div className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
        On this page
      </div>
      <ul className="space-y-1 border-l border-line">
        {headings.map((h) => (
          <li key={h.id}>
            <a
              href={`#${h.id}`}
              className={`-ml-px block border-l-2 py-1 pl-3 leading-snug transition-colors ${
                active === h.id
                  ? "border-accent font-medium text-fg"
                  : "border-transparent text-muted hover:border-line hover:text-fg"
              }`}
            >
              {h.text}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
