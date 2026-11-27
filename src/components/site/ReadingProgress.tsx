"use client";

import { useEffect, useState } from "react";

/** Thin reading-progress bar pinned under the site header. */
export function ReadingProgress({ targetId = "lesson-article" }: { targetId?: string }) {
  const [ratio, setRatio] = useState(0);

  useEffect(() => {
    const el = document.getElementById(targetId);
    if (!el) return;
    let raf = 0;
    const update = () => {
      raf = 0;
      const top = el.offsetTop;
      const total = Math.max(el.offsetHeight - window.innerHeight, 1);
      const read = Math.min(Math.max(window.scrollY - top, 0), total);
      setRatio(read / total);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [targetId]);

  return (
    <div aria-hidden className="h-0.5 w-full bg-transparent">
      <div className="h-full bg-accent" style={{ width: `${Math.round(ratio * 100)}%` }} />
    </div>
  );
}
