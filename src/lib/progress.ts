"use client";

import { useSyncExternalStore } from "react";

export type Progress = {
  modules: Record<string, boolean>;
  labs: Record<string, boolean>;
  quizzes: Record<string, { score: number; total: number }>;
  notes: Record<string, string>;
};

const KEY = "aiinfra:progress:v1";
const empty: Progress = { modules: {}, labs: {}, quizzes: {}, notes: {} };

let cache: Progress | null = null;
let cacheRaw: string | null = null;
const listeners = new Set<() => void>();

function read(): Progress {
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(KEY);
  } catch {
    raw = null;
  }
  if (cache && raw === cacheRaw) return cache;
  cacheRaw = raw;
  try {
    cache = raw ? { ...empty, ...(JSON.parse(raw) as Partial<Progress>) } : empty;
  } catch {
    cache = empty;
  }
  return cache;
}

function write(next: Progress) {
  cache = next;
  try {
    cacheRaw = JSON.stringify(next);
    window.localStorage.setItem(KEY, cacheRaw);
  } catch {
    // storage unavailable: keep in memory only
  }
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  const onStorage = (e: StorageEvent) => {
    if (e.key === KEY) l();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(l);
    window.removeEventListener("storage", onStorage);
  };
}

export function useProgress() {
  const progress = useSyncExternalStore(subscribe, read, () => empty);
  return {
    progress,
    setModule(slug: string, done: boolean) {
      const p = read();
      write({ ...p, modules: { ...p.modules, [slug]: done } });
    },
    setLab(id: string, done: boolean) {
      const p = read();
      write({ ...p, labs: { ...p.labs, [id]: done } });
    },
    setQuiz(id: string, score: number, total: number) {
      const p = read();
      write({ ...p, quizzes: { ...p.quizzes, [id]: { score, total } } });
    },
    setNote(id: string, text: string) {
      const p = read();
      write({ ...p, notes: { ...p.notes, [id]: text } });
    },
    reset() {
      write(empty);
    },
  };
}
