"use client";

import { useSyncExternalStore } from "react";

export type Progress = {
  /** legacy: whole modules marked complete before lessons existed */
  modules: Record<string, boolean>;
  /** lesson id ("module/slug") -> done */
  lessons: Record<string, boolean>;
  /** the track the learner is following, if any */
  track?: string;
  labs: Record<string, boolean>;
  quizzes: Record<string, { score: number; total: number }>;
  notes: Record<string, string>;
};

const KEY = "aiinfra:progress:v1";
const empty: Progress = { modules: {}, lessons: {}, labs: {}, quizzes: {}, notes: {} };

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
    setLesson(id: string, done: boolean) {
      const p = read();
      const mod = id.split("/")[0];
      // un-marking a lesson also clears a legacy whole-module mark
      const modules = done ? p.modules : { ...p.modules, [mod]: false };
      write({ ...p, modules, lessons: { ...p.lessons, [id]: done } });
    },
    setTrack(id: string | undefined) {
      const p = read();
      write({ ...p, track: id });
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

/** A lesson counts as done if marked, or if its whole module was marked done in the old format. */
export function isLessonDone(p: Progress, lessonId: string) {
  return !!p.lessons[lessonId] || !!p.modules[lessonId.split("/")[0]];
}
