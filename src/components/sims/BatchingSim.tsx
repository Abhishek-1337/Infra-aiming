"use client";

import { useMemo, useState } from "react";
import { SimFrame, Select, Slider, Stat } from "./kit";

type Req = { id: number; arrive: number; len: number };
type Span = { id: number; slot: number; start: number; end: number; arrive: number };

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function makeRequests(n: number, spread: number, arrivalGap: number, seed: number): Req[] {
  const r = rng(seed);
  const base = 40;
  return Array.from({ length: n }, (_, i) => ({
    id: i,
    arrive: Math.round(i * arrivalGap * (0.5 + r())),
    len: Math.max(4, Math.round(base * (1 + spread * (r() * 2 - 1) * 0.95) * (r() < spread * 0.25 ? 2.5 : 1))),
  }));
}

/** Static batching: wait for a full batch (or all remaining), run until the longest finishes. */
function simStatic(reqs: Req[], slots: number): Span[] {
  const out: Span[] = [];
  let t = 0;
  for (let i = 0; i < reqs.length; i += slots) {
    const group = reqs.slice(i, i + slots);
    const start = Math.max(t, ...group.map((g) => g.arrive));
    const longest = Math.max(...group.map((g) => g.len));
    group.forEach((g, k) => out.push({ id: g.id, slot: k, start, end: start + g.len, arrive: g.arrive }));
    t = start + longest;
  }
  return out;
}

/** Continuous (iteration-level) batching: a finished slot is refilled on the very next step. */
function simContinuous(reqs: Req[], slots: number): Span[] {
  const free = Array.from({ length: slots }, () => 0);
  const out: Span[] = [];
  for (const g of reqs) {
    let best = 0;
    for (let k = 1; k < slots; k++) if (free[k] < free[best]) best = k;
    const start = Math.max(free[best], g.arrive);
    out.push({ id: g.id, slot: best, start, end: start + g.len, arrive: g.arrive });
    free[best] = start + g.len;
  }
  return out;
}

function stats(spans: Span[], slots: number) {
  const makespan = Math.max(...spans.map((s) => s.end));
  const busy = spans.reduce((a, s) => a + (s.end - s.start), 0);
  const latency = spans.reduce((a, s) => a + (s.end - s.arrive), 0) / spans.length;
  const wait = spans.reduce((a, s) => a + (s.start - s.arrive), 0) / spans.length;
  return { makespan, util: busy / (makespan * slots), latency, wait };
}

function Gantt({ spans, slots, maxT, title }: { spans: Span[]; slots: number; maxT: number; title: string }) {
  const W = 640;
  const rowH = Math.max(10, Math.min(22, 200 / slots));
  const H = slots * rowH + 24;
  const sx = (t: number) => (t / maxT) * (W - 8);
  const colors = ["var(--info)", "var(--violet)", "var(--accent)", "var(--warn)"];
  return (
    <div>
      <div className="mb-1 text-sm font-semibold">{title}</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line bg-panel-2">
        {Array.from({ length: slots }, (_, k) => (
          <line key={k} x1={0} x2={W} y1={k * rowH + rowH} y2={k * rowH + rowH} stroke="var(--line)" />
        ))}
        {spans.map((s) => (
          <rect
            key={s.id}
            x={sx(s.start) + 4}
            y={s.slot * rowH + 2}
            width={Math.max(1, sx(s.end) - sx(s.start) - 1)}
            height={rowH - 4}
            rx={2}
            fill={colors[s.id % colors.length]}
            opacity={0.85}
          >
            <title>{`request #${s.id}: ${s.end - s.start} tokens, waited ${s.start - s.arrive} steps`}</title>
          </rect>
        ))}
        <text x={4} y={H - 6} fontSize="11" fill="var(--muted)">
          time → (decode steps) · each row is a batch slot · each bar is one request
        </text>
      </svg>
    </div>
  );
}

export function BatchingSim() {
  const [n, setN] = useState(24);
  const [slots, setSlots] = useState(4);
  const [spread, setSpread] = useState(0.7);
  const [arrival, setArrival] = useState<"burst" | "stream">("burst");
  const [seed, setSeed] = useState(7);

  const reqs = useMemo(() => makeRequests(n, spread, arrival === "burst" ? 0 : 10, seed), [n, spread, arrival, seed]);
  const st = useMemo(() => simStatic(reqs, slots), [reqs, slots]);
  const ct = useMemo(() => simContinuous(reqs, slots), [reqs, slots]);
  const a = stats(st, slots);
  const b = stats(ct, slots);
  const maxT = Math.max(a.makespan, b.makespan);

  return (
    <SimFrame
      title="Static vs continuous batching"
      subtitle="Same requests, same GPU slots. The only difference is when a finished slot gets refilled."
      footer={
        <>
          Static batching waits for the longest request in a batch, so short requests leave their slot idle.
          Continuous batching (Orca, vLLM, TGI, SGLang) schedules at every decode step, so the slot is refilled
          right away. Hover a bar for details. Try high length variance, then low.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-4">
        <Slider label="Requests" value={n} min={4} max={60} onChange={setN} />
        <Slider label="Batch slots" value={slots} min={1} max={16} onChange={setSlots} />
        <Slider label="Output length variance" value={spread} min={0} max={1} step={0.05} onChange={setSpread} format={(v) => `${Math.round(v * 100)}%`} />
        <Select
          label="Arrivals"
          value={arrival}
          onChange={setArrival}
          options={[
            { value: "burst", label: "All at once" },
            { value: "stream", label: "Streaming in" },
          ]}
        />
      </div>
      <button type="button" onClick={() => setSeed((s) => s + 1)} className="mt-3 rounded border border-line px-3 py-1 text-xs">
        ↻ New random requests
      </button>

      <div className="mt-5 grid gap-5">
        <Gantt spans={st} slots={slots} maxT={maxT} title="Static batching" />
        <Gantt spans={ct} slots={slots} maxT={maxT} title="Continuous batching" />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Total time" value={`${a.makespan} → ${b.makespan}`} sub="steps, static → continuous" />
        <Stat label="Slot utilization" value={`${Math.round(a.util * 100)}% → ${Math.round(b.util * 100)}%`} tone="good" />
        <Stat label="Avg latency" value={`${a.latency.toFixed(0)} → ${b.latency.toFixed(0)}`} sub="steps from arrival to done" />
        <Stat label="Throughput gain" value={`${(a.makespan / b.makespan).toFixed(2)}×`} tone={a.makespan / b.makespan > 1.1 ? "good" : "default"} />
      </div>
    </SimFrame>
  );
}
