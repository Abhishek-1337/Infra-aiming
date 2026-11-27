"use client";

import type { ReactNode } from "react";

export function SimFrame({
  title,
  subtitle,
  children,
  footer,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <section className="not-prose my-10 overflow-hidden rounded-lg border border-line bg-panel shadow-[0_1px_0_var(--line)]">
      <header className="border-b border-line bg-panel-2 px-5 py-3">
        <div className="flex items-center gap-2">
          <span className="rounded bg-accent px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-white dark:text-black">
            Simulator
          </span>
          <h3 className="text-base font-semibold">{title}</h3>
        </div>
        {subtitle && <p className="mt-1 text-sm text-muted">{subtitle}</p>}
      </header>
      <div className="p-5">{children}</div>
      {footer && (
        <footer className="border-t border-line px-5 py-3 text-xs leading-relaxed text-muted">
          {footer}
        </footer>
      )}
    </section>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format,
  hint,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  hint?: string;
}) {
  return (
    <label className="block">
      <div className="mb-1 flex items-baseline justify-between gap-2 text-sm">
        <span className="font-medium">{label}</span>
        <span className="font-mono text-xs tabular-nums">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </label>
  );
}

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <label className="block text-sm">
      <div className="mb-1 font-medium">{label}</div>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="w-full rounded-md border border-line bg-panel px-2 py-1.5 text-sm"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function NumberInput({
  label,
  value,
  onChange,
  step = 1,
  min = 0,
  suffix,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  step?: number;
  min?: number;
  suffix?: string;
}) {
  return (
    <label className="block text-sm">
      <div className="mb-1 font-medium">{label}</div>
      <div className="flex items-center rounded-md border border-line bg-panel">
        <input
          type="number"
          value={value}
          step={step}
          min={min}
          onChange={(e) => onChange(Number(e.target.value))}
          className="w-full bg-transparent px-2 py-1.5 font-mono text-sm outline-none"
        />
        {suffix && <span className="pr-2 font-mono text-xs text-muted">{suffix}</span>}
      </div>
    </label>
  );
}

export function Stat({
  label,
  value,
  tone = "default",
  sub,
}: {
  label: string;
  value: string;
  tone?: "default" | "good" | "bad" | "warn";
  sub?: string;
}) {
  const color =
    tone === "good" ? "text-accent" : tone === "bad" ? "text-danger" : tone === "warn" ? "text-warn" : "";
  return (
    <div className="rounded-md border border-line bg-panel-2 px-3 py-2">
      <div className="text-[11px] uppercase tracking-wider text-muted">{label}</div>
      <div className={`font-mono text-lg font-semibold tabular-nums ${color}`}>{value}</div>
      {sub && <div className="text-[11px] text-muted">{sub}</div>}
    </div>
  );
}

export function StackBar({
  segments,
  total,
}: {
  segments: { label: string; value: number; color: string }[];
  total: number;
}) {
  const used = segments.reduce((a, s) => a + s.value, 0);
  const scale = Math.max(total, used);
  return (
    <div>
      <div className="relative flex h-8 w-full overflow-hidden rounded-md border border-line bg-panel-2">
        {segments.map((s) => (
          <div
            key={s.label}
            title={`${s.label}: ${s.value.toFixed(2)} GB`}
            style={{ width: `${(s.value / scale) * 100}%`, background: s.color }}
            className="h-full transition-all"
          />
        ))}
        {used > total && (
          <div
            className="absolute inset-y-0 border-l-2 border-dashed border-danger"
            style={{ left: `${(total / scale) * 100}%` }}
            title="GPU memory limit"
          />
        )}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {segments.map((s) => (
          <span key={s.label} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: s.color }} />
            {s.label} <span className="font-mono text-muted">{s.value.toFixed(1)} GB</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export const fmt = {
  gb: (v: number) => `${v < 10 ? v.toFixed(2) : v.toFixed(1)} GB`,
  num: (v: number) =>
    v >= 1e9 ? `${(v / 1e9).toFixed(1)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : `${Math.round(v)}`,
  ms: (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : v >= 10 ? `${v.toFixed(0)} ms` : `${v.toFixed(2)} ms`),
  usd: (v: number) => (v >= 100 ? `$${v.toFixed(0)}` : v >= 1 ? `$${v.toFixed(2)}` : `$${v.toFixed(3)}`),
};

/* ---------- Shared hardware & model presets (approximate public specs) ---------- */

export type Gpu = {
  id: string;
  name: string;
  vram: number; // GB
  bw: number; // GB/s memory bandwidth
  tflops: number; // dense BF16/FP16 tensor TFLOPs
  price: number; // rough on-demand $/hr (2025-26 marketplace ballpark)
};

export const GPUS: Gpu[] = [
  { id: "t4", name: "NVIDIA T4 16GB", vram: 16, bw: 320, tflops: 65, price: 0.35 },
  { id: "l4", name: "NVIDIA L4 24GB", vram: 24, bw: 300, tflops: 121, price: 0.7 },
  { id: "a10g", name: "NVIDIA A10G 24GB", vram: 24, bw: 600, tflops: 70, price: 1.0 },
  { id: "4090", name: "RTX 4090 24GB", vram: 24, bw: 1008, tflops: 165, price: 0.4 },
  { id: "5090", name: "RTX 5090 32GB", vram: 32, bw: 1792, tflops: 210, price: 0.7 },
  { id: "l40s", name: "NVIDIA L40S 48GB", vram: 48, bw: 864, tflops: 362, price: 0.9 },
  { id: "a100-40", name: "A100 40GB", vram: 40, bw: 1555, tflops: 312, price: 1.2 },
  { id: "a100-80", name: "A100 80GB SXM", vram: 80, bw: 2039, tflops: 312, price: 1.6 },
  { id: "h100", name: "H100 80GB SXM", vram: 80, bw: 3350, tflops: 989, price: 2.5 },
  { id: "h200", name: "H200 141GB", vram: 141, bw: 4800, tflops: 989, price: 3.5 },
  { id: "b200", name: "B200 180GB", vram: 180, bw: 8000, tflops: 2250, price: 5.5 },
  { id: "mi300x", name: "AMD MI300X 192GB", vram: 192, bw: 5300, tflops: 1307, price: 2.5 },
  { id: "m3max", name: "Apple M3 Max (unified)", vram: 64, bw: 400, tflops: 28, price: 0 },
];

export type ModelPreset = {
  id: string;
  name: string;
  params: number; // billions
  layers: number;
  kvHeads: number;
  headDim: number;
  hidden: number;
};

export const MODELS: ModelPreset[] = [
  { id: "llama-1b", name: "Llama 3.2 1B", params: 1.24, layers: 16, kvHeads: 8, headDim: 64, hidden: 2048 },
  { id: "llama-3b", name: "Llama 3.2 3B", params: 3.21, layers: 28, kvHeads: 8, headDim: 128, hidden: 3072 },
  { id: "qwen-7b", name: "Qwen2.5 7B", params: 7.6, layers: 28, kvHeads: 4, headDim: 128, hidden: 3584 },
  { id: "mistral-7b", name: "Mistral 7B", params: 7.24, layers: 32, kvHeads: 8, headDim: 128, hidden: 4096 },
  { id: "llama-8b", name: "Llama 3.1 8B", params: 8.03, layers: 32, kvHeads: 8, headDim: 128, hidden: 4096 },
  { id: "gemma-9b", name: "Gemma 2 9B", params: 9.24, layers: 42, kvHeads: 8, headDim: 256, hidden: 3584 },
  { id: "qwen-14b", name: "Qwen2.5 14B", params: 14.7, layers: 48, kvHeads: 8, headDim: 128, hidden: 5120 },
  { id: "qwen-32b", name: "Qwen2.5 32B", params: 32.8, layers: 64, kvHeads: 8, headDim: 128, hidden: 5120 },
  { id: "llama-70b", name: "Llama 3.1 70B", params: 70.6, layers: 80, kvHeads: 8, headDim: 128, hidden: 8192 },
  { id: "llama-405b", name: "Llama 3.1 405B", params: 405, layers: 126, kvHeads: 8, headDim: 128, hidden: 16384 },
];

export const PRECISIONS = [
  { value: "fp32", label: "FP32 (4 bytes)", bytes: 4 },
  { value: "bf16", label: "BF16 / FP16 (2 bytes)", bytes: 2 },
  { value: "fp8", label: "FP8 / INT8 (1 byte)", bytes: 1 },
  { value: "int4", label: "INT4 / Q4 (~0.56 bytes incl. scales)", bytes: 0.5625 },
] as const;

export type PrecisionId = (typeof PRECISIONS)[number]["value"];

export function bytesOf(p: string) {
  return PRECISIONS.find((x) => x.value === p)?.bytes ?? 2;
}

/** KV cache bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes */
export function kvBytesPerToken(m: Pick<ModelPreset, "layers" | "kvHeads" | "headDim">, bytes: number) {
  return 2 * m.layers * m.kvHeads * m.headDim * bytes;
}

/* ---------- Tiny SVG line chart ---------- */

export function LineChart({
  series,
  xLabel,
  yLabel,
  height = 220,
  marker,
  logX = false,
}: {
  series: { name: string; color: string; points: [number, number][] }[];
  xLabel: string;
  yLabel: string;
  height?: number;
  marker?: { x: number; label: string };
  logX?: boolean;
}) {
  const W = 640;
  const H = height;
  const pad = { l: 56, r: 16, t: 12, b: 36 };
  const all = series.flatMap((s) => s.points);
  if (all.length === 0) return null;
  const tx = (x: number) => (logX ? Math.log2(Math.max(x, 1e-9)) : x);
  const xs = all.map((p) => tx(p[0]));
  const ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const y1 = Math.max(...ys) * 1.08 || 1;
  const sx = (x: number) => pad.l + ((tx(x) - x0) / (x1 - x0 || 1)) * (W - pad.l - pad.r);
  const sy = (y: number) => H - pad.b - (y / y1) * (H - pad.t - pad.b);
  const yTicks = 4;
  const fmtTick = (v: number) =>
    v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : v >= 10 ? v.toFixed(0) : v.toFixed(2);
  const xTickVals = logX
    ? Array.from({ length: Math.floor(x1 - x0) + 1 }, (_, i) => 2 ** (x0 + i))
    : Array.from({ length: 5 }, (_, i) => x0 + ((x1 - x0) * i) / 4);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${yLabel} vs ${xLabel}`}>
      {Array.from({ length: yTicks + 1 }, (_, i) => {
        const v = (y1 / yTicks) * i;
        return (
          <g key={i}>
            <line x1={pad.l} x2={W - pad.r} y1={sy(v)} y2={sy(v)} stroke="var(--line)" />
            <text x={pad.l - 6} y={sy(v) + 4} textAnchor="end" fontSize="11" fill="var(--muted)">
              {fmtTick(v)}
            </text>
          </g>
        );
      })}
      {xTickVals.map((v, i) => (
        <text key={i} x={sx(v)} y={H - pad.b + 16} textAnchor="middle" fontSize="11" fill="var(--muted)">
          {fmtTick(v)}
        </text>
      ))}
      <text x={(W + pad.l) / 2} y={H - 4} textAnchor="middle" fontSize="11" fill="var(--muted)">
        {xLabel}
      </text>
      <text
        x={12}
        y={(H - pad.b) / 2}
        textAnchor="middle"
        fontSize="11"
        fill="var(--muted)"
        transform={`rotate(-90 12 ${(H - pad.b) / 2})`}
      >
        {yLabel}
      </text>
      {marker && (
        <g>
          <line
            x1={sx(marker.x)}
            x2={sx(marker.x)}
            y1={pad.t}
            y2={H - pad.b}
            stroke="var(--warn)"
            strokeDasharray="4 3"
          />
          <text x={sx(marker.x) + 4} y={pad.t + 10} fontSize="11" fill="var(--warn)">
            {marker.label}
          </text>
        </g>
      )}
      {series.map((s) => (
        <polyline
          key={s.name}
          fill="none"
          stroke={s.color}
          strokeWidth="2.25"
          points={s.points.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" ")}
        />
      ))}
      <g>
        {series.map((s, i) => (
          <g key={s.name} transform={`translate(${pad.l + 8 + i * 170}, ${pad.t + 4})`}>
            <rect width="10" height="3" y="4" fill={s.color} />
            <text x="14" y="10" fontSize="11" fill="var(--fg)">
              {s.name}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}
