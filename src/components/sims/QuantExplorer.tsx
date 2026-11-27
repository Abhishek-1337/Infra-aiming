"use client";

import { useMemo, useState } from "react";
import { SimFrame, Select, Slider, Stat } from "./kit";

function gaussian(seed: number, n: number) {
  let s = seed >>> 0;
  const u = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s + 1) / (2 ** 32 + 2);
  };
  return Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()) * 0.02);
}

/** Symmetric absmax quantization with an optional group size (one scale per group). */
function quantize(w: number[], bits: number, group: number) {
  const qmax = 2 ** (bits - 1) - 1;
  const out = new Array<number>(w.length);
  const scales: number[] = [];
  for (let i = 0; i < w.length; i += group) {
    const g = w.slice(i, i + group);
    const absmax = Math.max(...g.map(Math.abs)) || 1e-12;
    const scale = absmax / qmax;
    scales.push(scale);
    for (let j = 0; j < g.length; j++) {
      const q = Math.max(-qmax - 1, Math.min(qmax, Math.round(g[j] / scale)));
      out[i + j] = q * scale;
    }
  }
  return { deq: out, scales };
}

function histogram(values: number[], lo: number, hi: number, bins: number) {
  const h = new Array<number>(bins).fill(0);
  for (const v of values) {
    const k = Math.floor(((v - lo) / (hi - lo)) * bins);
    if (k >= 0 && k < bins) h[k]++;
  }
  return h;
}

export function QuantExplorer() {
  const [bits, setBits] = useState(4);
  const [groupMode, setGroupMode] = useState<"tensor" | "128" | "32">("128");
  const [outliers, setOutliers] = useState(2);
  const [outlierMag, setOutlierMag] = useState(20);
  const [seed, setSeed] = useState(3);

  const N = 1024;
  const w = useMemo(() => {
    const base = gaussian(seed, N);
    for (let i = 0; i < outliers; i++) base[(i * 389 + 17) % N] = 0.02 * outlierMag * (i % 2 ? -1 : 1);
    return base;
  }, [seed, outliers, outlierMag]);

  const group = groupMode === "tensor" ? N : Number(groupMode);
  const { deq, scales } = useMemo(() => quantize(w, bits, group), [w, bits, group]);

  const mse = w.reduce((a, v, i) => a + (v - deq[i]) ** 2, 0) / N;
  const signal = w.reduce((a, v) => a + v * v, 0) / N;
  const sqnr = 10 * Math.log10(signal / (mse || 1e-30));
  const zeroed = deq.filter((v, i) => v === 0 && w[i] !== 0).length;
  const bitsPerWeight = bits + (group === N ? 0 : 16 / group);

  const lo = -0.08;
  const hi = 0.08;
  const bins = 80;
  const h1 = histogram(w, lo, hi, bins);
  const h2 = histogram(deq, lo, hi, bins);
  const m1 = Math.max(...h1);
  const m2 = Math.max(...h2);
  const W = 640;
  const H = 120;
  const bw = W / bins;

  return (
    <SimFrame
      title="Quantization explorer"
      subtitle="1,024 fake weights from a bell curve. Squeeze them into fewer bits and see what's lost."
      footer={
        <>
          This is plain round-to-nearest absmax quantization, the baseline. Real methods (GPTQ, AWQ, SmoothQuant,
          K-quants in GGUF) are smarter about <i>which</i> error to accept and how to handle outliers. Notice
          how a single outlier wrecks a per-tensor scale, and how small groups fix it at the cost of extra bits
          for scales.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-4">
        <Slider label="Bits per weight" value={bits} min={2} max={8} onChange={setBits} format={(v) => `${v}-bit · ${2 ** v} levels`} />
        <Select
          label="Scale granularity"
          value={groupMode}
          onChange={setGroupMode}
          options={[
            { value: "tensor", label: "Per-tensor (1 scale)" },
            { value: "128", label: "Per-group of 128" },
            { value: "32", label: "Per-group of 32" },
          ]}
        />
        <Slider label="Outlier weights" value={outliers} min={0} max={10} onChange={setOutliers} />
        <Slider label="Outlier size (× std)" value={outlierMag} min={2} max={50} onChange={setOutlierMag} />
      </div>
      <button type="button" onClick={() => setSeed((s) => s + 1)} className="mt-3 rounded border border-line px-3 py-1 text-xs">
        ↻ New weights
      </button>

      <div className="mt-5 space-y-3">
        <div>
          <div className="mb-1 text-xs font-medium text-muted">Original weights (zoomed to ±0.08)</div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line bg-panel-2">
            {h1.map((c, i) => (
              <rect key={i} x={i * bw} y={H - (c / m1) * (H - 6)} width={bw - 1} height={(c / m1) * (H - 6)} fill="var(--info)" />
            ))}
          </svg>
        </div>
        <div>
          <div className="mb-1 text-xs font-medium text-muted">After {bits}-bit quantization: values snap to a few levels</div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line bg-panel-2">
            {h2.map((c, i) => (
              <rect key={i} x={i * bw} y={H - (c / m2) * (H - 6)} width={bw - 1} height={(c / m2) * (H - 6)} fill="var(--violet)" />
            ))}
          </svg>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Signal-to-noise" value={`${sqnr.toFixed(1)} dB`} tone={sqnr > 20 ? "good" : sqnr > 12 ? "warn" : "bad"} sub="higher is better" />
        <Stat label="Weights rounded to 0" value={`${zeroed}`} sub={`of ${N}`} tone={zeroed > N * 0.3 ? "bad" : "default"} />
        <Stat label="Effective bits/weight" value={bitsPerWeight.toFixed(2)} sub={`${scales.length} fp16 scale(s)`} />
        <Stat label="Size vs BF16" value={`${((bitsPerWeight / 16) * 100).toFixed(0)}%`} tone="good" />
      </div>
    </SimFrame>
  );
}
