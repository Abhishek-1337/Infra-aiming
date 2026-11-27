"use client";

import { useMemo, useState } from "react";
import { GPUS, MODELS, PRECISIONS, LineChart, SimFrame, Select, Slider, Stat, bytesOf, fmt, kvBytesPerToken, type PrecisionId } from "./kit";

/**
 * Roofline-style estimate of one decode step:
 *   bytes moved  = weights + KV cache read for every sequence in the batch
 *   FLOPs        = 2 × params × batch
 *   step time    = max(bytes / bandwidth, FLOPs / compute) / efficiency
 */
function step(params: number, wBytes: number, kvPerTok: number, ctx: number, batch: number, bw: number, tflops: number, eff: number) {
  const bytes = params * 1e9 * wBytes + kvPerTok * ctx * batch;
  const flops = 2 * params * 1e9 * batch;
  const tMem = bytes / (bw * 1e9);
  const tCompute = flops / (tflops * 1e12);
  const t = Math.max(tMem, tCompute) / eff;
  return { t, tMem, tCompute, intensity: flops / bytes };
}

export function DecodeSpeedSim() {
  const [modelId, setModelId] = useState("llama-8b");
  const [gpuId, setGpuId] = useState("a100-80");
  const [prec, setPrec] = useState<PrecisionId>("bf16");
  const [batch, setBatch] = useState(1);
  const [ctx, setCtx] = useState(2048);
  const [prompt, setPrompt] = useState(1000);
  const [eff, setEff] = useState(0.7);

  const m = MODELS.find((x) => x.id === modelId)!;
  const g = GPUS.find((x) => x.id === gpuId)!;
  const wb = bytesOf(prec);
  const kvt = kvBytesPerToken(m, 2);

  const r = useMemo(() => {
    const s = step(m.params, wb, kvt, ctx, batch, g.bw, g.tflops, eff);
    const ridge = (g.tflops * 1e12) / (g.bw * 1e9);
    // Prefill: compute-bound, all prompt tokens at once
    const prefill = Math.max((2 * m.params * 1e9 * prompt) / (g.tflops * 1e12), (m.params * 1e9 * wb) / (g.bw * 1e9)) / eff;
    const curve: [number, number][] = [];
    const perSeq: [number, number][] = [];
    for (let b = 1; b <= 512; b *= 2) {
      const x = step(m.params, wb, kvt, ctx, b, g.bw, g.tflops, eff);
      curve.push([b, b / x.t]);
      perSeq.push([b, 1 / x.t]);
    }
    return { ...s, ridge, prefill, curve, perSeq };
  }, [m, g, wb, kvt, ctx, batch, prompt, eff]);

  const bound = r.tMem > r.tCompute ? "memory-bandwidth bound" : "compute bound";

  return (
    <SimFrame
      title="Decode speed estimator (roofline)"
      subtitle="Every generated token re-reads all the weights. Watch what batching does to the economics."
      footer={
        <>
          Back-of-envelope model: ignores attention FLOPs, kernel launch overhead, and communication. Real numbers
          are typically 50–80% of this bound, which is what the efficiency slider is for. Compare with your own
          measurements from the labs, and treat any big gap as a clue to investigate.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Select label="Model" value={modelId} onChange={setModelId} options={MODELS.map((x) => ({ value: x.id, label: `${x.name}` }))} />
        <Select label="GPU" value={gpuId} onChange={setGpuId} options={GPUS.map((x) => ({ value: x.id, label: `${x.name} · ${x.bw} GB/s` }))} />
        <Select label="Weight precision" value={prec} onChange={setPrec} options={PRECISIONS.map((p) => ({ value: p.value, label: p.label }))} />
        <Slider label="Batch size (concurrent sequences)" value={Math.log2(batch)} min={0} max={9} onChange={(v) => setBatch(2 ** v)} format={() => String(batch)} />
        <Slider label="Context already in KV cache" value={ctx} min={128} max={32768} step={128} onChange={setCtx} format={(v) => `${fmt.num(v)} tok`} />
        <Slider label="Prompt length (for TTFT)" value={prompt} min={16} max={16000} step={16} onChange={setPrompt} format={(v) => `${fmt.num(v)} tok`} />
        <Slider label="Efficiency vs. theoretical peak" value={eff} min={0.3} max={1} step={0.05} onChange={setEff} format={(v) => `${Math.round(v * 100)}%`} />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Tokens/s per sequence" value={(1 / r.t).toFixed(1)} sub={`${fmt.ms(r.t * 1000)} per token`} />
        <Stat label="Total tokens/s" value={fmt.num(batch / r.t)} sub={`batch of ${batch}`} tone="good" />
        <Stat label="Bottleneck" value={r.tMem > r.tCompute ? "Memory" : "Compute"} tone={r.tMem > r.tCompute ? "warn" : "good"} sub={bound} />
        <Stat label="Est. TTFT (prefill)" value={fmt.ms(r.prefill * 1000)} sub={`${fmt.num(prompt)} prompt tokens`} />
      </div>

      <div className="mt-4 rounded-md border border-line bg-panel-2 px-4 py-3 text-sm">
        Arithmetic intensity: <b className="font-mono">{r.intensity.toFixed(1)}</b> FLOPs/byte. This GPU&apos;s ridge
        point is <b className="font-mono">{r.ridge.toFixed(0)}</b> FLOPs/byte. Below the ridge you&apos;re waiting on
        memory, above it on math.
      </div>

      <div className="mt-5 grid gap-4 md:grid-cols-2">
        <LineChart
          logX
          xLabel="batch size (log scale)"
          yLabel="total tokens / s"
          marker={{ x: batch, label: `batch ${batch}` }}
          series={[{ name: "total throughput", color: "var(--accent)", points: r.curve }]}
        />
        <LineChart
          logX
          xLabel="batch size (log scale)"
          yLabel="tokens / s per user"
          marker={{ x: batch, label: `batch ${batch}` }}
          series={[{ name: "per-sequence speed", color: "var(--warn)", points: r.perSeq }]}
        />
      </div>
    </SimFrame>
  );
}
