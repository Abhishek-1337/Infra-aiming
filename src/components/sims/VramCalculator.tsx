"use client";

import { useMemo, useState } from "react";
import {
  GPUS,
  MODELS,
  PRECISIONS,
  SimFrame,
  Select,
  Slider,
  Stat,
  StackBar,
  bytesOf,
  fmt,
  kvBytesPerToken,
  type PrecisionId,
} from "./kit";

const GB = 1e9;

export function VramCalculator({ defaultModel = "llama-8b", defaultGpu = "l4" }: { defaultModel?: string; defaultGpu?: string }) {
  const [modelId, setModelId] = useState(defaultModel);
  const [gpuId, setGpuId] = useState(defaultGpu);
  const [numGpus, setNumGpus] = useState(1);
  const [wPrec, setWPrec] = useState<PrecisionId>("bf16");
  const [kvPrec, setKvPrec] = useState<PrecisionId>("bf16");
  const [ctx, setCtx] = useState(8192);
  const [seqs, setSeqs] = useState(8);
  const [util, setUtil] = useState(0.9);

  const m = MODELS.find((x) => x.id === modelId)!;
  const gpu = GPUS.find((x) => x.id === gpuId)!;

  const r = useMemo(() => {
    const weights = (m.params * 1e9 * bytesOf(wPrec)) / GB;
    const kvPerTok = kvBytesPerToken(m, bytesOf(kvPrec));
    const kv = (kvPerTok * ctx * seqs) / GB;
    // CUDA context, activations, CUDA graphs, fragmentation: rough per-GPU overhead
    const overhead = (1.5 + 0.02 * m.params) * numGpus;
    const total = gpu.vram * numGpus;
    const budget = total * util;
    const kvBudget = Math.max(0, budget - weights - overhead);
    const maxTokens = (kvBudget * GB) / kvPerTok;
    return {
      weights,
      kv,
      overhead,
      total,
      budget,
      kvPerTok,
      maxTokens,
      maxSeqs: Math.floor(maxTokens / ctx),
      fits: weights + kv + overhead <= budget,
      weightsFit: weights + overhead <= budget,
    };
  }, [m, gpu, numGpus, wPrec, kvPrec, ctx, seqs, util]);

  return (
    <SimFrame
      title="GPU memory (VRAM) calculator"
      subtitle="Will this model fit? Weights + KV cache + runtime overhead vs. the GPU memory you have."
      footer={
        <>
          Formulas: weights = params × bytes/param. KV cache per token = 2 × layers × kv_heads × head_dim ×
          bytes. Overhead (CUDA context, activations, CUDA graphs) is a rough estimate; real engines differ by
          a few GB. &quot;Memory budget&quot; mimics vLLM&apos;s <code>--gpu-memory-utilization</code>.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Select
          label="Model"
          value={modelId}
          onChange={setModelId}
          options={MODELS.map((x) => ({ value: x.id, label: `${x.name} (${x.params}B)` }))}
        />
        <Select
          label="GPU"
          value={gpuId}
          onChange={setGpuId}
          options={GPUS.map((x) => ({ value: x.id, label: x.name }))}
        />
        <Slider label="Number of GPUs" value={numGpus} min={1} max={8} onChange={setNumGpus} format={(v) => `${v}×`} />
        <Select label="Weight precision" value={wPrec} onChange={setWPrec} options={PRECISIONS.map((p) => ({ value: p.value, label: p.label }))} />
        <Select
          label="KV cache precision"
          value={kvPrec}
          onChange={setKvPrec}
          options={PRECISIONS.filter((p) => p.value !== "int4").map((p) => ({ value: p.value, label: p.label }))}
        />
        <Slider label="Memory budget (gpu-memory-utilization)" value={util} min={0.5} max={0.98} step={0.01} onChange={setUtil} format={(v) => `${Math.round(v * 100)}%`} />
        <Slider
          label="Context length per sequence"
          value={Math.log2(ctx)}
          min={9}
          max={17}
          step={1}
          onChange={(v) => setCtx(2 ** v)}
          format={() => `${fmt.num(ctx)} tokens`}
        />
        <Slider label="Concurrent sequences" value={seqs} min={1} max={256} onChange={setSeqs} />
      </div>

      <div className="mt-6">
        <StackBar
          total={r.budget}
          segments={[
            { label: "Weights", value: r.weights, color: "var(--info)" },
            { label: "KV cache", value: r.kv, color: "var(--violet)" },
            { label: "Overhead", value: r.overhead, color: "var(--warn)" },
            { label: "Free", value: Math.max(0, r.budget - r.weights - r.kv - r.overhead), color: "var(--accent-soft)" },
          ]}
        />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Verdict" value={r.fits ? "Fits ✓" : r.weightsFit ? "KV won't fit" : "OOM ✗"} tone={r.fits ? "good" : r.weightsFit ? "warn" : "bad"} />
        <Stat label="KV per token" value={`${(r.kvPerTok / 1024).toFixed(0)} KiB`} />
        <Stat label="Max tokens in cache" value={fmt.num(Math.max(0, r.maxTokens))} sub="across all sequences" />
        <Stat label={`Max seqs @ ${fmt.num(ctx)}`} value={String(Math.max(0, r.maxSeqs))} tone={r.maxSeqs >= seqs ? "good" : "warn"} />
      </div>
    </SimFrame>
  );
}
