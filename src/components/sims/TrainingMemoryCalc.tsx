"use client";

import { useMemo, useState } from "react";
import { GPUS, MODELS, SimFrame, Select, Slider, Stat, StackBar, fmt } from "./kit";

type Method = "full" | "lora" | "qlora";

export function TrainingMemoryCalc() {
  const [modelId, setModelId] = useState("llama-8b");
  const [gpuId, setGpuId] = useState("a100-80");
  const [method, setMethod] = useState<Method>("lora");
  const [rank, setRank] = useState(16);
  const [seq, setSeq] = useState(2048);
  const [mb, setMb] = useState(2);
  const [ckpt, setCkpt] = useState(true);
  const [nGpu, setNGpu] = useState(1);
  const [zero, setZero] = useState(0);

  const m = MODELS.find((x) => x.id === modelId)!;
  const g = GPUS.find((x) => x.id === gpuId)!;

  const r = useMemo(() => {
    const P = m.params * 1e9;
    const inter = m.hidden * 3.5;
    // LoRA on q,k,v,o + gate,up,down (rough): r × (in + out) per matrix
    const loraParams = m.layers * rank * (4 * 2 * m.hidden + 3 * (m.hidden + inter));
    const trainable = method === "full" ? P : loraParams;
    const baseBytes = method === "qlora" ? 0.5625 : 2;
    let weights = P * baseBytes;
    // mixed precision AdamW: fp32 master copy (4) + grads (2) + m and v (8)
    let grads = trainable * 2;
    let optim = trainable * 12;
    if (method !== "full") weights += trainable * 2;
    // ZeRO / FSDP sharding across data-parallel GPUs
    if (nGpu > 1) {
      if (zero >= 1) optim /= nGpu;
      if (zero >= 2) grads /= nGpu;
      if (zero >= 3) weights /= nGpu;
    }
    // activations (Korthikanti et al., with flash attention): ≈ 34 × s × b × h bytes per layer in 16-bit
    const actFull = 34 * seq * mb * m.hidden * m.layers;
    const act = ckpt ? 2 * seq * mb * m.hidden * m.layers + 34 * seq * mb * m.hidden : actFull;
    const toGB = (x: number) => x / 1e9;
    const total = toGB(weights + grads + optim + act) + 1.5;
    return {
      weights: toGB(weights),
      grads: toGB(grads),
      optim: toGB(optim),
      act: toGB(act),
      total,
      trainable,
      fits: total <= g.vram * 0.95,
    };
  }, [m, g, method, rank, seq, mb, ckpt, nGpu, zero]);

  return (
    <SimFrame
      title="Training / fine-tuning memory calculator"
      subtitle="Why full fine-tuning a 7B model needs ~16 bytes per parameter, and how LoRA, QLoRA, checkpointing and ZeRO shrink it."
      footer={
        <>
          Rules of thumb, not exact: mixed-precision AdamW ≈ 2 (bf16 weights) + 2 (grads) + 12 (fp32 master + Adam
          m, v) bytes per trainable parameter. Activations scale with sequence length × micro-batch × hidden ×
          layers; activation checkpointing trades ~30% extra compute for most of that memory.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Select label="Model" value={modelId} onChange={setModelId} options={MODELS.filter((x) => x.params < 100).map((x) => ({ value: x.id, label: x.name }))} />
        <Select label="GPU" value={gpuId} onChange={setGpuId} options={GPUS.filter((x) => x.id !== "m3max").map((x) => ({ value: x.id, label: x.name }))} />
        <Select
          label="Method"
          value={method}
          onChange={setMethod}
          options={[
            { value: "full", label: "Full fine-tune (AdamW, mixed precision)" },
            { value: "lora", label: "LoRA (BF16 base frozen)" },
            { value: "qlora", label: "QLoRA (4-bit base frozen)" },
          ]}
        />
        {method !== "full" && <Slider label="LoRA rank r" value={Math.log2(rank)} min={2} max={8} onChange={(v) => setRank(2 ** v)} format={() => String(rank)} />}
        <Slider label="Sequence length" value={seq} min={256} max={16384} step={256} onChange={setSeq} format={(v) => fmt.num(v)} />
        <Slider label="Micro-batch size" value={mb} min={1} max={32} onChange={setMb} />
        <Slider label="Data-parallel GPUs" value={nGpu} min={1} max={16} onChange={setNGpu} />
        <Select
          label="ZeRO / FSDP stage"
          value={String(zero)}
          onChange={(v) => setZero(Number(v))}
          options={[
            { value: "0", label: "None (plain DDP)" },
            { value: "1", label: "ZeRO-1: shard optimizer" },
            { value: "2", label: "ZeRO-2: + shard gradients" },
            { value: "3", label: "ZeRO-3 / FSDP full: + shard weights" },
          ]}
        />
        <label className="flex items-center gap-2 self-end text-sm font-medium">
          <input type="checkbox" checked={ckpt} onChange={(e) => setCkpt(e.target.checked)} className="h-4 w-4" />
          Activation checkpointing
        </label>
      </div>

      <div className="mt-6">
        <StackBar
          total={g.vram}
          segments={[
            { label: "Weights", value: r.weights, color: "var(--info)" },
            { label: "Gradients", value: r.grads, color: "var(--accent)" },
            { label: "Optimizer", value: r.optim, color: "var(--violet)" },
            { label: "Activations", value: r.act, color: "var(--warn)" },
          ]}
        />
      </div>
      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Per-GPU memory" value={fmt.gb(r.total)} tone={r.fits ? "good" : "bad"} sub={`GPU has ${g.vram} GB`} />
        <Stat label="Trainable params" value={fmt.num(r.trainable)} sub={`${((r.trainable / (m.params * 1e9)) * 100).toFixed(2)}% of model`} />
        <Stat label="Optimizer state" value={fmt.gb(r.optim)} />
        <Stat label="Verdict" value={r.fits ? "Fits ✓" : "OOM ✗"} tone={r.fits ? "good" : "bad"} />
      </div>
    </SimFrame>
  );
}
