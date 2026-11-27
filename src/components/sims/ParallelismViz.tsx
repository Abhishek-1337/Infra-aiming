"use client";

import { useMemo, useState } from "react";
import { GPUS, MODELS, SimFrame, Select, Slider, Stat, fmt } from "./kit";

const LINKS = [
  { value: "nvlink4", label: "NVLink 4 (H100) ~450 GB/s per direction", bw: 450, lat: 3 },
  { value: "nvlink3", label: "NVLink 3 (A100) ~300 GB/s", bw: 300, lat: 4 },
  { value: "pcie5", label: "PCIe 5 x16 ~50 GB/s (practical)", bw: 50, lat: 10 },
  { value: "pcie4", label: "PCIe 4 x16 ~25 GB/s (practical)", bw: 25, lat: 12 },
  { value: "ethernet", label: "100 GbE between nodes ~10 GB/s", bw: 10, lat: 30 },
] as const;

type LinkId = (typeof LINKS)[number]["value"];

export function ParallelismViz() {
  const [modelId, setModelId] = useState("llama-70b");
  const [gpuId, setGpuId] = useState("h100");
  const [tp, setTp] = useState(4);
  const [pp, setPp] = useState(1);
  const [linkId, setLinkId] = useState<LinkId>("nvlink4");
  const [batch, setBatch] = useState(16);

  const m = MODELS.find((x) => x.id === modelId)!;
  const g = GPUS.find((x) => x.id === gpuId)!;
  const link = LINKS.find((l) => l.value === linkId)!;
  const n = tp * pp;

  const r = useMemo(() => {
    const weightsGB = m.params * 2; // bf16
    const perGpu = weightsGB / n;
    // compute (memory-bound) time per decode step: each GPU streams its shard
    const tMem = (perGpu * 1e9) / (g.bw * 1e9) / 0.7;
    // TP: 2 all-reduces per layer on activations of size batch × hidden × 2 bytes
    const msg = batch * m.hidden * 2;
    const allreduce = tp > 1 ? ((2 * (tp - 1)) / tp) * (msg / (link.bw * 1e9)) + link.lat * 1e-6 : 0;
    const layersPerStage = m.layers / pp;
    const tComm = 2 * layersPerStage * allreduce * pp;
    // PP: stages run one after another for a single token (bubble), plus a send per stage boundary
    const tPP = pp > 1 ? (pp - 1) * ((msg / (link.bw * 1e9)) + link.lat * 1e-6) : 0;
    const total = tMem * pp + tComm + tPP; // with pp, each token passes through all stages sequentially
    return { weightsGB, perGpu, tMem, tComm, tPP, total, fits: perGpu < g.vram * 0.85 };
  }, [m, g, n, tp, pp, batch, link]);

  const layerColors = ["var(--info)", "var(--violet)", "var(--accent)", "var(--warn)", "var(--danger)", "var(--info)", "var(--violet)", "var(--accent)"];

  return (
    <SimFrame
      title="Parallelism planner"
      subtitle="Split a model across GPUs. Tensor parallel slices every layer; pipeline parallel gives each GPU a block of layers."
      footer={
        <>
          Simplified decode-step model: memory-bound compute per GPU + ring all-reduce cost for tensor
          parallelism + hand-off between pipeline stages. Real engines overlap some of this. Lesson:
          tensor parallelism wants fast links (NVLink) and stays inside a node; pipeline parallelism tolerates
          slow links but does not make a single request faster.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Select label="Model (BF16)" value={modelId} onChange={setModelId} options={MODELS.map((x) => ({ value: x.id, label: `${x.name} · ${(x.params * 2).toFixed(0)} GB` }))} />
        <Select label="GPU" value={gpuId} onChange={setGpuId} options={GPUS.filter((x) => x.id !== "m3max").map((x) => ({ value: x.id, label: x.name }))} />
        <Select label="Interconnect" value={linkId} onChange={setLinkId} options={LINKS.map((l) => ({ value: l.value, label: l.label }))} />
        <Slider label="Tensor parallel size (TP)" value={Math.log2(tp)} min={0} max={3} onChange={(v) => setTp(2 ** v)} format={() => String(tp)} />
        <Slider label="Pipeline parallel size (PP)" value={Math.log2(pp)} min={0} max={3} onChange={(v) => setPp(2 ** v)} format={() => String(pp)} />
        <Slider label="Batch (concurrent sequences)" value={batch} min={1} max={256} onChange={setBatch} />
      </div>

      <div className="mt-6 overflow-x-auto">
        <div className="grid min-w-[420px] gap-2" style={{ gridTemplateColumns: `repeat(${tp}, minmax(0, 1fr))` }}>
          {Array.from({ length: pp }).flatMap((_, s) =>
            Array.from({ length: tp }).map((__, t) => {
              const from = Math.round((s * m.layers) / pp);
              const to = Math.round(((s + 1) * m.layers) / pp) - 1;
              return (
                <div key={`${s}-${t}`} className="rounded-md border border-line bg-panel-2 p-2">
                  <div className="font-mono text-[11px] text-muted">GPU {s * tp + t}</div>
                  <div className="mt-1 flex h-6 overflow-hidden rounded-sm">
                    {Array.from({ length: Math.min(to - from + 1, 40) }).map((___, k) => (
                      <div key={k} className="flex-1 border-r border-panel" style={{ background: layerColors[s % layerColors.length], opacity: 0.35 + 0.65 / tp }} />
                    ))}
                  </div>
                  <div className="mt-1 text-[11px]">
                    layers {from}–{to}
                    {tp > 1 && <span className="text-muted"> · 1/{tp} of each matrix</span>}
                  </div>
                  <div className={`font-mono text-[11px] ${r.fits ? "text-muted" : "text-danger"}`}>{fmt.gb(r.perGpu)} weights</div>
                </div>
              );
            }),
          )}
        </div>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="GPUs" value={`${n}`} sub={`${fmt.gb(r.weightsGB)} total weights`} />
        <Stat label="Weights per GPU" value={fmt.gb(r.perGpu)} tone={r.fits ? "good" : "bad"} sub={r.fits ? "fits with room for KV" : `exceeds ~85% of ${g.vram} GB`} />
        <Stat label="Comm share of step" value={`${Math.round(((r.tComm + r.tPP) / r.total) * 100)}%`} tone={(r.tComm + r.tPP) / r.total > 0.3 ? "bad" : "good"} />
        <Stat label="Per-token latency" value={fmt.ms(r.total * 1000)} sub={`${(1 / r.total).toFixed(0)} tok/s per sequence`} />
      </div>
    </SimFrame>
  );
}
