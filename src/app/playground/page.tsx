import type { Metadata } from "next";
import Link from "next/link";
import { VramCalculator } from "@/components/sims/VramCalculator";
import { DecodeSpeedSim } from "@/components/sims/DecodeSpeedSim";
import { BatchingSim } from "@/components/sims/BatchingSim";
import { QuantExplorer } from "@/components/sims/QuantExplorer";
import { ParallelismViz } from "@/components/sims/ParallelismViz";
import { CapacitySim } from "@/components/sims/CapacitySim";
import { CostCalculator } from "@/components/sims/CostCalculator";
import { TrainingMemoryCalc } from "@/components/sims/TrainingMemoryCalc";
import { PyRunner } from "@/components/mdx/PyRunner";

export const metadata: Metadata = {
  title: "Playground",
  description: "Interactive simulators for GPU memory, decode speed, batching, quantization, parallelism, capacity and cost.",
};

const sections = [
  {
    id: "vram",
    title: "Will it fit?",
    module: "how-llm-inference-works",
    challenge: "Find the largest context length at which Llama 3.1 8B in BF16 can serve 32 users on a single L4. Then switch the KV cache to FP8. What changed, and why that much?",
    el: <VramCalculator />,
  },
  {
    id: "decode",
    title: "How fast will it generate?",
    module: "gpu-fundamentals",
    challenge: "At batch 1, does a 2× faster-FLOPs GPU help decode speed? Compare an L40S and an A100 80GB. What spec actually predicts the winner?",
    el: <DecodeSpeedSim />,
  },
  {
    id: "batching",
    title: "Why continuous batching won",
    module: "serving-performance",
    challenge: "Set variance to 0%. Is continuous batching still better? Now set it to 100%. Explain the difference in one sentence.",
    el: <BatchingSim />,
  },
  {
    id: "quant",
    title: "What does 4-bit actually do?",
    module: "quantization",
    challenge: "Add 3 big outliers with per-tensor scaling at 4 bits. How many weights become zero? Now switch to groups of 32. Why does that help so much?",
    el: <QuantExplorer />,
  },
  {
    id: "parallel",
    title: "Splitting a model across GPUs",
    module: "multi-gpu",
    challenge: "Serve Llama 70B on 4× H100 with TP=4 over NVLink, then over PCIe 4. Then try TP=2, PP=2 on PCIe. Which would you pick for a cheap PCIe box?",
    el: <ParallelismViz />,
  },
  {
    id: "capacity",
    title: "Where does latency explode?",
    module: "observability",
    challenge: "With 2 replicas, push the arrival rate until average latency doubles. What utilization were you at? This is why autoscalers target 60–75%, not 100%.",
    el: <CapacitySim />,
  },
  {
    id: "cost",
    title: "Self-host or API?",
    module: "cost-capacity",
    challenge: "Find the utilization where one H100 beats an API charging $0.50 in / $1.50 out per 1M tokens. Now add $3,000/month of engineer time. Still worth it?",
    el: <CostCalculator />,
  },
  {
    id: "training",
    title: "Fine-tuning memory",
    module: "finetuning-training-infra",
    challenge: "What's the smallest GPU that can QLoRA-tune Qwen2.5 14B at 4k context? Then full fine-tune Llama 8B: how many A100 80GBs with ZeRO-3?",
    el: <TrainingMemoryCalc />,
  },
];

const scratch = `
# A scratchpad. numpy is loaded. Try your own napkin math here.
import numpy as np

params = 8e9          # Llama 3.1 8B
bytes_per_param = 2   # BF16
bandwidth = 2.0e12    # A100 80GB ~2 TB/s

weights = params * bytes_per_param
t_token = weights / bandwidth
print(f"weights: {weights/1e9:.1f} GB")
print(f"lower bound per token at batch 1: {t_token*1000:.2f} ms  ->  {1/t_token:.0f} tok/s")
`;

export default function PlaygroundPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 py-10">
      <div className="font-mono text-xs uppercase tracking-widest text-muted">Playground</div>
      <h1 className="mt-2 text-4xl font-bold tracking-tight">Poke the systems. Break them. Explain why.</h1>
      <p className="mt-3 max-w-3xl text-lg text-muted">
        Every simulator comes with a challenge. Try to predict the answer before touching a slider.
      </p>

      <nav className="mt-6 flex flex-wrap gap-2">
        {[...sections.map((s) => ({ id: s.id, title: s.title })), { id: "python", title: "Python scratchpad" }].map((s) => (
          <a key={s.id} href={`#${s.id}`} className="rounded-full border border-line bg-panel px-3 py-1 text-sm hover:bg-panel-2">
            {s.title}
          </a>
        ))}
      </nav>

      <div className="mt-6 max-w-5xl">
        {sections.map((s) => (
          <section key={s.id} id={s.id} className="scroll-mt-20 pt-6">
            <h2 className="text-2xl font-bold tracking-tight">{s.title}</h2>
            <div className="mt-3 rounded-md border-l-4 border-violet bg-violet-soft px-4 py-3 text-sm">
              <b>Challenge:</b> {s.challenge}{" "}
              <Link href={`/learn/${s.module}`} className="text-violet underline-offset-2 hover:underline">
                (related lesson)
              </Link>
            </div>
            {s.el}
          </section>
        ))}
        <section id="python" className="scroll-mt-20 pt-6">
          <h2 className="text-2xl font-bold tracking-tight">Python scratchpad</h2>
          <p className="mt-2 text-muted">Real Python (Pyodide) running in your browser. CPU only, no network. Great for napkin math.</p>
          <PyRunner code={scratch} packages={["numpy"]} />
        </section>
      </div>
    </div>
  );
}
