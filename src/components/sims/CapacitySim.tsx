"use client";

import { useMemo, useState } from "react";
import { LineChart, SimFrame, Slider, Stat, fmt } from "./kit";

/** Erlang C: probability an arrival has to wait in an M/M/c queue. */
function erlangC(c: number, a: number) {
  // a = offered load = lambda / mu
  if (a >= c) return 1;
  let sum = 0;
  let term = 1;
  for (let k = 0; k < c; k++) {
    if (k > 0) term *= a / k;
    sum += term;
  }
  const last = (term * a) / c; // a^c / c!
  const top = last * (c / (c - a));
  return top / (sum + top);
}

function queue(lambda: number, service: number, servers: number) {
  const mu = 1 / service;
  const a = lambda / mu;
  const rho = a / servers;
  if (rho >= 1) return { rho, pWait: 1, wait: Infinity, latency: Infinity, p95: Infinity };
  const pWait = erlangC(servers, a);
  const wait = pWait / (servers * mu - lambda);
  // waiting time is exponential conditioned on waiting; approximate p95 of total
  const rate = servers * mu - lambda;
  const p95wait = pWait > 0.05 ? Math.log(pWait / 0.05) / rate : 0;
  return { rho, pWait, wait, latency: wait + service, p95: p95wait + service * 3 };
}

export function CapacitySim() {
  const [rps, setRps] = useState(4);
  const [service, setService] = useState(6);
  const [concurrency, setConcurrency] = useState(16);
  const [replicas, setReplicas] = useState(2);
  const [target, setTarget] = useState(0.7);

  const servers = concurrency * replicas;
  const q = useMemo(() => queue(rps, service, servers), [rps, service, servers]);
  const needed = Math.ceil((rps * service) / (concurrency * target));

  const curve = useMemo(() => {
    const pts: [number, number][] = [];
    const maxL = (servers / service) * 0.995;
    for (let i = 1; i <= 60; i++) {
      const l = (maxL * i) / 60;
      const x = queue(l, service, servers);
      pts.push([Number(l.toFixed(2)), Math.min(x.latency, service * 6)]);
    }
    return pts;
  }, [service, servers]);

  return (
    <SimFrame
      title="Capacity & queueing simulator"
      subtitle="Requests arrive randomly. Each replica can work on N requests at once. When does latency explode?"
      footer={
        <>
          Model: M/M/c queue (Erlang C) where c = replicas × max concurrent sequences per replica. It treats every
          request as taking the same average time regardless of load, which is optimistic for LLMs (a fuller batch
          makes every token slower). Still, it shows the most important shape in capacity planning: latency is flat,
          then hits a knee and goes vertical near 100% utilization.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Slider label="Arrival rate" value={rps} min={0.1} max={40} step={0.1} onChange={setRps} format={(v) => `${v.toFixed(1)} req/s`} />
        <Slider label="Avg time per request" value={service} min={0.5} max={30} step={0.5} onChange={setService} format={(v) => `${v} s`} hint="≈ TTFT + output_tokens × inter-token latency" />
        <Slider label="Max concurrent seqs per replica" value={concurrency} min={1} max={128} onChange={setConcurrency} hint="like vLLM --max-num-seqs" />
        <Slider label="Replicas" value={replicas} min={1} max={32} onChange={setReplicas} />
        <Slider label="Autoscaler target utilization" value={target} min={0.3} max={0.95} step={0.05} onChange={setTarget} format={(v) => `${Math.round(v * 100)}%`} />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Utilization" value={q.rho >= 1 ? "≥100%" : `${Math.round(q.rho * 100)}%`} tone={q.rho >= 1 ? "bad" : q.rho > 0.85 ? "warn" : "good"} />
        <Stat label="Chance of queueing" value={`${Math.round(q.pWait * 100)}%`} tone={q.pWait > 0.2 ? "warn" : "default"} />
        <Stat label="Avg latency" value={Number.isFinite(q.latency) ? fmt.ms(q.latency * 1000) : "∞ (overloaded)"} tone={Number.isFinite(q.latency) ? "default" : "bad"} sub={Number.isFinite(q.wait) ? `${fmt.ms(q.wait * 1000)} waiting in queue` : "queue grows forever"} />
        <Stat label="Replicas for target" value={`${needed}`} sub={`at ${Math.round(target * 100)}% utilization`} tone={needed <= replicas ? "good" : "warn"} />
      </div>

      <div className="mt-5">
        <LineChart
          xLabel="arrival rate (req/s)"
          yLabel="avg latency (s)"
          marker={{ x: Math.min(rps, (servers / service) * 0.995), label: "now" }}
          series={[{ name: `latency with ${replicas} replica(s)`, color: "var(--danger)", points: curve }]}
        />
      </div>
    </SimFrame>
  );
}
