"use client";

import { useMemo, useState } from "react";
import { GPUS, LineChart, NumberInput, SimFrame, Select, Slider, Stat, fmt } from "./kit";

export function CostCalculator() {
  const [gpuId, setGpuId] = useState("h100");
  const [price, setPrice] = useState(2.5);
  const [nGpu, setNGpu] = useState(1);
  const [tput, setTput] = useState(2500);
  const [util, setUtil] = useState(0.35);
  const [ratio, setRatio] = useState(3);
  const [apiIn, setApiIn] = useState(0.5);
  const [apiOut, setApiOut] = useState(1.5);
  const [ops, setOps] = useState(500);

  const r = useMemo(() => {
    const hourly = price * nGpu;
    const monthlyGpu = hourly * 730;
    const monthly = monthlyGpu + ops;
    const outPerMonth = tput * util * 3600 * 730; // output tokens actually served
    const inPerMonth = outPerMonth * ratio;
    const perMOut = (monthly / outPerMonth) * 1e6;
    const blendedSelf = (monthly / (outPerMonth + inPerMonth)) * 1e6;
    const apiMonthly = (inPerMonth / 1e6) * apiIn + (outPerMonth / 1e6) * apiOut;
    // break-even utilization: where API cost == self-hosted monthly cost
    const apiPerOutToken = (ratio * apiIn + apiOut) / 1e6;
    const fullOut = tput * 3600 * 730;
    const breakEvenUtil = monthly / (fullOut * apiPerOutToken);
    const curve: [number, number][] = [];
    const apiCurve: [number, number][] = [];
    for (let u = 0.02; u <= 1.0001; u += 0.02) {
      const out = fullOut * u;
      curve.push([Math.round(u * 100), monthly]);
      apiCurve.push([Math.round(u * 100), out * apiPerOutToken]);
    }
    return { hourly, monthly, outPerMonth, perMOut, blendedSelf, apiMonthly, breakEvenUtil, curve, apiCurve };
  }, [price, nGpu, tput, util, ratio, apiIn, apiOut, ops]);

  return (
    <SimFrame
      title="Cost per million tokens & self-host break-even"
      subtitle="Plug in your measured throughput. The answer is almost always decided by utilization."
      footer={
        <>
          Prices are placeholders. Use real quotes from your provider and real API list prices. Throughput should be
          your <i>benchmarked</i> aggregate output tokens/s at an acceptable latency, not the peak. &quot;Ops
          overhead&quot; covers storage, egress, monitoring, and a slice of an engineer&apos;s time, which is
          usually the cost people forget.
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Select
          label="GPU"
          value={gpuId}
          onChange={(v) => {
            setGpuId(v);
            const g = GPUS.find((x) => x.id === v);
            if (g && g.price) setPrice(g.price);
          }}
          options={GPUS.filter((g) => g.price > 0).map((g) => ({ value: g.id, label: g.name }))}
        />
        <NumberInput label="Price per GPU-hour" value={price} step={0.05} onChange={setPrice} suffix="$/h" />
        <Slider label="GPUs per replica × replicas" value={nGpu} min={1} max={16} onChange={setNGpu} />
        <NumberInput label="Measured throughput (all GPUs)" value={tput} step={100} onChange={setTput} suffix="out tok/s" />
        <Slider label="Average utilization" value={util} min={0.02} max={1} step={0.01} onChange={setUtil} format={(v) => `${Math.round(v * 100)}%`} hint="Real traffic is bursty. 20–40% average is common." />
        <Slider label="Input : output token ratio" value={ratio} min={0} max={20} step={0.5} onChange={setRatio} format={(v) => `${v} : 1`} />
        <NumberInput label="API price: input" value={apiIn} step={0.05} onChange={setApiIn} suffix="$/1M" />
        <NumberInput label="API price: output" value={apiOut} step={0.05} onChange={setApiOut} suffix="$/1M" />
        <NumberInput label="Ops overhead" value={ops} step={50} onChange={setOps} suffix="$/month" />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Self-host monthly" value={fmt.usd(r.monthly)} sub={`${fmt.usd(r.hourly)}/h GPUs + ops`} />
        <Stat label="Cost / 1M output tok" value={fmt.usd(r.perMOut)} sub={`blended in+out: ${fmt.usd(r.blendedSelf)}/1M`} />
        <Stat label="Same traffic via API" value={fmt.usd(r.apiMonthly)} tone={r.apiMonthly < r.monthly ? "good" : "bad"} sub={`${fmt.num(r.outPerMonth)} out tok/mo`} />
        <Stat
          label="Break-even utilization"
          value={r.breakEvenUtil > 1 ? "never" : `${Math.round(r.breakEvenUtil * 100)}%`}
          tone={r.breakEvenUtil > 1 ? "bad" : r.breakEvenUtil < util ? "good" : "warn"}
          sub="self-host wins above this"
        />
      </div>

      <div className="mt-5">
        <LineChart
          xLabel="average utilization (%)"
          yLabel="$ / month"
          marker={{ x: Math.round(util * 100), label: "you" }}
          series={[
            { name: "self-hosted (fixed)", color: "var(--info)", points: r.curve },
            { name: "API (pay per token)", color: "var(--warn)", points: r.apiCurve },
          ]}
        />
      </div>
    </SimFrame>
  );
}
