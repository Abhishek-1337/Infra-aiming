import type { MDXComponents } from "mdx/types";
import { Callout, Curiosity, GoDeeper, Hint, KeyIdea, NoGpu, Project, Solution, Step } from "@/components/mdx/blocks";
import { Lab, Notebook, Pre, Quiz } from "@/components/mdx/interactive";
import { PyRunner } from "@/components/mdx/PyRunner";
import { VramCalculator } from "@/components/sims/VramCalculator";
import { DecodeSpeedSim } from "@/components/sims/DecodeSpeedSim";
import { BatchingSim } from "@/components/sims/BatchingSim";
import { QuantExplorer } from "@/components/sims/QuantExplorer";
import { ParallelismViz } from "@/components/sims/ParallelismViz";
import { CostCalculator } from "@/components/sims/CostCalculator";
import { CapacitySim } from "@/components/sims/CapacitySim";
import { TrainingMemoryCalc } from "@/components/sims/TrainingMemoryCalc";

const components: MDXComponents = {
  pre: Pre,
  a: ({ href = "", ...rest }) =>
    href.startsWith("http") ? <a href={href} target="_blank" rel="noreferrer" {...rest} /> : <a href={href} {...rest} />,
  Callout,
  Curiosity,
  GoDeeper,
  Hint,
  KeyIdea,
  NoGpu,
  Project,
  Solution,
  Step,
  Lab,
  Notebook,
  Quiz,
  PyRunner,
  VramCalculator,
  DecodeSpeedSim,
  BatchingSim,
  QuantExplorer,
  ParallelismViz,
  CostCalculator,
  CapacitySim,
  TrainingMemoryCalc,
};

export function useMDXComponents(): MDXComponents {
  return components;
}
