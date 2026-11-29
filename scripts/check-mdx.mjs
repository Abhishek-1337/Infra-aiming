// Usage: node scripts/check-mdx.mjs [module/lesson ...]  — compiles lesson MDX files and reports syntax errors.
import { compile } from "@mdx-js/mdx";
import remarkGfm from "remark-gfm";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";

const dir = path.join(process.cwd(), "src/content/lessons");
const known = new Set(["Callout","Curiosity","GoDeeper","Hint","KeyIdea","NoGpu","Project","Solution","Step","Lab","Notebook","Quiz","PyRunner","VramCalculator","DecodeSpeedSim","BatchingSim","QuantExplorer","ParallelismViz","CostCalculator","CapacitySim","TrainingMemoryCalc"]);
const args = process.argv.slice(2);
const files = args.length
  ? args.map((s) => (s.endsWith(".mdx") ? path.relative(dir, path.resolve(s)) : `${s}.mdx`))
  : (await readdir(dir, { recursive: true })).filter((f) => f.endsWith(".mdx")).sort();
let failed = 0;
for (const f of files) {
  const src = await readFile(path.join(dir, f), "utf8");
  try {
    await compile(src, { remarkPlugins: [remarkGfm] });
    const prose = src.replace(/```[\s\S]*?```/g, "").replace(/`[^`\n]*`/g, "");
    const used = [...prose.matchAll(/<([A-Z][A-Za-z]+)/g)].map((m) => m[1]);
    const unknown = [...new Set(used.filter((u) => !known.has(u)))];
    const ids = [...src.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
    const dup = ids.filter((x, i) => ids.indexOf(x) !== i);
    const msg = [unknown.length && `unknown components: ${unknown.join(", ")}`, dup.length && `duplicate ids: ${dup.join(", ")}`].filter(Boolean);
    if (msg.length) { failed++; console.log(`✗ ${f}: ${msg.join("; ")}`); }
    else console.log(`✓ ${f} (${src.split("\n").length} lines)`);
  } catch (e) {
    failed++;
    console.log(`✗ ${f}: ${e.message}${e.line ? ` (line ${e.line})` : ""}`);
  }
}
process.exit(failed ? 1 : 0);
