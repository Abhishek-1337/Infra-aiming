# AI Infra Field Guide

A hands-on, curiosity-driven website for software engineers learning AI infrastructure, with a focus on self-hosting LLMs.

- **21 modules in 6 phases**: foundations → self-hosting LLMs → build your own engine → scale out → production platform → fine-tuning & capstone
- **tinyserve**, a running project: a small LLM inference engine you build from scratch (continuous batching, paged KV cache, chunked prefill), then profile, route, scale, deploy and secure. Reference implementation in `tinyserve/`, overview at `/project`
- **8 browser simulators**: VRAM, decode roofline, batching, quantization, parallelism, queueing/capacity, cost, training memory
- **Labs** with steps, hints and solutions; **quizzes**; **curiosity prompts**; **lab notebook**
- **Python in the browser** (Pyodide) for napkin-math exercises
- Progress, quiz scores and notes are saved in `localStorage` (no backend)

## Run

```bash
npm install
npm run dev        # http://localhost:3000
npm run build && npm start
```

## Structure

```
src/
  app/                    # pages: home, roadmap, learn/[slug], playground, resources
  content/modules/*.mdx   # lesson bodies (one file per module)
  lib/modules.ts          # module list: titles, phases, outcomes, tools (the roadmap source of truth)
  lib/progress.ts         # localStorage progress store
  components/mdx/         # Lab, Step, Hint, Solution, Quiz, Callout, Curiosity, GoDeeper, Notebook, PyRunner
  components/sims/        # the simulators + shared kit (GPU/model presets)
  mdx-components.tsx      # registers components so MDX files can use them without imports
scripts/check-mdx.mjs     # fast MDX syntax check: node scripts/check-mdx.mjs [slug]
tinyserve/                # reference implementation of the running project (Python, see tinyserve/README.md)
```

## Add or edit a lesson

1. Add an entry to `src/lib/modules.ts` (slug, phase, title, outcomes, tools).
2. Create `src/content/modules/<slug>.mdx`. Start with `## ` headings; the page header comes from `modules.ts`.
3. Use the components directly, for example:

```mdx
<Lab id="myslug-lab1" title="Do the thing" level="beginner" time="20 min" env="any GPU">

<Step n={1} title="First step">

Run `nvidia-smi`.

</Step>

<Hint>Look at the memory column.</Hint>
<Solution>It shows used / total memory.</Solution>

</Lab>

<Quiz id="myslug" questions={[{ q: "?", options: ["a", "b"], answer: 0, explain: "…" }]} />

<PyRunner packages={["numpy"]} code={`print("hello")`} />
```

4. Run `node scripts/check-mdx.mjs <slug>`, then `npm run build`.

MDX tips: `{` and `<` in prose are parsed as JSX, so put them in backticks. Leave blank lines around markdown inside components.

Simulator GPU/model numbers live in `src/components/sims/kit.tsx`. They are approximate, so update prices and specs as the market moves.
