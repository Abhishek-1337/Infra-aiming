// Usage: node scripts/check-curriculum.mts — every track lesson exists, has an MDX file,
// and every prerequisite of a track lesson appears earlier in that track.
import { existsSync } from "node:fs";
import { lessons, tracks, getLesson } from "../src/lib/curriculum.ts";

let bad = 0;
for (const l of lessons) {
  if (!existsSync(`src/content/lessons/${l.module}/${l.slug}.mdx`)) { bad++; console.log(`✗ missing file for ${l.id}`); }
  for (const r of l.requires) if (!getLesson(r)) { bad++; console.log(`✗ ${l.id} requires unknown ${r}`); }
}
for (const t of tracks) {
  const seen = new Set<string>();
  for (const id of t.lessons) {
    const l = getLesson(id);
    if (!l) { bad++; console.log(`✗ [${t.id}] unknown lesson ${id}`); continue; }
    const missing = l.requires.filter((r) => !seen.has(r));
    if (missing.length) { bad++; console.log(`✗ [${t.id}] ${id} needs ${missing.join(", ")} earlier in the track`); }
    seen.add(id);
  }
  const mins = t.lessons.reduce((a, id) => a + (getLesson(id)?.minutes ?? 0), 0);
  console.log(`${bad ? " " : "✓"} ${t.id}: ${t.lessons.length} lessons, ${(mins / 60).toFixed(1)} h`);
}
process.exit(bad ? 1 : 0);
