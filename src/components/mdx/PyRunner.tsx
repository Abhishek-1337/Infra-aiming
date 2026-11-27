"use client";

import { useState } from "react";

const PYODIDE_VERSION = "0.27.2";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

type Pyodide = {
  runPythonAsync: (code: string) => Promise<unknown>;
  loadPackage: (pkgs: string[]) => Promise<void>;
  setStdout: (o: { batched: (s: string) => void }) => void;
  setStderr: (o: { batched: (s: string) => void }) => void;
};

declare global {
  interface Window {
    loadPyodide?: (opts: { indexURL: string }) => Promise<Pyodide>;
  }
}

let pyodidePromise: Promise<Pyodide> | null = null;

function loadScript(src: string) {
  return new Promise<void>((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error("Failed to load Pyodide from CDN"));
    document.head.appendChild(s);
  });
}

function getPyodide() {
  if (!pyodidePromise) {
    pyodidePromise = (async () => {
      if (!window.loadPyodide) await loadScript(`${PYODIDE_URL}pyodide.js`);
      return window.loadPyodide!({ indexURL: PYODIDE_URL });
    })();
    pyodidePromise.catch(() => {
      pyodidePromise = null;
    });
  }
  return pyodidePromise;
}

export function PyRunner({
  code: initial,
  packages = [],
  title,
}: {
  code: string;
  packages?: string[];
  title?: string;
}) {
  const start = initial.replace(/^\n/, "");
  const [code, setCode] = useState(start);
  const [out, setOut] = useState<string>("");
  const [status, setStatus] = useState<"idle" | "loading" | "running">("idle");

  async function run() {
    setOut("");
    setStatus("loading");
    try {
      const py = await getPyodide();
      if (packages.length) await py.loadPackage(packages);
      setStatus("running");
      let buf = "";
      py.setStdout({ batched: (s) => (buf += s + "\n") });
      py.setStderr({ batched: (s) => (buf += s + "\n") });
      const result = await py.runPythonAsync(code);
      if (result !== undefined && result !== null) buf += String(result) + "\n";
      setOut(buf || "(no output, use print())");
    } catch (e) {
      setOut(String(e instanceof Error ? e.message : e));
    } finally {
      setStatus("idle");
    }
  }

  const lines = code.split("\n").length;

  return (
    <div className="not-prose my-8 overflow-hidden rounded-lg border border-line bg-panel">
      <div className="flex items-center justify-between gap-3 border-b border-line bg-panel-2 px-4 py-2">
        <span className="font-mono text-xs font-semibold uppercase tracking-wider text-muted">
          {title ?? "Python · runs in your browser"}
        </span>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => {
              setCode(start);
              setOut("");
            }}
            className="rounded border border-line px-2.5 py-1 text-xs"
          >
            Reset
          </button>
          <button
            type="button"
            onClick={run}
            disabled={status !== "idle"}
            className="rounded bg-accent px-3 py-1 text-xs font-semibold text-white disabled:opacity-60 dark:text-black"
          >
            {status === "loading" ? "Loading Python…" : status === "running" ? "Running…" : "▶ Run"}
          </button>
        </div>
      </div>
      <textarea
        value={code}
        onChange={(e) => setCode(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault();
            run();
          }
          if (e.key === "Tab") {
            e.preventDefault();
            const t = e.currentTarget;
            const { selectionStart: s, selectionEnd: en } = t;
            const next = code.slice(0, s) + "    " + code.slice(en);
            setCode(next);
            requestAnimationFrame(() => t.setSelectionRange(s + 4, s + 4));
          }
        }}
        spellCheck={false}
        rows={Math.min(Math.max(lines, 6), 28)}
        className="block w-full resize-y bg-code-bg p-4 font-mono text-[13px] leading-relaxed text-code-fg outline-none"
      />
      {(out || status !== "idle") && (
        <pre className="max-h-80 overflow-auto border-t border-line bg-panel-2 p-4 font-mono text-[13px] leading-relaxed whitespace-pre-wrap">
          {status === "loading" ? "Downloading Python runtime (first run only, ~10 MB)…" : out}
        </pre>
      )}
      <div className="border-t border-line px-4 py-1.5 font-mono text-[11px] text-muted">
        Edit freely · Ctrl/⌘+Enter to run · CPU only (Pyodide)
        {packages.length > 0 && ` · packages: ${packages.join(", ")}`}
      </div>
    </div>
  );
}
