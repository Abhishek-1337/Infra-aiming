"use client";

export function ThemeToggle() {
  return (
    <button
      type="button"
      aria-label="Toggle dark mode"
      onClick={() => {
        const dark = document.documentElement.classList.toggle("dark");
        try {
          localStorage.setItem("aiinfra:theme", dark ? "dark" : "light");
        } catch {
          /* ignore */
        }
      }}
      className="rounded-md border border-line px-2 py-1 font-mono text-xs hover:bg-panel-2"
    >
      <span className="dark:hidden">☾ dark</span>
      <span className="hidden dark:inline">☀ light</span>
    </button>
  );
}
