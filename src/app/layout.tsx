import type { Metadata } from "next";
import Link from "next/link";
import { IBM_Plex_Sans, JetBrains_Mono } from "next/font/google";
import { InlineScript } from "@/components/site/InlineScript";
import { ThemeToggle } from "@/components/site/ThemeToggle";
import { ProgressPill } from "@/components/site/ProgressPill";
import "./globals.css";

const sans = IBM_Plex_Sans({ variable: "--font-sans-face", subsets: ["latin"], weight: ["400", "500", "600", "700"] });
const mono = JetBrains_Mono({ variable: "--font-mono-face", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "AI Infra Field Guide", template: "%s · AI Infra Field Guide" },
  description:
    "A friendly, hands-on guide to AI infrastructure: how the machines behind AI work, learned through short lessons, browser simulators and labs. No GPU needed to start.",
};

const themeScript = `try{var t=localStorage.getItem("aiinfra:theme");if(t==="dark"||(!t&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;

const nav = [
  { href: "/tracks", label: "Tracks" },
  { href: "/learn", label: "Lessons" },
  { href: "/roadmap", label: "Roadmap" },
  { href: "/project", label: "Project" },
  { href: "/playground", label: "Playground" },
  { href: "/resources", label: "Resources" },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${sans.variable} ${mono.variable} h-full antialiased`}>
      <head>
        <InlineScript html={themeScript} />
      </head>
      <body className="flex min-h-full flex-col">
        <header className="sticky top-0 z-40 border-b border-line bg-bg/90 backdrop-blur">
          <div className="mx-auto flex h-14 max-w-7xl items-center gap-4 px-4">
            <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
              <span className="grid h-7 w-7 place-items-center rounded-lg bg-accent-soft font-mono text-[11px] font-bold text-accent">AI</span>
              <span className="hidden sm:inline">Infra Field Guide</span>
            </Link>
            <nav className="ml-2 flex items-center gap-1 overflow-x-auto text-sm">
              {nav.map((n) => (
                <Link key={n.href} href={n.href} className="whitespace-nowrap rounded-md px-2.5 py-1.5 text-muted hover:bg-panel-2 hover:text-fg">
                  {n.label}
                </Link>
              ))}
            </nav>
            <div className="ml-auto flex items-center gap-2">
              <ProgressPill />
              <ThemeToggle />
            </div>
          </div>
        </header>
        <main className="flex-1">{children}</main>
        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-6 text-xs text-muted">
            <span>Built for curious engineers. Progress and notes are stored only in your browser.</span>
            <span className="font-mono">numbers here are estimates · measure everything yourself</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
