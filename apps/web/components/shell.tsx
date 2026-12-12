"use client";

import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FileText,
  History,
  Layers,
  Search,
  Settings,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { Health } from "@/lib/schemas";

export type Section =
  | "overview"
  | "analysis"
  | "datasets"
  | "models"
  | "tools"
  | "runs"
  | "reports"
  | "health"
  | "settings";

export const NAV: { id: Section; label: string; icon: typeof BarChart3; badge?: string }[] = [
  { id: "overview", label: "Overview", icon: BarChart3 },
  { id: "analysis", label: "Analysis", icon: Search, badge: "PRIMARY" },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "models", label: "Models", icon: Cpu },
  { id: "tools", label: "Tools", icon: Layers },
  { id: "runs", label: "Runs", icon: History },
  { id: "reports", label: "Reports", icon: FileText },
  { id: "health", label: "System Health", icon: Activity },
  { id: "settings", label: "Settings", icon: Settings },
];

type ShellProps = {
  nav: Section;
  setNav: (section: Section) => void;
  health: Health | null;
};

export function Sidebar({ nav, setNav, health }: ShellProps) {
  return (
    <aside className="hidden lg:flex w-[260px] shrink-0 bg-zinc-900 text-zinc-100 flex-col sticky top-0 h-screen overflow-auto scrollbar-thin">
      <div className="px-5 pt-6 pb-4 border-b border-zinc-800">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-white text-zinc-900 flex items-center justify-center font-extrabold mono text-sm">SQ</div>
          <div>
            <div className="font-extrabold tracking-tight text-sm leading-none">SATQUERY AI</div>
            <div className="text-[11px] tracking-[0.14em] text-zinc-400 font-semibold mt-0.5">SIH26167 • ISRO</div>
          </div>
        </div>
        <div className="mt-3 inline-flex px-2 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-[11px] font-bold tracking-wide">
          ● AGENTIC ORCHESTRATION
        </div>
      </div>

      <nav aria-label="Sections" className="flex-1 px-3 py-4 space-y-1">
        {NAV.map((item) => {
          const Icon = item.icon;
          const active = nav === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setNav(item.id)}
              className={cn(
                "w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-semibold transition",
                active ? "bg-white text-zinc-900" : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
              )}
            >
              <Icon className="w-4 h-4" />
              <span className="flex-1 text-left">{item.label}</span>
              {item.badge && <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-amber-400 text-zinc-900 font-extrabold">{item.badge}</span>}
            </button>
          );
        })}
      </nav>

      <div className="p-3 border-t border-zinc-800 space-y-3">
        <div className="rounded-xl bg-zinc-800 p-3">
          <div className="text-xs font-bold flex items-center gap-2">
            <span className={cn("w-2 h-2 rounded-full", health?.status === "ok" ? "bg-emerald-400" : "bg-red-400")} />
            Backend {health?.status === "ok" ? `online v${health.version}` : health ? health.status : "checking…"}
          </div>
          <div className="text-[11px] text-zinc-400 mono mt-1">localhost:8000 • CORS open for dev</div>
        </div>
        <div className="text-[11px] mono text-zinc-400 text-center">SatQuery v1.0 • Deterministic-first • Offline-capable</div>
      </div>
    </aside>
  );
}

export function MobileBar({ nav, setNav }: Pick<ShellProps, "nav" | "setNav">) {
  return (
    <div className="lg:hidden fixed top-0 inset-x-0 z-40 bg-zinc-900 text-white flex items-center justify-between px-4 py-3">
      <div className="flex items-center gap-2">
        <div className="w-8 h-8 rounded-lg bg-white text-zinc-900 flex items-center justify-center font-extrabold mono text-xs">SQ</div>
        <span className="font-extrabold text-sm">SATQUERY AI</span>
      </div>
      <select
        value={nav}
        onChange={(e) => setNav(e.target.value as Section)}
        aria-label="Section"
        className="bg-zinc-800 border border-zinc-700 rounded-full px-3 py-1 text-sm"
      >
        {NAV.map((n) => (
          <option key={n.id} value={n.id}>
            {n.label}
          </option>
        ))}
      </select>
    </div>
  );
}
