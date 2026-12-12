"use client";

import { ChevronDown, ChevronRight, Clock } from "lucide-react";
import { Card } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { ExecutionStep } from "@/lib/schemas";

type Props = {
  trace: ExecutionStep[] | null;
  open: boolean;
  setOpen: (open: boolean) => void;
};

export function ExecutionTrace({ trace, open, setOpen }: Props) {
  return (
    <Card className="overflow-hidden">
      <button onClick={() => setOpen(!open)} className="w-full flex items-center justify-between px-5 py-3.5 bg-zinc-900 text-zinc-100">
        <span className="font-bold text-sm tracking-wide flex items-center gap-2">
          <Clock className="w-4 h-4" /> EXECUTION TRACE
        </span>
        <span className="flex items-center gap-2 text-xs mono">
          auditable • deterministic {open ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        </span>
      </button>
      {open && (
        <div tabIndex={0} role="log" aria-label="Agent execution trace" className="p-4 mono text-xs leading-relaxed space-y-1.5 max-h-[380px] overflow-auto bg-zinc-900 text-zinc-100 scrollbar-thin">
          {!trace ? (
            <div className="text-zinc-400">Awaiting analysis… The agent will emit task → validation → tool selection → execution → fusion → confidence.</div>
          ) : (
            trace.map((s) => (
              <div key={s.step} className="flex gap-2">
                <span className={cn(s.status === "ok" ? "text-emerald-400" : s.status === "warn" ? "text-amber-400" : "text-red-400")}>
                  {s.status === "ok" ? "✓" : s.status === "warn" ? "⚠" : "✗"}
                </span>
                <span className="text-zinc-400">[{String(s.step).padStart(2, "0")}]</span>
                <span className="text-zinc-200">{s.action}</span>
                <span className="text-zinc-400">— {s.detail}</span>
                {s.tool && <span className="ml-auto px-1.5 py-0.5 rounded bg-zinc-800 border border-zinc-700">{s.tool}</span>}
              </div>
            ))
          )}
        </div>
      )}
    </Card>
  );
}
