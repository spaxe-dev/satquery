"use client";

import { DEMOS } from "@/lib/demos";
import { count } from "@/lib/format";
import { cn } from "@/lib/utils";

type Props = {
  activeDemo: number | null;
  onRun: (id: number) => void;
  variant: "card" | "compact";
};

function tone(id: number, active: boolean, variant: Props["variant"]) {
  if (active) return "border-zinc-900 bg-zinc-900 text-white";
  if (id === 4) return "border-amber-300 bg-amber-50";
  if (id === 5) return "border-red-200 bg-red-50";
  return variant === "card" ? "border-zinc-200 bg-white" : "border-zinc-300 bg-white";
}

export function DemoButtons({ activeDemo, onRun, variant }: Props) {
  const card = variant === "card";
  return (
    <div className={cn("grid", card ? "grid-cols-2 lg:grid-cols-5 gap-3" : "grid-cols-5 gap-2 text-[11px]")}>
      {DEMOS.map((demo) => (
        <button
          key={demo.id}
          onClick={() => onRun(demo.id)}
          aria-pressed={activeDemo === demo.id}
          className={cn(
            card ? "rounded-2xl border-2 p-4 text-left hover:shadow-md transition" : "py-2 rounded-xl border font-bold",
            tone(demo.id, activeDemo === demo.id, variant)
          )}
        >
          <div className={cn("text-xs font-extrabold mono", !card && "text-[11px]")}>{demo.label}</div>
          <div className={cn("text-sm font-bold", !card && "font-normal text-[11px]")}>{demo.sub}</div>
          {card && (
            <>
              <div className="text-[11px] mt-1 leading-snug opacity-70 line-clamp-3">{demo.query}</div>
              <div className="mt-2 text-[11px] mono opacity-60">{count(demo.files.length, "image")}</div>
            </>
          )}
        </button>
      ))}
    </div>
  );
}
