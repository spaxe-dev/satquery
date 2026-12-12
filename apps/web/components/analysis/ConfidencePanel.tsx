"use client";

import { Card } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { Confidence } from "@/lib/schemas";

type Props = {
  confidence: Confidence | null;
  refused: boolean;
};

export function ConfidencePanel({ confidence, refused }: Props) {
  const rows: Array<readonly [string, number]> = confidence
    ? [
        ["Input quality", confidence.input_quality] as const,
        ["Model confidence", confidence.model_confidence] as const,
        ["Evidence agreement", confidence.evidence_agreement] as const,
        ...(confidence.cross_modal_support != null ? [["Cross-modal support", confidence.cross_modal_support] as const] : []),
        ["Overall", confidence.overall] as const,
      ]
    : [];

  return (
    <Card className="p-5">
      <div className="font-bold text-sm">
        CONFIDENCE <span className="text-xs font-normal text-zinc-500">— heuristic, not calibrated probability</span>
      </div>
      {!confidence ? (
        <div className="mt-3 text-sm text-zinc-500">No estimate yet.</div>
      ) : (
        <div className="mt-3 space-y-3">
          {rows.map(([label, value]) => (
            <div key={label} className="flex items-center gap-2">
              <div className="w-36 text-xs mono text-zinc-600">{label}</div>
              <div className="flex-1 h-2.5 bg-zinc-100 rounded-full overflow-hidden">
                <div className={cn("h-full", label === "Overall" ? "bg-emerald-700" : "bg-zinc-900")} style={{ width: `${value * 100}%` }} />
              </div>
              <div className="w-12 text-xs mono font-bold">{value.toFixed(2)}</div>
            </div>
          ))}
          <div className={cn("text-xs mono px-2 py-1 rounded-full inline-block", confidence.is_heuristic ? "text-amber-700 bg-amber-50 border border-amber-200" : "text-emerald-700 bg-emerald-50 border border-emerald-200")}>
            {confidence.is_heuristic ? "Heuristic confidence" : "Model confidence"}
          </div>
          {refused && <div className="text-xs bg-red-50 border border-red-200 text-red-800 px-3 py-2 rounded-xl">Refused — see validation reason in trace. This is intentional trust behavior.</div>}
        </div>
      )}
    </Card>
  );
}
