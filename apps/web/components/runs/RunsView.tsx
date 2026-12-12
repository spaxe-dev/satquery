"use client";

import { Badge, Button, Card } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { AnalysisResponse } from "@/lib/schemas";

type Props = {
  recent: AnalysisResponse[];
  onOpenAnalysis: () => void;
};

export function RunsView({ recent, onOpenAnalysis }: Props) {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-4">
      <h1 className="text-2xl font-extrabold">Runs</h1>
      {recent.length === 0 ? (
        <div className="text-sm text-zinc-500">No runs yet. Go to Analysis and run a demo.</div>
      ) : (
        recent.map((r) => (
          <Card key={r.report_id} className="p-4">
            <div className="flex items-center justify-between">
              <div className="font-bold mono text-sm">{r.report_id}</div>
              <Badge className={cn(r.refused ? "bg-red-600 text-white" : "bg-emerald-700 text-white")}>{r.refused ? "refused" : r.task}</Badge>
            </div>
            <div className="text-sm mt-1">{r.query}</div>
            <div className="text-xs mono text-zinc-500 mt-1">
              {r.timestamp} • {r.tools_used.length} tools • overall {r.confidence.overall.toFixed(2)}
            </div>
          </Card>
        ))
      )}
      <Button variant="outline" onClick={onOpenAnalysis}>Go to Analysis</Button>
    </div>
  );
}
