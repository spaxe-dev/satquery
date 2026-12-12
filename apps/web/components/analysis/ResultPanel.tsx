"use client";

import { Badge, Card, CardHeader, CardTitle } from "@/components/ui";
import type { AnalysisResponse } from "@/lib/schemas";

export function ResultPanel({ result }: { result: AnalysisResponse | null }) {
  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <CardTitle>RESULT</CardTitle>
        {result && <Badge className="bg-zinc-900 text-white mono">{result.task}</Badge>}
      </CardHeader>
      <div className="p-5 space-y-4">
        {!result ? (
          <div className="text-sm text-zinc-500">—</div>
        ) : (
          <>
            <div>
              <div className="text-xs font-bold tracking-widest text-zinc-500">ANSWER</div>
              <div className="mt-2 text-sm leading-relaxed text-zinc-800 whitespace-pre-wrap">{result.answer}</div>
            </div>
            {result.caption && result.caption !== result.answer && (
              <div>
                <div className="text-xs font-bold tracking-widest text-zinc-500">CAPTION</div>
                <div className="mt-1 text-sm text-zinc-700 italic">{result.caption}</div>
              </div>
            )}
            {result.change_description && !result.answer.includes(result.change_description) && (
              <div>
                <div className="text-xs font-bold tracking-widest text-zinc-500">CHANGE ANALYSIS</div>
                <div className="mt-1 text-sm">
                  <span className="font-bold">{result.change_area_pct}% changed</span> — {result.change_description}
                </div>
              </div>
            )}
            {(result.fused_statement || result.fusion_evidence) && (
              <div>
                <div className="text-xs font-bold tracking-widest text-zinc-500">CROSS-MODAL FUSION</div>
                <div className="mt-1 text-sm">{result.fused_statement || JSON.stringify(result.fusion_evidence)}</div>
              </div>
            )}
          </>
        )}
      </div>
    </Card>
  );
}
