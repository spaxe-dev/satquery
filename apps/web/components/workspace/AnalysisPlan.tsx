"use client";

import { Braces, ChevronRight } from "lucide-react";
import { Card, CardHeader, CardTitle } from "@/components/ui";
import type { AnalysisResponse } from "@/lib/schemas";

export function AnalysisPlan({ result }: { result: AnalysisResponse | null }) {
  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Braces className="w-4 h-4" /> ANALYSIS PLAN
        </CardTitle>
        <span className="text-xs mono px-2 py-1 rounded-full bg-zinc-900 text-white">{result ? result.task : "awaiting query"}</span>
      </CardHeader>
      <div className="p-4">
        {!result ? (
          <div className="text-sm text-zinc-600">
            Query → <span className="mono bg-zinc-100 px-1 rounded">classify</span> → <span className="mono bg-zinc-100 px-1 rounded">validate</span> → <span className="mono bg-zinc-100 px-1 rounded">plan tools</span> → <span className="mono bg-zinc-100 px-1 rounded">execute</span> → <span className="mono bg-zinc-100 px-1 rounded">fuse</span> → answer.
            <div className="mt-3 text-xs mono bg-zinc-900 text-zinc-100 p-3 rounded-xl">Validated plan will appear here with tool reasons and params — auditable per SIH trace requirement.</div>
          </div>
        ) : (
          <div className="space-y-2">
            <div className="flex flex-wrap gap-2">
              {result.tools_used.map((t, i) => (
                <div key={t.tool_id} className="flex items-center gap-2 px-3 py-2 rounded-xl bg-zinc-900 text-white text-xs mono">
                  <span className="w-6 h-6 rounded-full bg-white text-zinc-900 flex items-center justify-center font-extrabold">{i + 1}</span>
                  {t.tool_id}
                  {i < result.tools_used.length - 1 && <ChevronRight className="w-3 h-3 text-zinc-400" />}
                </div>
              ))}
              {result.tools_used.length === 0 && <span className="text-sm text-red-600">Refused — no tools executed. See trace for reason.</span>}
            </div>
            {result.tools_used.length > 0 && (
              <div className="text-xs mono bg-zinc-50 border rounded-xl p-3 space-y-1">
                {result.tools_used.map((t) => (
                  <div key={t.tool_id}>
                    <span className="font-bold">{t.tool_id}</span>: {t.reason} <span className="text-zinc-500">{JSON.stringify(t.params ?? {})}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </Card>
  );
}
