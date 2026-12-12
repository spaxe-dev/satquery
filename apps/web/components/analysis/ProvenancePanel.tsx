"use client";

import { Download, FileText } from "lucide-react";
import { Button, Card } from "@/components/ui";
import { downloadReport } from "@/lib/download";
import type { AnalysisResponse } from "@/lib/schemas";

export function ProvenancePanel({ result }: { result: AnalysisResponse | null }) {
  return (
    <Card className="p-5">
      <div className="font-bold text-sm">PROVENANCE</div>
      {!result ? (
        <div className="text-sm text-zinc-500 mt-2">Models / tools / versions / parameters will appear after analysis.</div>
      ) : (
        <div className="mt-3 space-y-2 text-xs mono">
          <div className="flex flex-wrap gap-2">
            {result.tools_used.map((t) => (
              <span key={t.tool_id} className="px-2.5 py-1.5 rounded-full bg-zinc-900 text-white">
                {t.tool_id}
              </span>
            ))}
          </div>
          <div className="bg-zinc-50 border rounded-xl p-3 space-y-1">
            <div>report_id: {result.report_id}</div>
            <div>timestamp: {result.timestamp}</div>
            <div>is_heuristic: {String(result.is_heuristic ?? result.confidence.is_heuristic)}</div>
            <div>vlm: attempted={String(result.vlm_attempted)} loaded={String(result.vlm_loaded)} valid={String(result.vlm_generation_valid)}</div>
            {result.fallback_reason && <div>fallback: {result.fallback_reason}</div>}
          </div>
          <div className="flex gap-2">
            <Button onClick={() => downloadReport(result)} className="flex-1 gap-2 text-xs">
              <Download className="w-4 h-4" /> JSON Report
            </Button>
            <Button
              variant="outline"
              onClick={() => alert("PDF: JSON is primary per PS. For PDF, run python scripts/generate_pdf.py " + result.report_id + " or use browser Print → Save as PDF.")}
              className="flex-1 gap-2 text-xs"
            >
              <FileText className="w-4 h-4" /> PDF
            </Button>
          </div>
        </div>
      )}
    </Card>
  );
}
