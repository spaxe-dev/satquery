"use client";

import { ExternalLink } from "lucide-react";
import { Button, Card } from "@/components/ui";
import type { ReportsState } from "@/hooks/useAnalysisWorkspace";

type Props = {
  reports: ReportsState;
  error: string | null;
  onOpen: (id: string) => void;
  onRetry: () => void;
};

export function ReportsView({ reports, error, onOpen, onRetry }: Props) {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-4">
      <h1 className="text-2xl font-extrabold">Reports</h1>
      <p className="text-sm text-zinc-500">
        The backend saves every analysis as <span className="mono">reports/report_&lt;id&gt;.json</span>. Open one to reload its answer, evidence and trace.
      </p>

      {error && (
        <div role="alert" className="text-sm bg-red-50 border border-red-200 text-red-800 px-3 py-2 rounded-xl">
          {error}
        </div>
      )}

      {reports.status === "error" && (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-3 text-sm bg-red-50 border border-red-200 text-red-800 px-3 py-2 rounded-xl">
          <span>Could not reach the report store on the backend.</span>
          <Button variant="outline" onClick={onRetry} className="text-xs py-1 px-2">Retry</Button>
        </div>
      )}

      {reports.items.length === 0 ? (
        <div className="text-sm text-zinc-500 mt-4">
          {reports.status === "loading" ? "Loading saved reports…" : reports.status === "error" ? "" : "No saved reports found. Run an analysis."}
        </div>
      ) : (
        <div className="space-y-2">
          {reports.items.map((r) => (
            <Card key={r.report_id} className="p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="font-mono text-sm font-bold">{r.report_id}.json</div>
                <div className="text-xs mono text-zinc-500">{r.mtime ? new Date(r.mtime).toLocaleString() : ""}</div>
              </div>
              <div className="flex gap-2 shrink-0">
                <a href={`/api/reports/${r.report_id}`} target="_blank" className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-zinc-300 bg-white text-sm font-semibold">
                  Raw JSON <ExternalLink className="w-3.5 h-3.5" />
                </a>
                <Button onClick={() => onOpen(r.report_id)} aria-label={`Open report ${r.report_id}`}>Open</Button>
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
