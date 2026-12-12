import type { AnalysisResponse } from "@/lib/schemas";

export function downloadReport(report: AnalysisResponse) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `SatQuery_report_${report.report_id}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}
