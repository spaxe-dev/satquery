"use client";

import { useState } from "react";
import { MobileBar, Sidebar, type Section } from "@/components/shell";
import { Overview } from "@/components/workspace/Overview";
import { AnalysisWorkspace } from "@/components/workspace/AnalysisWorkspace";
import { ReportsView } from "@/components/reports/ReportsView";
import { RunsView } from "@/components/runs/RunsView";
import { DatasetsView, HealthView, ModelsView, SettingsView, ToolsView } from "@/components/views/StaticViews";
import { useAnalysisWorkspace } from "@/hooks/useAnalysisWorkspace";
import { useBackendInfo } from "@/hooks/useBackendInfo";

export default function Page() {
  const [nav, setNav] = useState<Section>("overview");
  const [reportError, setReportError] = useState<string | null>(null);
  const { health, registry } = useBackendInfo();
  const workspace = useAnalysisWorkspace();
  const openAnalysis = () => setNav("analysis");

  const runDemo = async (id: number) => {
    setNav("analysis");
    await workspace.runDemo(id);
  };

  return (
    <div className="flex min-h-screen">
      <Sidebar nav={nav} setNav={setNav} health={health} />
      <MobileBar nav={nav} setNav={setNav} />

      <main className="flex-1 min-w-0 lg:ml-0 mt-14 lg:mt-0">
        {nav === "overview" && (
          <Overview
            health={health}
            registry={registry}
            recent={workspace.recent}
            activeDemo={workspace.activeDemo}
            avgLatencyMs={workspace.avgLatencyMs}
            onRunDemo={runDemo}
            onOpenAnalysis={openAnalysis}
          />
        )}
        {nav === "analysis" && <AnalysisWorkspace state={workspace} onRunDemo={runDemo} />}
        {nav === "datasets" && <DatasetsView />}
        {nav === "models" && <ModelsView registry={registry} />}
        {nav === "tools" && <ToolsView />}
        {nav === "runs" && <RunsView recent={workspace.recent} onOpenAnalysis={openAnalysis} />}
        {nav === "reports" && (
          <ReportsView
            reports={workspace.reports}
            error={reportError}
            onRetry={() => {
              setReportError(null);
              void workspace.refreshReports();
            }}
            onOpen={async (id) => {
              setReportError(null);
              const failure = await workspace.openReport(id);
              if (failure) setReportError(failure);
              else setNav("analysis");
            }}
          />
        )}
        {nav === "health" && <HealthView health={health} registry={registry} />}
        {nav === "settings" && <SettingsView />}
      </main>
    </div>
  );
}
