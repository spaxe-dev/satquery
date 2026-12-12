"use client";

import { useState } from "react";
import { ExternalLink, Eye, Satellite } from "lucide-react";
import { Button, Card, CardHeader, CardTitle } from "@/components/ui";
import { ImageWorkspace } from "@/components/workspace/ImageWorkspace";
import { QueryComposer } from "@/components/workspace/QueryComposer";
import { AnalysisPlan } from "@/components/workspace/AnalysisPlan";
import { ExecutionTrace } from "@/components/analysis/ExecutionTrace";
import { ResultPanel } from "@/components/analysis/ResultPanel";
import { ConfidencePanel } from "@/components/analysis/ConfidencePanel";
import { ProvenancePanel } from "@/components/analysis/ProvenancePanel";
import { EvidenceView, type EvidenceTab } from "@/components/analysis/EvidenceView";
import { cn } from "@/lib/utils";
import type { AnalysisWorkspaceState } from "@/hooks/useAnalysisWorkspace";

const TABS: EvidenceTab[] = ["all", "change", "optical", "sar", "fusion", "ground"];

type Props = {
  state: AnalysisWorkspaceState;
  onRunDemo: (id: number) => void;
};

function statusLine(state: AnalysisWorkspaceState) {
  if (state.loading) return "Analyzing imagery…";
  if (!state.result) return "";
  const { tools_used, confidence, refused } = state.result;
  return refused
    ? "Analysis refused because the inputs are incompatible."
    : `Analysis complete: ${tools_used.length} tools, confidence ${confidence.overall.toFixed(2)}.`;
}

export function AnalysisWorkspace({ state, onRunDemo }: Props) {
  const [traceOpen, setTraceOpen] = useState(true);
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>("all");
  const [compare, setCompare] = useState(50);
  const { result } = state;

  return (
    <div className="max-w-[1480px] mx-auto px-4 lg:px-6 py-6">
      <div aria-live="polite" className="sr-only">
        {statusLine(state)}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight flex items-center gap-2">
            <Satellite className="w-6 h-6" /> Analysis Workspace
          </h1>
          <p className="text-sm text-zinc-500">Drop imagery, ask a question, inspect the agent&apos;s plan and evidence.</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={state.clear}>Clear</Button>
          <a href="/docs" target="_blank" className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-zinc-300 bg-white text-sm font-semibold">
            API Docs <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      <div className="grid grid-cols-12 gap-5">
        <div className="col-span-12 lg:col-span-7 space-y-5">
          <ImageWorkspace state={state} />
          <QueryComposer state={state} onRunDemo={onRunDemo} />

          <Card className="overflow-hidden">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Eye className="w-4 h-4" /> VISUAL EVIDENCE
              </CardTitle>
              <div className="flex gap-1 text-xs">
                {TABS.map((t) => (
                  <button
                    key={t}
                    onClick={() => setEvidenceTab(t)}
                    aria-pressed={evidenceTab === t}
                    className={cn("px-2.5 py-1 rounded-full border font-semibold capitalize", evidenceTab === t ? "bg-zinc-900 text-white border-zinc-900" : "bg-white hover:bg-zinc-50")}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </CardHeader>
            <div className="p-4">
              {!result ? (
                <div className="text-sm text-zinc-500 text-center py-10">Run an analysis to see change maps, optical/SAR overlays, and grounding boxes.</div>
              ) : (
                <EvidenceView result={result} tab={evidenceTab} compare={compare} setCompare={setCompare} />
              )}
            </div>
          </Card>
        </div>

        <div className="col-span-12 lg:col-span-5 space-y-5">
          <AnalysisPlan result={result} />
          <ExecutionTrace trace={result?.execution_trace ?? null} open={traceOpen} setOpen={setTraceOpen} />
          <ResultPanel result={result} />
          <ConfidencePanel confidence={result?.confidence ?? null} refused={result?.refused ?? false} />
          <ProvenancePanel result={result} />
        </div>
      </div>
    </div>
  );
}
