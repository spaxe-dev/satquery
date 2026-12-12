"use client";

import { Clock, Play } from "lucide-react";
import { Button, Card } from "@/components/ui";
import { DemoButtons } from "@/components/demos/DemoButtons";
import { count } from "@/lib/format";
import type { AnalysisWorkspaceState } from "@/hooks/useAnalysisWorkspace";

const PRESETS = [
  { label: "Describe land-cover", q: "Describe the land-cover and major objects visible in this image." },
  { label: "What changed?", q: "What changed between these two dates, and where did the change occur?" },
  { label: "Optical + SAR", q: "Use the optical and SAR images together to identify built-up and water-covered regions." },
  { label: "SAR corroborates?", q: "What changed between the two dates, and can the SAR imagery corroborate the change?" },
  { label: "Highlight water body", q: "Highlight the water body referred to in the query." },
];

type Props = {
  state: AnalysisWorkspaceState;
  onRunDemo: (id: number) => void;
};

export function QueryComposer({ state, onRunDemo }: Props) {
  const { query, setQuery, files, loading, error, activeDemo, run } = state;

  return (
    <Card className="p-5">
      <div className="font-bold text-sm">QUERY</div>
      <div className="text-xs text-zinc-500 mt-1">Natural language — the agent classifies intent and builds a validated execution plan.</div>
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        rows={3}
        placeholder="e.g. What changed between these two dates, and where did the change occur?  •  Use optical and SAR together to identify water..."
        className="mt-3 w-full rounded-xl border border-zinc-300 bg-zinc-50 focus:bg-white focus:ring-2 focus:ring-zinc-900 focus:border-zinc-900 outline-none px-3.5 py-3 text-sm"
      />
      <div className="mt-3 flex flex-wrap gap-2 text-xs">
        {PRESETS.map((p) => (
          <button
            key={p.q}
            onClick={() => setQuery(p.q)}
            title={p.q}
            aria-label={p.q}
            className="px-3 py-1.5 rounded-full border border-zinc-300 bg-white hover:bg-zinc-50 font-semibold text-xs"
          >
            {p.label}
          </button>
        ))}
      </div>
      <div className="mt-4 flex items-center gap-3">
        <Button
          onClick={() => void run()}
          disabled={loading || !query.trim() || files.length === 0}
          aria-busy={loading}
          className="flex-1 py-3 gap-2"
        >
          {loading ? <Clock className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />} {loading ? "ANALYZING…" : "ANALYZE"}
        </Button>
        <span className="text-xs text-zinc-500 mono">
          {count(files.length, "image")} • {query.length} chars
        </span>
      </div>

      <div className="mt-4">
        <DemoButtons variant="compact" activeDemo={activeDemo} onRun={onRunDemo} />
      </div>
      {error && (
        <div role="alert" className="mt-3 text-sm bg-red-50 border border-red-200 text-red-800 px-3 py-2 rounded-xl">
          Error: {error}
        </div>
      )}
    </Card>
  );
}
