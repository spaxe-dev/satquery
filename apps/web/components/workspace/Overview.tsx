"use client";

import { BarChart3, CheckCircle2, Clock, ExternalLink, Globe, Layers, ShieldCheck, Sparkles, Zap } from "lucide-react";
import { Badge, Button, Card, CardHeader, CardTitle } from "@/components/ui";
import { DemoButtons } from "@/components/demos/DemoButtons";
import { cn } from "@/lib/utils";
import type { AnalysisResponse, Health, Registry } from "@/lib/schemas";

type Props = {
  health: Health | null;
  registry: Registry | null;
  recent: AnalysisResponse[];
  activeDemo: number | null;
  avgLatencyMs: number | null;
  onRunDemo: (id: number) => void;
  onOpenAnalysis: () => void;
};

const DATA_SOURCES = [
  { name: "Uploaded GeoTIFF", modality: "Optical/SAR", status: "ready" },
  { name: "Sentinel-2 (via STAC)", modality: "Optical 10m", status: "interface ready" },
  { name: "Sentinel-1", modality: "SAR", status: "interface ready" },
  { name: "Cartosat-2S", modality: "Optical sub-m", status: "eval set" },
  { name: "RISAT", modality: "SAR", status: "eval set" },
  { name: "BigEarthNet / reBEN", modality: "S1+S2 120×120", status: "adapter scaffold" },
];

export function Overview({ health, registry, recent, activeDemo, avgLatencyMs, onRunDemo, onOpenAnalysis }: Props) {
  const stats = [
    { label: "Analyses", value: recent.length, sub: "this session", icon: BarChart3, color: "bg-zinc-900 text-white" },
    { label: "Successful", value: recent.filter((r) => !r.refused).length, sub: "non-refused", icon: CheckCircle2, color: "bg-emerald-700 text-white" },
    { label: "Avg Latency", value: avgLatencyMs !== null ? `${avgLatencyMs}ms` : "—", sub: avgLatencyMs !== null ? "measured round trip" : "no runs yet", icon: Clock, color: "bg-white border text-zinc-900" },
    { label: "Tools", value: registry?.tools.length ?? 5, sub: "registry ready", icon: Layers, color: "bg-white border text-zinc-900" },
  ];

  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-3xl font-extrabold tracking-tight">Remote Sensing Intelligence</h1>
          <p className="text-zinc-500 mt-1">Ask satellite imagery a question. The agent selects specialist models, fuses evidence, and returns auditable results.</p>
        </div>
        <div className="flex gap-2">
          <Button onClick={onOpenAnalysis} className="gap-2">
            <Sparkles className="w-4 h-4" /> Open Analysis Workspace
          </Button>
          <a href="/api/registry" target="_blank" className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-zinc-300 bg-white text-sm font-semibold">
            Registry <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {stats.map((s) => (
          <Card key={s.label} className="p-4">
            <div className="flex items-center justify-between">
              <div className={cn("w-9 h-9 rounded-xl flex items-center justify-center", s.color)}>
                <s.icon className="w-4.5 h-4.5" />
              </div>
              <span className="text-[11px] mono px-2 py-1 rounded-full bg-zinc-100 border">{s.sub}</span>
            </div>
            <div className="mt-3 text-2xl font-extrabold">{s.value}</div>
            <div className="text-xs font-semibold text-zinc-500">{s.label}</div>
          </Card>
        ))}
      </div>

      <div className="grid grid-cols-12 gap-5">
        <Card className="col-span-12 lg:col-span-8 p-0 overflow-hidden">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Zap className="w-4 h-4" /> Quick Start — 5 Verified Demos
            </CardTitle>
            <span className="text-xs mono px-2 py-1 rounded-full bg-amber-50 border border-amber-200 text-amber-700">click to run end-to-end</span>
          </CardHeader>
          <div className="p-4">
            <DemoButtons variant="card" activeDemo={activeDemo} onRun={onRunDemo} />
          </div>
          <div className="px-4 pb-4 text-xs text-zinc-600">
            Demos fetch from <span className="mono bg-zinc-100 px-1.5 py-0.5 rounded">/data/demo</span> via FastAPI static mount (not SPA fallback) — validated by <span className="mono">test_demo_static.py</span>.
          </div>
        </Card>

        <Card className="col-span-12 lg:col-span-4 p-0 overflow-hidden">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4" /> System Health
            </CardTitle>
            <Badge className={cn(health?.status === "ok" ? "bg-emerald-700 text-white" : "bg-red-600 text-white")}>
              {health?.status === "ok" ? "● healthy" : "● checking"}
            </Badge>
          </CardHeader>
          <div className="p-4 space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-zinc-500">Backend</span>
              <span className="font-semibold mono">{health?.status ?? "—"} {health?.version ? `v${health.version}` : ""}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-500">Registry</span>
              <span className="font-semibold mono">{registry ? `${registry.tools.length} tools` : "loading"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-500">Agent</span>
              <span className="font-semibold">deterministic-first</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-500">Models</span>
              <span className="font-semibold mono">heuristic + LoRA-swappable</span>
            </div>
            <div className="pt-3 border-t text-xs text-zinc-500">
              Confidence is always labeled <span className="font-bold text-amber-700">heuristic</span> when not from a fine-tuned checkpoint. See <span className="mono">docs/MODEL_CARD.md</span>.
            </div>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-12 gap-5">
        <Card className="col-span-12 lg:col-span-7 p-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Recent Analyses</CardTitle>
            <span className="text-xs mono px-2 py-1 rounded-full bg-zinc-100 border">{recent.length} in session</span>
          </CardHeader>
          <div className="divide-y">
            {recent.length === 0 ? (
              <div className="p-10 text-center text-sm text-zinc-500">No analyses yet — run a demo or open the Analysis workspace.</div>
            ) : (
              recent.map((r) => (
                <div key={r.report_id} className="px-4 py-3 flex items-center gap-3">
                  <div className={cn("w-2.5 h-2.5 rounded-full", r.refused ? "bg-red-500" : "bg-emerald-500")} />
                  <div className="flex-1 min-w-0">
                    <div className="text-sm font-semibold truncate">{r.query}</div>
                    <div className="text-xs mono text-zinc-500">
                      {r.task} • {r.tools_used.length} tools • conf {r.confidence.overall.toFixed(2)} {r.confidence.is_heuristic ? "(heuristic)" : ""} • {new Date(r.timestamp).toLocaleTimeString()}
                    </div>
                  </div>
                  <Badge className="bg-zinc-900 text-white mono text-[11px]">{r.report_id}</Badge>
                </div>
              ))
            )}
          </div>
        </Card>

        <Card className="col-span-12 lg:col-span-5 p-0 overflow-hidden">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Globe className="w-4 h-4" /> Data Sources
            </CardTitle>
          </CardHeader>
          <div className="p-4 grid grid-cols-2 gap-3 text-xs">
            {DATA_SOURCES.map((s) => (
              <div key={s.name} className="rounded-xl border bg-zinc-50 p-3">
                <div className="font-bold">{s.name}</div>
                <div className="mono text-zinc-500">{s.modality}</div>
                <div className={cn("mt-1 inline-flex px-2 py-0.5 rounded-full text-[11px] font-bold", s.status === "ready" ? "bg-emerald-700 text-white" : "bg-zinc-900 text-white")}>{s.status}</div>
              </div>
            ))}
          </div>
          <div className="px-4 pb-4 text-xs text-zinc-600">
            Future integrations are via <span className="mono">packages/geospatial</span> and <span className="mono">DataSource → Connector → Catalog → Asset</span> — see <span className="mono">docs/DATA_AND_INTEGRATION_ROADMAP.md</span>.
          </div>
        </Card>
      </div>
    </div>
  );
}
