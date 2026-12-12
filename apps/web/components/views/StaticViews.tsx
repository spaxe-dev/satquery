"use client";

import { Activity, Layers, ShieldCheck } from "lucide-react";
import { Badge, Card } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { Health, Registry } from "@/lib/schemas";

const DATASETS = [
  { name: "EuroSAT RGB", role: "RS adaptation (verified 1500, 64×64, 10 classes)", path: "datasets/raw/eurosat/EuroSAT", status: "present", count: "150/class" },
  { name: "BigEarthNet / reBEN v2", role: "Primary per PS (590k, 120×120, S1+S2)", path: "datasets/raw/reben", status: "manifest + multimodal loader", count: "100-pair subset verified" },
  { name: "VRSBench", role: "Caption/Grounding/VQA eval", path: "HF xiang709/VRSBench", status: "scaffold", count: "placeholder" },
  { name: "RSVQA", role: "VQA training augment", path: "rsvqa.sylvainlobry.com", status: "scaffold", count: "placeholder" },
  { name: "CDVQA", role: "Change VQA eval (SECOND-based)", path: "github YZHJessica/CDVQA", status: "scaffold", count: "2968 pairs" },
  { name: "SEN1-2", role: "Cross-modal pretraining", path: "mediatum", status: "placeholder", count: "—" },
];

const TOOLS = [
  { id: "satquery-rs-vlm", caps: ["VQA", "Captioning", "Grounding"], inputs: "1 image", out: "answer, caption, boxes" },
  { id: "change-detector", caps: ["temporal change"], inputs: "T1, T2", out: "change map, mask, % , description" },
  { id: "optical-analyzer", caps: ["water", "built", "veg"], inputs: "optical", out: "masks, overlays" },
  { id: "sar-analyzer", caps: ["water", "built"], inputs: "SAR", out: "backscatter stats, masks" },
  { id: "fusion-engine", caps: ["IoU/Dice", "agreement"], inputs: "optical_res + sar_res", out: "fused masks, corroboration" },
];

const MODULES = [
  "packages/core/schemas.py — typed InputImage, RasterMetadata, AnalysisRequest/Plan/Result",
  "packages/models/adapter.py — ModelAdapter (Qwen/BLIP/heuristic swappable)",
  "packages/tools/base.py — SpecialistTool contract + registry by capability",
  "packages/agent/planner.py — query → intents → task → validated plan",
  "packages/geospatial/metadata.py — CRS, tiling, GSD foundations",
  "packages/observability/logger.py — structured logs with run_id",
  "apps/web — production dashboard (this app)",
  "apps/api — future extracted API (currently backend/app is wrapper)",
];

export function DatasetsView() {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-6">
      <h1 className="text-2xl font-extrabold">Datasets</h1>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {DATASETS.map((d) => (
          <Card key={d.name} className="p-4">
            <div className="font-bold">{d.name}</div>
            <div className="text-xs text-zinc-500 mt-1">{d.role}</div>
            <div className="text-xs mono mt-2 bg-zinc-50 border rounded-lg px-2 py-1">{d.path}</div>
            <div className="mt-2 flex items-center gap-2">
              <Badge className={cn(d.status === "present" ? "bg-emerald-700 text-white" : "bg-zinc-900 text-white")}>{d.status}</Badge>
              <span className="text-xs mono text-zinc-500">{d.count}</span>
            </div>
          </Card>
        ))}
      </div>
      <Card className="p-4">
        <div className="font-bold text-sm">How to prepare</div>
        <pre className="mt-2 text-xs mono bg-zinc-900 text-zinc-100 p-3 rounded-xl overflow-auto">
          python scripts/prepare_demo_data.py{`\n`}python scripts/download_eurosat.py --subset 1500{`\n`}python training/dataset_loader.py{`\n`}python training/train_lora_real.py --dataset eurosat --subset 1500 --dry_run
        </pre>
      </Card>
    </div>
  );
}

export function ModelsView({ registry }: { registry: Registry | null }) {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-6">
      <h1 className="text-2xl font-extrabold">Models</h1>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {(registry?.tools ?? []).map((t) => (
          <Card key={t.id} className="p-4">
            <div className="font-bold mono">{t.id}</div>
            <div className="text-sm font-semibold">{t.name}</div>
            <div className="text-xs text-zinc-500 mt-1">{t.capability.join(" • ")} • {t.modality.join("/")}</div>
            <div className="text-xs mono bg-zinc-50 border rounded-lg px-2 py-1 mt-2">base: {t.base_model}</div>
            <Badge className="mt-2 bg-emerald-700 text-white">{t.status}</Badge>
          </Card>
        ))}
      </div>
      <Card className="p-4">
        <div className="text-sm font-bold">Model abstraction</div>
        <p className="text-xs text-zinc-600 mt-1">
          App uses <span className="mono">packages/models/adapter.py::ModelAdapter</span> — orchestrator asks &quot;which model provides capability X?&quot; not &quot;call Qwen&quot;. Swappable: heuristic → BLIP LoRA → Qwen2-VL QLoRA → cloud model without rewriting the app. See <span className="mono">docs/MODEL_ARCHITECTURE.md</span>.
        </p>
      </Card>
    </div>
  );
}

export function ToolsView() {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-6">
      <h1 className="text-2xl font-extrabold">Tools</h1>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {TOOLS.map((t) => (
          <Card key={t.id} className="p-4">
            <div className="font-bold mono">{t.id}</div>
            <div className="text-xs mt-1">{t.caps.join(" • ")}</div>
            <div className="text-xs mono mt-2">inputs: {t.inputs} → outputs: {t.out}</div>
            <div className="text-xs mono mt-2 bg-zinc-50 border rounded-lg px-2 py-1">module: tools/{t.id.replace(/-/g, "_")}.py</div>
          </Card>
        ))}
      </div>
      <Card className="p-4">
        <div className="text-sm font-bold">Tool contract</div>
        <p className="text-xs text-zinc-600 mt-1">
          Every tool implements <span className="mono">packages/tools/base.py::SpecialistTool</span> (spec, execute, health, provenance, input validation). Registry selects by capability. See <span className="mono">docs/TOOL_ARCHITECTURE.md</span>.
        </p>
      </Card>
    </div>
  );
}

export function HealthView({ health, registry }: { health: Health | null; registry: Registry | null }) {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-4">
      <h1 className="text-2xl font-extrabold">System Health</h1>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="p-4">
          <div className="font-bold flex items-center gap-2"><Activity className="w-4 h-4" /> Backend</div>
          <div className="text-sm mono mt-2">{JSON.stringify(health ?? { status: "checking" }, null, 2)}</div>
        </Card>
        <Card className="p-4">
          <div className="font-bold flex items-center gap-2"><Layers className="w-4 h-4" /> Registry</div>
          <div className="text-sm mono mt-2">{registry ? `${registry.tools.length} tools` : "loading"}</div>
        </Card>
        <Card className="p-4">
          <div className="font-bold flex items-center gap-2"><ShieldCheck className="w-4 h-4" /> Observability</div>
          <div className="text-xs mt-2">Every analysis has run_id, request_id, timestamp, input metadata, query, plan, tools, models, params, latency, errors, warnings, outputs, confidence, provenance. See <span className="mono">packages/observability/logger.py</span>.</div>
        </Card>
      </div>
      <Card className="p-4">
        <div className="font-bold text-sm">Latest health probe</div>
        <pre className="text-xs mono bg-zinc-900 text-zinc-100 p-3 rounded-xl overflow-auto mt-2">{JSON.stringify({ health, registry: registry?.tools.map((t) => t.id) }, null, 2)}</pre>
      </Card>
    </div>
  );
}

export function SettingsView() {
  return (
    <div className="max-w-[1480px] mx-auto px-6 py-8 space-y-4">
      <h1 className="text-2xl font-extrabold">Settings</h1>
      <Card className="p-4">
        <div className="font-bold text-sm">Architecture</div>
        <p className="text-xs text-zinc-600 mt-1">This frontend is <span className="mono">apps/web</span> (Next.js 14, TypeScript, Tailwind, Lucide, Zod). Backend is FastAPI at <span className="mono">localhost:8000</span>. The original single-file UI remains at <span className="mono">frontend/dist/index.html</span> served by FastAPI for offline fallback.</p>
      </Card>
      <Card className="p-4">
        <div className="font-bold text-sm">What&apos;s modular now</div>
        <ul className="text-xs mono mt-2 space-y-1 list-disc pl-4">
          {MODULES.map((m) => <li key={m}>{m}</li>)}
        </ul>
      </Card>
    </div>
  );
}
