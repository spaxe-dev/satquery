"use client";

import { GroundingView } from "@/components/analysis/GroundingView";
import type { AnalysisResponse } from "@/lib/schemas";

export type EvidenceTab = "all" | "change" | "optical" | "sar" | "fusion" | "ground";

type Props = {
  result: AnalysisResponse | null;
  tab: EvidenceTab;
  compare: number;
  setCompare: (value: number) => void;
};

export function EvidenceView({ result, tab, compare, setCompare }: Props) {
  if (!result) return null;

  const hasChange = Boolean(result.change_map_b64);
  const hasOptical = Boolean(result.optical_overlay_b64);
  const hasSar = Boolean(result.sar_overlay_b64);
  const hasFused = Boolean(result.fused_overlay_b64);
  const hasGround = result.grounding_boxes.length > 0;
  const first = result.previews[0];
  const last = result.previews[result.previews.length - 1];

  const show = (t: EvidenceTab) => tab === "all" || tab === t;

  return (
    <div className="space-y-4">
      {result.previews.length > 0 && (
        <div className="grid grid-cols-2 gap-3">
          {result.previews.map((p, i) => (
            <div key={`${p.filename}-${i}`} className="rounded-xl overflow-hidden border border-zinc-200">
              <img src={`data:image/png;base64,${p.preview_b64}`} alt={p.filename} className="w-full h-40 object-cover" />
              <div className="px-2 py-1.5 bg-zinc-50 mono text-[11px] truncate">
                {p.filename} • {p.meta.width}×{p.meta.height} • {p.meta.modality}
              </div>
            </div>
          ))}
        </div>
      )}

      {show("change") && hasChange && result.previews.length >= 2 && (
        <div className="rounded-xl border border-zinc-200 overflow-hidden">
          <div className="px-3 py-2 bg-zinc-50 mono text-xs font-bold flex items-center justify-between">
            <span>BEFORE / AFTER COMPARISON</span>
            <span className="text-zinc-500">drag slider</span>
          </div>
          <div className="relative h-56 bg-zinc-900 overflow-hidden select-none">
            <img src={`data:image/png;base64,${result.previews[0].preview_b64}`} className="absolute inset-0 w-full h-full object-contain" alt="T1" />
            <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${compare}%)` }}>
              <img src={`data:image/png;base64,${result.previews[1].preview_b64}`} className="absolute inset-0 w-full h-full object-contain" alt="T2" />
            </div>
            <div className="absolute top-0 bottom-0 w-px -ml-px bg-white/80" style={{ left: `${compare}%` }} aria-hidden="true" />
            <input type="range" min={0} max={100} value={compare} onChange={(e) => setCompare(Number(e.target.value))} aria-label="Before/after split position" className="absolute bottom-2 left-1/2 -translate-x-1/2 w-3/4" />
            <div className="absolute top-2 left-2 mono text-[10px] bg-black/70 text-white px-2 py-1 rounded-full">T1</div>
            <div className="absolute top-2 right-2 mono text-[10px] bg-white/90 text-zinc-900 px-2 py-1 rounded-full">T2</div>
          </div>
          <div className="px-3 py-2 text-xs text-zinc-600">{result.change_description}</div>
        </div>
      )}

      {show("change") && hasChange && first && (
        <div className="rounded-xl border border-zinc-200 overflow-hidden">
          <div className="px-3 py-2 bg-zinc-50 mono text-xs font-bold">CHANGE MAP (JET) + MASK (RED)</div>
          <div className="grid grid-cols-2 gap-0">
            <img src={`data:image/png;base64,${result.change_map_b64}`} className="w-full h-56 object-contain bg-zinc-900" alt="change" />
            <div className="relative bg-zinc-100 flex items-center justify-center">
              <img src={`data:image/png;base64,${first.preview_b64}`} className="w-full h-56 object-contain opacity-60" alt="base" />
              <img src={`data:image/png;base64,${result.change_map_b64}`} className="absolute inset-0 w-full h-56 object-contain opacity-40 mix-blend-screen" alt="overlay" />
              <span className="absolute bottom-2 left-2 mono text-[10px] bg-red-600 text-white px-2 py-1 rounded-full">CHANGE OVERLAY</span>
            </div>
          </div>
        </div>
      )}

      {(show("optical") || show("sar")) && (hasOptical || hasSar) && (
        <div className="grid grid-cols-2 gap-3">
          {show("optical") && hasOptical && first && (
            <div className="rounded-xl border overflow-hidden">
              <div className="px-3 py-2 bg-sky-50 mono text-xs font-bold">OPTICAL — water regions</div>
              <div className="relative">
                <img src={`data:image/png;base64,${first.preview_b64}`} className="w-full h-48 object-contain bg-zinc-50" alt="optical base" />
                <img src={`data:image/png;base64,${result.optical_overlay_b64}`} className="absolute inset-0 w-full h-48 object-contain opacity-60" alt="optical overlay" />
              </div>
              <div className="px-3 py-2 text-xs mono">
                {result.optical_evidence
                  ? `water ${result.optical_evidence.water_pct}% • veg ${result.optical_evidence.veg_pct}% • built ${result.optical_evidence.built_pct}%`
                  : ""}
              </div>
            </div>
          )}
          {show("sar") && hasSar && last && (
            <div className="rounded-xl border overflow-hidden">
              <div className="px-3 py-2 bg-amber-50 mono text-xs font-bold">SAR — water (low backscatter)</div>
              <div className="relative">
                <img src={`data:image/png;base64,${last.preview_b64}`} className="w-full h-48 object-contain bg-zinc-900" alt="sar base" />
                <img src={`data:image/png;base64,${result.sar_overlay_b64}`} className="absolute inset-0 w-full h-48 object-contain opacity-60" alt="sar overlay" />
              </div>
              <div className="px-3 py-2 text-xs mono">
                {result.sar_evidence ? `water ${result.sar_evidence.water_pct}% • built ${result.sar_evidence.built_pct}% • CV ${result.sar_evidence.speckle_cv}` : ""}
              </div>
            </div>
          )}
        </div>
      )}

      {show("fusion") && hasFused && first && (
        <div className="rounded-xl border border-emerald-200 overflow-hidden">
          <div className="px-3 py-2 bg-emerald-50 mono text-xs font-bold">
            FUSED — high-confidence agreement (intersection) • IoU {result.fusion_evidence?.mean_iou ?? ""} • {result.fusion_evidence?.agreement_label ?? ""}
          </div>
          <div className="relative">
            <img src={`data:image/png;base64,${first.preview_b64}`} className="w-full h-56 object-contain bg-zinc-50" alt="fused base" />
            <img src={`data:image/png;base64,${result.fused_overlay_b64}`} className="absolute inset-0 w-full h-56 object-contain opacity-70" alt="fused" />
          </div>
          <div className="px-3 py-2 text-xs">{result.fusion_evidence?.corroboration || result.fused_statement || ""}</div>
        </div>
      )}

      {show("ground") && hasGround && <GroundingView result={result} />}

      {!hasChange && !hasOptical && !hasSar && !hasFused && !hasGround && (
        <div className="text-sm text-zinc-500 text-center py-6">No visual evidence for this task (e.g., pure VQA). Trace and answer contain the evidence.</div>
      )}
    </div>
  );
}
