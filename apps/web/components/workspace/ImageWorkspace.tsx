"use client";

import { useRef } from "react";
import { Image as ImageIcon, Upload, X } from "lucide-react";
import { Badge, Button, Card, CardHeader, CardTitle } from "@/components/ui";
import type { AnalysisWorkspaceState } from "@/hooks/useAnalysisWorkspace";

export function ImageWorkspace({ state }: { state: AnalysisWorkspaceState }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const { files, previews, result, addFiles, removeFile, clear } = state;

  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 whitespace-nowrap">
          <ImageIcon className="w-4 h-4" /> IMAGE WORKSPACE
        </CardTitle>
        <div className="flex items-center gap-2 shrink-0">
          <Badge className="bg-zinc-900 text-white mono whitespace-nowrap">{files.length}/4 images</Badge>
          <Button variant="outline" className="text-xs py-1 px-2" onClick={clear}>
            Clear
          </Button>
        </div>
      </CardHeader>

      <div
        role="button"
        tabIndex={0}
        aria-label="Upload imagery: drop files here or press Enter to browse"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          addFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        className="m-4 rounded-2xl border-2 border-dashed border-zinc-300 bg-zinc-50 hover:bg-zinc-100 focus-visible:ring-2 focus-visible:ring-zinc-900 focus-visible:outline-none transition p-7 text-center cursor-pointer"
      >
        <div className="w-10 h-10 rounded-xl bg-zinc-900 text-white flex items-center justify-center mx-auto">
          <Upload className="w-5 h-5" />
        </div>
        <div className="text-sm font-bold mt-2">Drop GeoTIFF / TIFF / PNG / JPEG here</div>
        <div className="text-xs text-zinc-500 mt-1">or click to browse — supports single, bi-temporal, and optical+SAR pairs</div>
        <div className="mt-3 flex flex-wrap justify-center gap-2 text-[11px] mono">
          <span className="px-2 py-1 bg-white border rounded-full">GeoTIFF ✓</span>
          <span className="px-2 py-1 bg-white border rounded-full">PNG (benchmarks)</span>
          <span className="px-2 py-1 bg-white border rounded-full">JPEG (benchmarks)</span>
        </div>
      </div>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".tif,.tiff,.png,.jpg,.jpeg"
        className="hidden"
        onChange={(e) => {
          addFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {files.length === 0 && result && (
        <div className="mx-4 mb-4 text-xs mono bg-zinc-50 border border-zinc-200 text-zinc-600 px-3 py-2 rounded-xl">
          Showing saved report {result.report_id} — evidence and trace are reloaded from the backend; the original uploads are not re-attached.
        </div>
      )}

      {files.length > 0 && (
        <div className="px-4 pb-4 grid grid-cols-2 md:grid-cols-3 gap-3">
          {files.map((f, i) => (
            <div key={`${f.name}-${i}`} className="relative rounded-xl overflow-hidden border border-zinc-200 bg-zinc-50 group">
              <img src={previews[i]} alt={f.name} className="w-full h-36 object-cover" />
              <div className="p-2">
                <div className="text-xs font-semibold truncate">{f.name}</div>
                <div className="text-[11px] mono text-zinc-500">{(f.size / 1024).toFixed(0)} KB • {f.type || "unknown"}</div>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  removeFile(i);
                }}
                aria-label={`Remove ${f.name}`}
                className="absolute top-1.5 right-1.5 w-7 h-7 rounded-full bg-black/70 text-white flex items-center justify-center"
              >
                <X className="w-4 h-4" />
              </button>
              <div className="absolute bottom-10 left-1.5 text-[10px] mono px-1.5 py-0.5 rounded-full bg-zinc-900 text-white">#{i + 1}</div>
            </div>
          ))}
        </div>
      )}

      {result && result.validation.warnings.length > 0 && (
        <div className="mx-4 mb-4 text-xs mono bg-amber-50 border border-amber-200 text-amber-800 px-3 py-2 rounded-xl">
          ⚠ {result.validation.warnings.join(" • ")}
        </div>
      )}
    </Card>
  );
}
