"use client";

import { count } from "@/lib/format";
import type { AnalysisResponse } from "@/lib/schemas";

export function GroundingView({ result }: { result: AnalysisResponse }) {
  const preview = result.previews[0];
  if (!preview) return null;
  const { meta } = preview;
  const boxes = result.grounding_boxes;

  return (
    <div className="rounded-xl border overflow-hidden">
      <div className="px-3 py-2 bg-violet-50 mono text-xs font-bold">GROUNDING — {count(boxes.length, "box")}</div>
      <div className="relative w-full flex justify-center bg-zinc-50 p-2">
        <div className="relative inline-block">
          <img src={`data:image/png;base64,${preview.preview_b64}`} className="max-h-[320px] max-w-full object-contain" alt="ground" />
          <svg className="absolute inset-0 w-full h-full pointer-events-none">
            {boxes.map((b, i) => (
              <g key={i}>
                <rect
                  x={`${(b.x * 100) / meta.width}%`}
                  y={`${(b.y * 100) / meta.height}%`}
                  width={`${(b.w * 100) / meta.width}%`}
                  height={`${(b.h * 100) / meta.height}%`}
                  fill="none"
                  stroke="#7c3aed"
                  strokeWidth={2}
                  rx={4}
                />
                <text
                  x={`${(b.x * 100) / meta.width}%`}
                  y={`${(b.y * 100) / meta.height}%`}
                  dy={-4}
                  fill="#7c3aed"
                  fontSize={10}
                  fontWeight={800}
                  fontFamily="monospace"
                >
                  {b.label} {b.confidence}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>
      <div className="px-3 py-2 text-xs mono">
        Boxes: {boxes.map((b) => `${b.label} [${b.x},${b.y},${b.w},${b.h}] conf ${b.confidence}`).join(" • ")}
      </div>
    </div>
  );
}
