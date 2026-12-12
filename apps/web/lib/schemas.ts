import { z } from "zod";

export const ConfidenceSchema = z.object({
  input_quality: z.number().min(0).max(1),
  model_confidence: z.number().min(0).max(1),
  evidence_agreement: z.number().min(0).max(1),
  cross_modal_support: z.number().min(0).max(1).nullish(),
  overall: z.number().min(0).max(1),
  is_heuristic: z.boolean(),
});

export const ExecutionStepSchema = z.object({
  step: z.number(),
  action: z.string(),
  detail: z.string(),
  status: z.enum(["ok", "warn", "error", "skipped"]),
  tool: z.string().nullish(),
  duration_ms: z.number().nullish(),
});

const RasterMetaSchema = z
  .object({
    width: z.number(),
    height: z.number(),
    modality: z.string(),
  })
  .passthrough();

const PreviewSchema = z.object({
  filename: z.string(),
  meta: RasterMetaSchema,
  preview_b64: z.string().nullish(),
});

const GroundingBoxSchema = z.object({
  x: z.number(),
  y: z.number(),
  w: z.number(),
  h: z.number(),
  label: z.string(),
  confidence: z.number(),
});

const ToolUsedSchema = z.object({
  tool_id: z.string(),
  tool_name: z.string().nullish(),
  reason: z.string(),
  params: z.record(z.unknown()).nullish(),
});

const OpticalEvidenceSchema = z
  .object({
    water_pct: z.number().nullish(),
    veg_pct: z.number().nullish(),
    built_pct: z.number().nullish(),
    evidence: z.unknown().nullish(),
  })
  .passthrough();

const SarEvidenceSchema = z
  .object({
    water_pct: z.number().nullish(),
    built_pct: z.number().nullish(),
    mean_backscatter: z.number().nullish(),
    speckle_cv: z.number().nullish(),
    evidence: z.unknown().nullish(),
  })
  .passthrough();

const FusionEvidenceSchema = z
  .object({
    mean_iou: z.number().nullish(),
    water_iou: z.number().nullish(),
    built_iou: z.number().nullish(),
    agreement_label: z.string().nullish(),
    corroboration: z.string().nullish(),
  })
  .passthrough();

const ValidationSchema = z
  .object({
    valid: z.boolean(),
    reason: z.string().nullish(),
    warnings: z.array(z.string()).default([]),
  })
  .passthrough();

export const AnalysisResponseSchema = z
  .object({
    task: z.string(),
    query: z.string().default(""),
    answer: z.string(),
    caption: z.string().nullish(),
    grounding_boxes: z.array(GroundingBoxSchema).default([]),
    change_description: z.string().nullish(),
    change_area_pct: z.number().nullish(),
    fused_statement: z.string().nullish(),
    change_map_b64: z.string().nullish(),
    optical_overlay_b64: z.string().nullish(),
    sar_overlay_b64: z.string().nullish(),
    fused_overlay_b64: z.string().nullish(),
    fused_union_b64: z.string().nullish(),
    confidence: ConfidenceSchema,
    execution_trace: z.array(ExecutionStepSchema),
    tools_used: z.array(ToolUsedSchema),
    validation: ValidationSchema,
    timestamp: z.string(),
    report_id: z.string(),
    refused: z.boolean(),
    vlm_attempted: z.boolean().nullish(),
    vlm_loaded: z.boolean().nullish(),
    vlm_generation_valid: z.boolean().nullish(),
    is_heuristic: z.boolean().nullish(),
    fallback_reason: z.string().nullish(),
    previews: z.array(PreviewSchema).default([]),
    optical_evidence: OpticalEvidenceSchema.nullish(),
    sar_evidence: SarEvidenceSchema.nullish(),
    fusion_evidence: FusionEvidenceSchema.nullish(),
  })
  .passthrough();

export const StoredReportSchema = z
  .object({
    report_id: z.string(),
    mtime: z.string(),
  })
  .passthrough();

export type Confidence = z.infer<typeof ConfidenceSchema>;
export type ExecutionStep = z.infer<typeof ExecutionStepSchema>;
export type GroundingBox = z.infer<typeof GroundingBoxSchema>;
export type Preview = z.infer<typeof PreviewSchema>;
export type Validation = z.infer<typeof ValidationSchema>;
export type AnalysisResponse = z.infer<typeof AnalysisResponseSchema> & {
  client_latency_ms?: number;
};
export type StoredReport = z.infer<typeof StoredReportSchema>;

export type Health = { status: string; version?: string; service?: string };
export type ToolSpec = {
  id: string;
  name: string;
  capability: string[];
  modality: string[];
  base_model: string;
  status: string;
};
export type Registry = { tools: ToolSpec[] };
