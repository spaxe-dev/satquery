import {
  AnalysisResponseSchema,
  StoredReportSchema,
  type AnalysisResponse,
  type Health,
  type Registry,
  type StoredReport,
} from "@/lib/schemas";
import { z } from "zod";

export type { AnalysisResponse, Health, Registry, StoredReport };

function failure(error: z.ZodError): string {
  const first = error.issues[0];
  const path = first?.path.join(".") || "payload";
  return `${path}: ${first?.message ?? "invalid response"}`;
}

function parse<T extends z.ZodTypeAny>(schema: T, payload: unknown, what: string): z.infer<T> {
  const parsed = schema.safeParse(payload);
  if (!parsed.success) throw new Error(`${what} response is not valid (${failure(parsed.error)})`);
  return parsed.data;
}

async function readJson(r: Response): Promise<unknown> {
  try {
    return await r.json();
  } catch {
    throw new Error(`Backend returned ${r.status} with a non-JSON body — is the API running on :8000?`);
  }
}

function detailOf(payload: unknown): string | null {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    return typeof detail === "string" ? detail : null;
  }
  return null;
}

export async function analyze(query: string, files: File[]): Promise<AnalysisResponse> {
  const body = new FormData();
  body.append("query", query);
  for (const f of files) body.append("images", f, f.name);

  const started = performance.now();
  const r = await fetch("/api/analyze", { method: "POST", body });
  const payload = await readJson(r);
  if (!r.ok) throw new Error(detailOf(payload) || `Analysis failed (${r.status})`);

  return {
    ...parse(AnalysisResponseSchema, payload, "Analysis"),
    client_latency_ms: Math.round(performance.now() - started),
  };
}

export async function getRegistry(): Promise<Registry> {
  const r = await fetch("/api/registry");
  if (!r.ok) throw new Error("Could not load the tool registry");
  return (await r.json()) as Registry;
}

export async function getHealth(): Promise<Health> {
  const r = await fetch("/api/health");
  if (!r.ok) throw new Error("Backend health check failed");
  return (await r.json()) as Health;
}

export async function listReports(): Promise<StoredReport[]> {
  const r = await fetch("/api/reports");
  const payload = await readJson(r);
  if (!r.ok) throw new Error(detailOf(payload) || `Could not list saved reports (${r.status})`);
  return parse(z.array(StoredReportSchema), payload, "Report list");
}

export async function getReport(id: string): Promise<AnalysisResponse> {
  const r = await fetch(`/api/reports/${id}`);
  const payload = await readJson(r);
  if (!r.ok) throw new Error(detailOf(payload) || `Could not load report ${id} (${r.status})`);
  return parse(AnalysisResponseSchema, payload, "Saved report");
}
