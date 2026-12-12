"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { analyze, getReport, listReports } from "@/lib/api";
import { getDemo, loadDemoFiles } from "@/lib/demos";
import type { AnalysisResponse, StoredReport } from "@/lib/schemas";

const MAX_FILES = 4;
const MAX_RECENT = 8;

export type ReportsState = {
  status: "loading" | "ready" | "error";
  items: StoredReport[];
};

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong");

export function useAnalysisWorkspace() {
  const [query, setQueryState] = useState("");
  const [files, setFilesState] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [recent, setRecent] = useState<AnalysisResponse[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeDemo, setActiveDemo] = useState<number | null>(null);
  const [reports, setReports] = useState<ReportsState>({ status: "loading", items: [] });

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);

  const record = useCallback((res: AnalysisResponse) => {
    setResult(res);
    setRecent((prev) =>
      [res, ...prev.filter((r) => r.report_id !== res.report_id)].slice(0, MAX_RECENT)
    );
  }, []);

  const refreshReports = useCallback(async () => {
    setReports((prev) => ({ ...prev, status: "loading" }));
    try {
      setReports({ status: "ready", items: await listReports() });
    } catch {
      setReports((prev) => ({ ...prev, status: "error" }));
    }
  }, []);

  useEffect(() => {
    void refreshReports();
  }, [refreshReports, recent.length]);

  const setQuery = useCallback((value: string) => {
    setQueryState(value);
    setActiveDemo(null);
  }, []);

  const addFiles = useCallback((incoming: FileList | File[] | null) => {
    if (!incoming) return;
    const list = Array.from(incoming);
    setFilesState((prev) => [...prev, ...list].slice(0, MAX_FILES));
    setActiveDemo(null);
  }, []);

  const removeFile = useCallback((index: number) => {
    setFilesState((prev) => prev.filter((_, i) => i !== index));
    setActiveDemo(null);
  }, []);

  const run = useCallback(async () => {
    if (!query.trim() || files.length === 0) return false;
    setActiveDemo(null);
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      record(await analyze(query, files));
      return true;
    } catch (e) {
      setError(errorMessage(e));
      return false;
    } finally {
      setLoading(false);
    }
  }, [query, files, record]);

  const runDemo = useCallback(
    async (id: number) => {
      const demo = getDemo(id);
      if (!demo) return false;
      setQueryState(demo.query);
      setActiveDemo(id);
      setLoading(true);
      setError(null);
      setResult(null);
      try {
        const loaded = await loadDemoFiles(demo);
        setFilesState(loaded);
        record(await analyze(demo.query, loaded));
        return true;
      } catch (e) {
        setError(errorMessage(e));
        return false;
      } finally {
        setLoading(false);
      }
    },
    [record]
  );

  const openReport = useCallback(
    async (id: string) => {
      try {
        const report = await getReport(id);
        record(report);
        setQueryState(report.query);
        setFilesState([]);
        setActiveDemo(null);
        return null;
      } catch (e) {
        return errorMessage(e);
      }
    },
    [record]
  );

  const clear = useCallback(() => {
    setFilesState([]);
    setResult(null);
    setError(null);
    setActiveDemo(null);
  }, []);

  const avgLatencyMs = useMemo(() => {
    const measured = recent.filter((r) => typeof r.client_latency_ms === "number");
    if (measured.length === 0) return null;
    const total = measured.reduce((sum, r) => sum + (r.client_latency_ms ?? 0), 0);
    return Math.round(total / measured.length);
  }, [recent]);

  return {
    query,
    setQuery,
    files,
    previews,
    addFiles,
    removeFile,
    result,
    recent,
    loading,
    error,
    activeDemo,
    reports,
    refreshReports,
    run,
    runDemo,
    openReport,
    clear,
    avgLatencyMs,
  };
}

export type AnalysisWorkspaceState = ReturnType<typeof useAnalysisWorkspace>;
