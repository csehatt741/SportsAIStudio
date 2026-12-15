import { useCallback, useEffect, useState } from "react";
import { z } from "zod";
import { apiUrl } from "./api";
import type { ModelsState } from "./types";

const POLL_INTERVAL_MS = 1000;

const zModelStatus = z.enum([
  "valid",
  "missing",
  "invalid",
  "downloading",
  "verifying",
  "custom-ok",
  "custom-missing",
  "error",
]);

const zModelItemState = z
  .object({
    key: z.string(),
    file_name: z.string(),
    resolved_path: z.string(),
    expected_size: z.number().nullable(),
    downloaded_bytes: z.number().nullable(),
    percent: z.number().nullable(),
    is_custom: z.boolean(),
    status: zModelStatus,
    error_message: z.string().nullable(),
  })
  .transform((m) => ({
    key: m.key,
    fileName: m.file_name,
    resolvedPath: m.resolved_path,
    expectedSize: m.expected_size,
    downloadedBytes: m.downloaded_bytes,
    percent: m.percent,
    isCustom: m.is_custom,
    status: m.status,
    errorMessage: m.error_message,
  }));

const zModelsState = z
  .object({
    manifest_version: z.string().nullable(),
    manifest_tag: z.string().nullable(),
    checking: z.boolean(),
    downloading: z.boolean(),
    all_ready: z.boolean(),
    models: z.array(zModelItemState),
    error_message: z.string().nullable(),
  })
  .transform((s): ModelsState => ({
    manifestVersion: s.manifest_version,
    manifestTag: s.manifest_tag,
    checking: s.checking,
    downloading: s.downloading,
    allReady: s.all_ready,
    models: s.models,
    errorMessage: s.error_message,
  }));

async function extractErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json();
    if (body && typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Ignore non-JSON error body
  }
  return fallback;
}

export function useModels() {
  const [modelsState, setModelsState] = useState<ModelsState | null>(null);
  const [isRequestPending, setIsRequestPending] = useState(false);
  const [requestError, setRequestError] = useState<string | null>(null);

  const fetchModels = useCallback(async (signal?: AbortSignal) => {
    try {
      const response = await fetch(apiUrl("/models"), { signal });
      if (!response.ok) {
        const detail = await extractErrorDetail(response, `Failed to load models (${response.status})`);
        setRequestError(detail);
        return;
      }
      const parsed = zModelsState.parse(await response.json());
      setModelsState(parsed);
      setRequestError(null);
    } catch (error) {
      if (signal?.aborted) return;
      setRequestError(error instanceof Error ? error.message : "Failed to load models");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void fetchModels(controller.signal);
    return () => controller.abort();
  }, [fetchModels]);

  const shouldPoll = Boolean(modelsState?.checking || modelsState?.downloading);

  useEffect(() => {
    if (!shouldPoll) return;

    const controller = new AbortController();
    const timer = window.setInterval(() => {
      void fetchModels(controller.signal);
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
      controller.abort();
    };
  }, [shouldPoll, fetchModels]);

  const checkModels = useCallback(async (force = false) => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl("/models/check", force ? { force: true } : undefined), {
        method: "POST",
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to verify models"));
        return;
      }
      const parsed = zModelsState.parse(await response.json());
      setModelsState(parsed);
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to verify models");
    } finally {
      setIsRequestPending(false);
    }
  }, []);

  const ensureModels = useCallback(async () => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl("/models/ensure"), {
        method: "POST",
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to start model download"));
        return;
      }
      await fetchModels();
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to start model download");
    } finally {
      setIsRequestPending(false);
    }
  }, [fetchModels]);

  const cancelDownload = useCallback(async () => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl("/models/cancel"), {
        method: "POST",
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to cancel download"));
        return;
      }
      await fetchModels();
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to cancel download");
    } finally {
      setIsRequestPending(false);
    }
  }, [fetchModels]);

  const readyCount =
    modelsState?.models.filter((m) => m.status === "valid" || m.status === "custom-ok").length ?? 0;
  const totalCount = modelsState?.models.length ?? 0;
  const modelsReady = Boolean(modelsState?.allReady);
  const isBusy = Boolean(modelsState?.checking || modelsState?.downloading || isRequestPending);

  return {
    modelsState,
    modelsReady,
    readyCount,
    totalCount,
    isBusy,
    requestError,
    checkModels,
    ensureModels,
    cancelDownload,
  };
}
