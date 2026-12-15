import { useCallback, useEffect, useState } from "react";
import { z } from "zod";
import { apiUrl } from "./api";
import type { ModelRuntime, ModelsState } from "./types";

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

const zModelRuntime = z.enum(["onnx", "tensorrt"]);
const zActiveModelRuntime = z.enum(["onnx", "tensorrt", "custom"]);
const zTensorRtEngineStatus = z.enum(["none", "queued", "exporting", "ready", "stale", "error"]);

const zModelTensorRtState = z
  .object({
    status: zTensorRtEngineStatus,
    engine_file: z.string().nullable(),
    engine_path: z.string().nullable(),
    engine_size: z.number().nullable(),
    batch_size: z.number(),
    built_batch_size: z.number().nullable(),
    fp16: z.boolean(),
    built_fp16: z.boolean().nullable(),
    stale_reason: z.string().nullable(),
    error_message: z.string().nullable(),
  })
  .transform((t) => ({
    status: t.status,
    engineFile: t.engine_file,
    enginePath: t.engine_path,
    engineSize: t.engine_size,
    batchSize: t.batch_size,
    builtBatchSize: t.built_batch_size,
    fp16: t.fp16,
    builtFp16: t.built_fp16,
    staleReason: t.stale_reason,
    errorMessage: t.error_message,
  }));

const zTensorRtEnvironmentState = z
  .object({
    probed: z.boolean(),
    probing: z.boolean(),
    cuda_available: z.boolean(),
    gpu_name: z.string().nullable(),
    tensorrt_installed: z.boolean(),
    tensorrt_version: z.string().nullable(),
    exporting: z.boolean(),
    error_message: z.string().nullable(),
  })
  .transform((t) => ({
    probed: t.probed,
    probing: t.probing,
    cudaAvailable: t.cuda_available,
    gpuName: t.gpu_name,
    tensorrtInstalled: t.tensorrt_installed,
    tensorrtVersion: t.tensorrt_version,
    exporting: t.exporting,
    errorMessage: t.error_message,
  }));

const zModelItemState = z
  .object({
    type: z.string(),
    file_name: z.string(),
    resolved_path: z.string(),
    expected_size: z.number().nullable(),
    downloaded_bytes: z.number().nullable(),
    percent: z.number().nullable(),
    is_custom: z.boolean(),
    status: zModelStatus,
    preferred_runtime: zModelRuntime,
    active_runtime: zActiveModelRuntime,
    tensorrt: zModelTensorRtState,
    error_message: z.string().nullable(),
  })
  .transform((m) => ({
    type: m.type,
    fileName: m.file_name,
    resolvedPath: m.resolved_path,
    expectedSize: m.expected_size,
    downloadedBytes: m.downloaded_bytes,
    percent: m.percent,
    isCustom: m.is_custom,
    status: m.status,
    preferredRuntime: m.preferred_runtime,
    activeRuntime: m.active_runtime,
    tensorrt: m.tensorrt,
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
    tensorrt: zTensorRtEnvironmentState,
    error_message: z.string().nullable(),
  })
  .transform((s): ModelsState => ({
    manifestVersion: s.manifest_version,
    manifestTag: s.manifest_tag,
    checking: s.checking,
    downloading: s.downloading,
    allReady: s.all_ready,
    models: s.models,
    tensorrt: s.tensorrt,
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

  const shouldPoll = Boolean(
    modelsState?.checking ||
      modelsState?.downloading ||
      modelsState?.tensorrt.probing ||
      modelsState?.tensorrt.exporting,
  );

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
      const response = await fetch(apiUrl("/models/ensure/cancel"), {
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

  const exportTensorRt = useCallback(
    async (modelTypes?: string[]) => {
      setIsRequestPending(true);
      setRequestError(null);
      try {
        const hasSelection = Boolean(modelTypes && modelTypes.length > 0);
        const response = await fetch(apiUrl("/models/export/tensorrt"), {
          method: "POST",
          headers: hasSelection ? { "Content-Type": "application/json" } : undefined,
          body: hasSelection ? JSON.stringify(modelTypes) : undefined,
        });
        if (!response.ok) {
          setRequestError(await extractErrorDetail(response, "Failed to start TensorRT export"));
          return;
        }
        await fetchModels();
      } catch (error) {
        setRequestError(error instanceof Error ? error.message : "Failed to start TensorRT export");
      } finally {
        setIsRequestPending(false);
      }
    },
    [fetchModels],
  );

  const cancelTensorRtExport = useCallback(async () => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl("/models/export/cancel"), {
        method: "POST",
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to cancel TensorRT export"));
        return;
      }
      await fetchModels();
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to cancel TensorRT export");
    } finally {
      setIsRequestPending(false);
    }
  }, [fetchModels]);

  const setModelTensorRtFp16 = useCallback(async (modelType: string, fp16: boolean) => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl(`/models/${encodeURIComponent(modelType)}/tensorrt/fp16`), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(fp16),
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to update TensorRT precision"));
        return;
      }
      const parsed = zModelsState.parse(await response.json());
      setModelsState(parsed);
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to update TensorRT precision");
    } finally {
      setIsRequestPending(false);
    }
  }, []);

  const setModelRuntime = useCallback(async (modelType: string, runtime: ModelRuntime) => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(apiUrl(`/models/${encodeURIComponent(modelType)}/runtime`), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(runtime),
      });
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to update model runtime"));
        return;
      }
      const parsed = zModelsState.parse(await response.json());
      setModelsState(parsed);
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to update model runtime");
    } finally {
      setIsRequestPending(false);
    }
  }, []);

  const deleteTensorRtEngine = useCallback(async (modelType: string) => {
    setIsRequestPending(true);
    setRequestError(null);
    try {
      const response = await fetch(
        apiUrl(`/models/${encodeURIComponent(modelType)}/runtimes/tensorrt`),
        { method: "DELETE" },
      );
      if (!response.ok) {
        setRequestError(await extractErrorDetail(response, "Failed to delete TensorRT engine"));
        return;
      }
      const parsed = zModelsState.parse(await response.json());
      setModelsState(parsed);
    } catch (error) {
      setRequestError(error instanceof Error ? error.message : "Failed to delete TensorRT engine");
    } finally {
      setIsRequestPending(false);
    }
  }, []);

  const readyCount =
    modelsState?.models.filter((m) => m.status === "valid" || m.status === "custom-ok").length ?? 0;
  const totalCount = modelsState?.models.length ?? 0;
  const modelsReady = Boolean(modelsState?.allReady);
  const isExporting = Boolean(modelsState?.tensorrt.exporting);
  const isBusy = Boolean(
    modelsState?.checking ||
      modelsState?.downloading ||
      modelsState?.tensorrt.probing ||
      isExporting ||
      isRequestPending,
  );

  return {
    modelsState,
    modelsReady,
    readyCount,
    totalCount,
    isBusy,
    isExporting,
    requestError,
    checkModels,
    ensureModels,
    cancelDownload,
    exportTensorRt,
    cancelTensorRtExport,
    setModelTensorRtFp16,
    setModelRuntime,
    deleteTensorRtEngine,
  };
}
