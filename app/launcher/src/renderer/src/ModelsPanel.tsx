import { useCallback, useEffect, useState } from "react";
import {
  Badge,
  Box,
  Button,
  CloseButton,
  Flex,
  HStack,
  Progress,
  Table,
  Text,
} from "@chakra-ui/react";
import type {
  ModelItemState,
  ModelRuntime,
  ModelsState,
  ModelStatus,
  TensorRtEngineStatus,
} from "@shared/ipc";

const MIN_PANEL_HEIGHT = 160;
const DEFAULT_PANEL_HEIGHT = 350;
const MIN_TERMINAL_SPACE = 200;
const HEIGHT_STORAGE_KEY = "launcher:models-panel-height";

function getMaxPanelHeight(): number {
  return Math.max(MIN_PANEL_HEIGHT, window.innerHeight - MIN_TERMINAL_SPACE);
}

function clampHeight(height: number): number {
  return Math.min(getMaxPanelHeight(), Math.max(MIN_PANEL_HEIGHT, height));
}

function loadInitialHeight(): number {
  try {
    const saved = window.localStorage.getItem(HEIGHT_STORAGE_KEY);
    if (saved) {
      const parsed = Number(saved);
      if (Number.isFinite(parsed) && parsed > 0) {
        return clampHeight(parsed);
      }
    }
  } catch {
    // Ignore storage errors
  }
  return clampHeight(DEFAULT_PANEL_HEIGHT);
}

interface ModelsPanelProps {
  modelsState: ModelsState;
  disabled: boolean;
  backendActive: boolean;
  onClose: () => void;
  onCheckModels: () => void;
  onEnsureModels: (modelKeys?: string[]) => void;
  onCancelDownload: () => void;
  onOpenModelsDir: () => void;
  onInstallTensorRt: () => void;
  onExportTensorRt: (modelKeys?: string[]) => void;
  onCancelTensorRtExport: () => void;
  onSetTensorRtFp16: (fp16: boolean) => void;
  onSetModelRuntime: (modelKey: string, runtime: ModelRuntime) => void;
  onDeleteTensorRtEngine: (modelKey: string) => void;
  onRestartBackend: () => void;
}

const STATUS_META: Record<ModelStatus, { label: string; colorPalette: string }> = {
  valid: { label: "Ready", colorPalette: "green" },
  missing: { label: "Missing", colorPalette: "orange" },
  invalid: { label: "Invalid", colorPalette: "red" },
  downloading: { label: "Downloading", colorPalette: "blue" },
  verifying: { label: "Verifying", colorPalette: "blue" },
  "custom-ok": { label: "Custom", colorPalette: "purple" },
  "custom-missing": { label: "Custom Missing", colorPalette: "red" },
  error: { label: "Error", colorPalette: "red" },
};

const TRT_STATUS_META: Record<TensorRtEngineStatus, { label: string; colorPalette: string }> = {
  none: { label: "Not exported", colorPalette: "gray" },
  queued: { label: "Queued", colorPalette: "blue" },
  exporting: { label: "Exporting...", colorPalette: "blue" },
  ready: { label: "Ready", colorPalette: "green" },
  stale: { label: "Stale", colorPalette: "orange" },
  error: { label: "Error", colorPalette: "red" },
};

export function formatBytes(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(1)} MB`;
}

function needsDownload(item: ModelItemState): boolean {
  return !item.isCustom && (item.status === "missing" || item.status === "invalid" || item.status === "error");
}

function needsExport(item: ModelItemState, targetFp16: boolean): boolean {
  if (item.isCustom) return false;
  if (item.tensorrt.status !== "ready") return true;
  if (item.tensorrt.fp16 !== null && item.tensorrt.fp16 !== targetFp16) return true;
  if (item.tensorrt.builtBatchSize !== null && item.tensorrt.builtBatchSize !== item.tensorrt.batchSize) return true;
  return false;
}

export function ModelsPanel({
  modelsState,
  disabled,
  backendActive,
  onClose,
  onCheckModels,
  onEnsureModels,
  onCancelDownload,
  onOpenModelsDir,
  onInstallTensorRt,
  onExportTensorRt,
  onCancelTensorRtExport,
  onSetTensorRtFp16,
  onSetModelRuntime,
  onDeleteTensorRtEngine,
  onRestartBackend,
}: ModelsPanelProps) {
  const trt = modelsState.tensorrt;
  const downloadableModels = modelsState.models.filter(needsDownload);
  const exportableModels = modelsState.models.filter((m) => needsExport(m, trt.fp16));
  const readyCount = modelsState.models.filter(
    (m) => m.status === "valid" || m.status === "custom-ok",
  ).length;
  const totalCount = modelsState.models.length;
  const isBusy =
    disabled ||
    modelsState.checking ||
    modelsState.downloading ||
    trt.installingRuntime ||
    trt.exporting;

  const [height, setHeight] = useState<number>(loadInitialHeight);
  const [isResizing, setIsResizing] = useState(false);

  useEffect(() => {
    const handleWindowResize = () => {
      setHeight((prev) => clampHeight(prev));
    };
    window.addEventListener("resize", handleWindowResize);
    return () => window.removeEventListener("resize", handleWindowResize);
  }, []);

  const handleResizeStart = useCallback(
    (event: React.MouseEvent<HTMLDivElement>) => {
      event.preventDefault();
      const startY = event.clientY;
      const startHeight = height;
      let latestHeight = startHeight;

      setIsResizing(true);
      document.body.style.cursor = "row-resize";
      document.body.style.userSelect = "none";

      const handleMouseMove = (moveEvent: MouseEvent) => {
        latestHeight = clampHeight(startHeight + (moveEvent.clientY - startY));
        setHeight(latestHeight);
      };

      const handleMouseUp = () => {
        window.removeEventListener("mousemove", handleMouseMove);
        window.removeEventListener("mouseup", handleMouseUp);
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
        setIsResizing(false);
        try {
          window.localStorage.setItem(HEIGHT_STORAGE_KEY, String(Math.round(latestHeight)));
        } catch {
          // Ignore storage errors
        }
      };

      window.addEventListener("mousemove", handleMouseMove);
      window.addEventListener("mouseup", handleMouseUp);
    },
    [height],
  );

  const exportBlockedReason = backendActive ? "Stop the backend before exporting to TensorRT" : undefined;
  const canExport = trt.cudaAvailable && trt.tensorrtInstalled && !backendActive && !isBusy;

  return (
    <Flex
      direction="column"
      h={`${height}px`}
      flexShrink={0}
      bg="#12151e"
      borderBottomWidth="1px"
      borderColor="#262b38"
      position="relative"
    >
      <Flex direction="column" flex={1} minH={0} px={3.5} pt={2.5} pb={1.5}>
        <Flex align="center" justify="space-between" gap={3} wrap="wrap" mb={2} flexShrink={0}>
          <HStack gap={2.5} wrap="wrap">
            <Text fontSize="sm" fontWeight="semibold" color="gray.100">
              Models
            </Text>
            {modelsState.manifestTag && (
              <Badge size="sm" variant="subtle" colorPalette="blue">
                {modelsState.manifestTag}
              </Badge>
            )}
            {totalCount > 0 && (
              <Text fontSize="xs" color="gray.400">
                {readyCount}/{totalCount} ready
              </Text>
            )}
            {modelsState.modelsDir && (
              <Text
                fontSize="xs"
                color="gray.500"
                fontFamily="'Cascadia Code', Consolas, monospace"
                truncate
                maxW="380px"
                title={modelsState.modelsDir}
              >
                {modelsState.modelsDir}
              </Text>
            )}
          </HStack>

          <HStack gap={1.5} wrap="wrap">
            <Button size="xs" variant="ghost" color="gray.300" onClick={onOpenModelsDir}>
              Open Folder
            </Button>
            <Button size="xs" variant="outline" disabled={isBusy} onClick={onCheckModels}>
              {modelsState.checking ? "Verifying..." : "Re-verify"}
            </Button>
            {modelsState.downloading ? (
              <Button size="xs" colorPalette="red" variant="solid" onClick={onCancelDownload}>
                Cancel Download
              </Button>
            ) : (
              <Button
                size="xs"
                colorPalette="blue"
                variant="solid"
                disabled={isBusy || downloadableModels.length === 0}
                onClick={() => onEnsureModels()}
              >
                Download Missing ({downloadableModels.length})
              </Button>
            )}
            <CloseButton size="xs" aria-label="Close models panel" onClick={onClose} />
          </HStack>
        </Flex>

        {totalCount > 0 && (
          <Flex
            align="center"
            justify="space-between"
            gap={3}
            wrap="wrap"
            mb={2}
            px={2.5}
            py={1.5}
            rounded="md"
            bg="#161922"
            borderWidth="1px"
            borderColor="#262b38"
            flexShrink={0}
          >
            <HStack gap={2} wrap="wrap">
              <Text fontSize="xs" fontWeight="semibold" color="gray.200">
                TensorRT
              </Text>
              {trt.probing ? (
                <Badge size="sm" variant="subtle" colorPalette="blue">
                  Checking GPU...
                </Badge>
              ) : !trt.cudaAvailable ? (
                <Badge size="sm" variant="subtle" colorPalette="gray">
                  No NVIDIA CUDA GPU detected
                </Badge>
              ) : trt.tensorrtInstalled ? (
                <Badge size="sm" variant="subtle" colorPalette="green">
                  {trt.gpuName ?? "NVIDIA GPU"}
                  {trt.tensorrtVersion ? ` • v${trt.tensorrtVersion}` : ""}
                </Badge>
              ) : (
                <Badge size="sm" variant="subtle" colorPalette="orange">
                  {trt.gpuName ?? "NVIDIA GPU"} • Runtime not installed
                </Badge>
              )}
              {trt.cudaAvailable && backendActive && (
                <Text fontSize="11px" color="gray.400">
                  Stop backend to install or export
                </Text>
              )}
            </HStack>

            <HStack gap={2} wrap="wrap">
              {trt.cudaAvailable && (
                <HStack gap={0.5} bg="#0f1117" p="2px" rounded="md" borderWidth="1px" borderColor="#262b38">
                  <Button
                    size="xs"
                    h="20px"
                    px={2}
                    variant={trt.fp16 ? "solid" : "ghost"}
                    colorPalette={trt.fp16 ? "blue" : "gray"}
                    disabled={trt.exporting || trt.installingRuntime}
                    onClick={() => onSetTensorRtFp16(true)}
                  >
                    FP16
                  </Button>
                  <Button
                    size="xs"
                    h="20px"
                    px={2}
                    variant={!trt.fp16 ? "solid" : "ghost"}
                    colorPalette={!trt.fp16 ? "blue" : "gray"}
                    disabled={trt.exporting || trt.installingRuntime}
                    onClick={() => onSetTensorRtFp16(false)}
                  >
                    FP32
                  </Button>
                </HStack>
              )}

              {trt.cudaAvailable && !trt.tensorrtInstalled && (
                <Button
                  size="xs"
                  colorPalette="blue"
                  variant="solid"
                  disabled={isBusy || backendActive || !trt.canInstallRuntime}
                  title={
                    backendActive
                      ? "Stop the backend before installing TensorRT"
                      : !trt.canInstallRuntime
                        ? "Update the App to a release that includes requirements-tensorrt.txt"
                        : "Install TensorRT runtime via uv"
                  }
                  onClick={onInstallTensorRt}
                >
                  {trt.installingRuntime ? "Installing..." : "Install TensorRT"}
                </Button>
              )}

              {trt.exporting ? (
                <Button size="xs" colorPalette="red" variant="solid" onClick={onCancelTensorRtExport}>
                  Cancel Export
                </Button>
              ) : (
                trt.cudaAvailable &&
                trt.tensorrtInstalled && (
                  <Button
                    size="xs"
                    colorPalette="teal"
                    variant="solid"
                    disabled={!canExport || exportableModels.length === 0}
                    title={exportBlockedReason}
                    onClick={() => onExportTensorRt(exportableModels.map((m) => m.key))}
                  >
                    {exportableModels.length === 0
                      ? "All Exported"
                      : `Export to TensorRT (${exportableModels.length})`}
                  </Button>
                )
              )}
            </HStack>
          </Flex>
        )}

        {trt.restartRequired && backendActive && (
          <Flex
            align="center"
            justify="space-between"
            gap={3}
            mb={2}
            px={2.5}
            py={1.5}
            rounded="md"
            bg="#172554"
            borderWidth="1px"
            borderColor="blue.800"
            color="blue.100"
            fontSize="xs"
            flexShrink={0}
          >
            <Text>Model runtime selection changed. Restart the backend to apply.</Text>
            <Button size="xs" colorPalette="blue" disabled={isBusy} onClick={onRestartBackend}>
              Restart Backend
            </Button>
          </Flex>
        )}

        {(modelsState.errorMessage || trt.errorMessage) && (
          <Box
            mb={2}
            px={2.5}
            py={1.5}
            rounded="md"
            bg="red.950"
            borderWidth="1px"
            borderColor="red.800"
            color="red.200"
            fontSize="xs"
            whiteSpace="pre-wrap"
            flexShrink={0}
          >
            {[modelsState.errorMessage, trt.errorMessage].filter(Boolean).join("\n")}
          </Box>
        )}

        {totalCount === 0 ? (
          <Text fontSize="xs" color="gray.400" py={2}>
            {modelsState.checking
              ? "Inspecting model manifest..."
              : "No model manifest found yet. Install the SportsAI Studio App or run in dev mode."}
          </Text>
        ) : (
          <Table.ScrollArea flex={1} minH={0} borderWidth="1px" borderColor="#262b38" rounded="md" bg="#0f1117">
            <Table.Root size="sm" variant="line" stickyHeader>
              <Table.Header>
                <Table.Row bg="#161922">
                  <Table.ColumnHeader color="gray.400">Model</Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400">Active File</Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400" textAlign="end">
                    Size
                  </Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400">ONNX</Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400">TensorRT</Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400">Runtime</Table.ColumnHeader>
                  <Table.ColumnHeader color="gray.400" textAlign="end">
                    Action
                  </Table.ColumnHeader>
                </Table.Row>
              </Table.Header>
              <Table.Body>
                {modelsState.models.map((item) => {
                  const meta = STATUS_META[item.status];
                  const trtMeta = TRT_STATUS_META[item.tensorrt.status];
                  const canDownload = needsDownload(item);
                  const isDownloading = item.status === "downloading";
                  const trtReady = item.tensorrt.status === "ready";
                  const canSwitchToTrt = !item.isCustom && trt.tensorrtInstalled && trtReady;
                  const activeFileName =
                    item.activeRuntime === "tensorrt" && item.tensorrt.engineFile
                      ? item.tensorrt.engineFile
                      : item.fileName;
                  const activeFilePath =
                    item.activeRuntime === "tensorrt" && item.tensorrt.enginePath
                      ? item.tensorrt.enginePath
                      : item.resolvedPath;
                  const showExportButton = !item.isCustom && trt.cudaAvailable && trt.tensorrtInstalled;
                  const modelNeedsRebuild = needsExport(item, trt.fp16);
                  const hasEngineFile = item.tensorrt.enginePath !== null;

                  return (
                    <Table.Row key={item.key} bg="#0f1117" _hover={{ bg: "#161922" }}>
                      <Table.Cell py={1.5}>
                        <Text fontSize="xs" fontWeight="medium" color="gray.100">
                          {item.label}
                        </Text>
                        {(item.errorMessage || item.tensorrt.errorMessage) && (
                          <Text
                            fontSize="11px"
                            color="red.300"
                            mt={0.5}
                            truncate
                            maxW="260px"
                            title={item.errorMessage ?? item.tensorrt.errorMessage ?? undefined}
                          >
                            {item.errorMessage ?? item.tensorrt.errorMessage}
                          </Text>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5}>
                        <Text
                          fontSize="xs"
                          color={item.activeRuntime === "tensorrt" ? "teal.200" : "gray.300"}
                          fontFamily="'Cascadia Code', Consolas, monospace"
                          title={activeFilePath}
                        >
                          {activeFileName}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={1.5} textAlign="end">
                        <Text fontSize="xs" color="gray.400" fontVariantNumeric="tabular-nums">
                          {isDownloading && item.downloadedBytes !== null && item.expectedSize !== null
                            ? `${formatBytes(item.downloadedBytes)} / ${formatBytes(item.expectedSize)}`
                            : formatBytes(item.expectedSize)}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={1.5} minW="120px">
                        {isDownloading ? (
                          <HStack gap={2}>
                            <Progress.Root
                              value={item.percent ?? 0}
                              size="xs"
                              colorPalette="blue"
                              flex={1}
                              minW="70px"
                            >
                              <Progress.Track bg="gray.800">
                                <Progress.Range />
                              </Progress.Track>
                            </Progress.Root>
                            <Text fontSize="xs" color="blue.300" fontVariantNumeric="tabular-nums" minW="32px">
                              {item.percent ?? 0}%
                            </Text>
                          </HStack>
                        ) : (
                          <Badge size="sm" variant="subtle" colorPalette={meta.colorPalette}>
                            {meta.label}
                          </Badge>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5} minW="135px">
                        {item.isCustom ? (
                          <Text fontSize="xs" color="gray.600">
                            —
                          </Text>
                        ) : (
                          <HStack gap={1.5}>
                            <Badge
                              size="sm"
                              variant="subtle"
                              colorPalette={trtMeta.colorPalette}
                              title={item.tensorrt.staleReason ?? item.tensorrt.engineFile ?? undefined}
                            >
                              {trtReady && item.tensorrt.builtBatchSize !== null
                                ? `${item.tensorrt.fp16 ? "FP16" : "FP32"} b${item.tensorrt.builtBatchSize}`
                                : trtMeta.label}
                            </Badge>
                            {item.tensorrt.engineSize !== null && (
                              <Text fontSize="11px" color="gray.500" fontVariantNumeric="tabular-nums">
                                {formatBytes(item.tensorrt.engineSize)}
                              </Text>
                            )}
                          </HStack>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5}>
                        {item.isCustom ? (
                          <Badge size="sm" variant="subtle" colorPalette="purple">
                            Custom
                          </Badge>
                        ) : (
                          <HStack
                            gap={0.5}
                            bg="#161922"
                            p="2px"
                            rounded="md"
                            borderWidth="1px"
                            borderColor="#262b38"
                            w="fit-content"
                          >
                            <Button
                              size="xs"
                              h="20px"
                              px={1.5}
                              variant={item.activeRuntime === "onnx" ? "solid" : "ghost"}
                              colorPalette={item.activeRuntime === "onnx" ? "blue" : "gray"}
                              disabled={isBusy}
                              onClick={() => onSetModelRuntime(item.key, "onnx")}
                            >
                              ONNX
                            </Button>
                            <Button
                              size="xs"
                              h="20px"
                              px={1.5}
                              variant={item.activeRuntime === "tensorrt" ? "solid" : "ghost"}
                              colorPalette={item.activeRuntime === "tensorrt" ? "teal" : "gray"}
                              disabled={isBusy || !canSwitchToTrt}
                              title={
                                !trt.tensorrtInstalled
                                  ? "Install TensorRT runtime first"
                                  : !trtReady
                                    ? "Export a valid TensorRT engine for this model first"
                                    : "Use TensorRT engine for this model"
                              }
                              onClick={() => onSetModelRuntime(item.key, "tensorrt")}
                            >
                              TRT
                            </Button>
                          </HStack>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5} textAlign="end">
                        <HStack gap={1} justify="flex-end">
                          {canDownload && (
                            <Button
                              size="xs"
                              variant="outline"
                              colorPalette="blue"
                              disabled={isBusy}
                              onClick={() => onEnsureModels([item.key])}
                            >
                              {item.status === "error" ? "Retry" : "Download"}
                            </Button>
                          )}
                          {showExportButton && (
                            <Button
                              size="xs"
                              variant={modelNeedsRebuild ? "outline" : "ghost"}
                              colorPalette="teal"
                              disabled={!canExport}
                              title={
                                exportBlockedReason ??
                                `Export ${item.fileName} to TensorRT (${trt.fp16 ? "FP16" : "FP32"}, batch ${item.tensorrt.batchSize})`
                              }
                              onClick={() => onExportTensorRt([item.key])}
                            >
                              {hasEngineFile ? "Rebuild" : "Export"}
                            </Button>
                          )}
                          {hasEngineFile && !item.isCustom && (
                            <Button
                              size="xs"
                              variant="ghost"
                              color="gray.500"
                              _hover={{ color: "red.300" }}
                              disabled={isBusy || backendActive}
                              title={
                                backendActive
                                  ? "Stop the backend before deleting TensorRT engines"
                                  : "Delete TensorRT engine"
                              }
                              onClick={() => onDeleteTensorRtEngine(item.key)}
                            >
                              ×
                            </Button>
                          )}
                          {!canDownload && !showExportButton && !hasEngineFile && (
                            <Text fontSize="xs" color="gray.600">
                              —
                            </Text>
                          )}
                        </HStack>
                      </Table.Cell>
                    </Table.Row>
                  );
                })}
              </Table.Body>
            </Table.Root>
          </Table.ScrollArea>
        )}
      </Flex>

      <Flex
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize models panel"
        align="center"
        justify="center"
        h="8px"
        flexShrink={0}
        cursor="row-resize"
        bg={isResizing ? "#1e293b" : "transparent"}
        _hover={{ bg: "#1a2030" }}
        transition="background-color 0.12s ease"
        onMouseDown={handleResizeStart}
      >
        <Box
          w="36px"
          h="3px"
          rounded="full"
          bg={isResizing ? "blue.400" : "gray.600"}
          transition="background-color 0.12s ease"
        />
      </Flex>
    </Flex>
  );
}
