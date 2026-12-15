import type { PointerEvent as ReactPointerEvent } from "react";
import { useEffect, useRef, useState } from "react";
import {
  Badge,
  Box,
  Button,
  CloseButton,
  Flex,
  Heading,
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
} from "./types";
import { useExportLogs } from "./useExportLogs";

interface ModelsPopupProps {
  isOpen: boolean;
  onClose: () => void;
  modelsState: ModelsState | null;
  isBusy: boolean;
  isAnalysing: boolean;
  requestError: string | null;
  onCheckModels: () => void;
  onEnsureModels: () => void;
  onCancelDownload: () => void;
  onExportTensorRt: (modelTypes?: string[]) => void;
  onCancelTensorRtExport: () => void;
  onSetModelTensorRtFp16: (modelType: string, fp16: boolean) => void;
  onSetModelRuntime: (modelType: string, runtime: ModelRuntime) => void;
  onDeleteTensorRtEngine: (modelType: string) => void;
}

const DEFAULT_LOG_HEIGHT = 180;
const MIN_LOG_HEIGHT = 100;
const MAX_LOG_HEIGHT = 480;
const MIN_MODELS_TABLE_HEIGHT = 160;

const MODEL_LABELS: Record<string, string> = {
  sceneClass: "Scene Classification",
  eventClass: "Event Classification",
  personDetection: "Person Detection",
  personTrack: "Person Tracking (ReID)",
  personClass: "Person Classification",
  jerseyNumRegionDetection: "Jersey Number Detection",
  jerseyNumClass: "Jersey Number Classification",
};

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

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(1)} MB`;
}

function needsDownload(item: ModelItemState): boolean {
  return (
    !item.isCustom &&
    (item.status === "missing" || item.status === "invalid" || item.status === "error")
  );
}

function needsExport(item: ModelItemState): boolean {
  if (item.isCustom) return false;
  if (item.tensorrt.status !== "ready") return true;
  if (item.tensorrt.builtFp16 !== null && item.tensorrt.builtFp16 !== item.tensorrt.fp16) {
    return true;
  }
  if (
    item.tensorrt.builtBatchSize !== null &&
    item.tensorrt.builtBatchSize !== item.tensorrt.batchSize
  ) {
    return true;
  }
  return false;
}

export const ModelsPopup = ({
  isOpen,
  onClose,
  modelsState,
  isBusy,
  isAnalysing,
  requestError,
  onCheckModels,
  onEnsureModels,
  onCancelDownload,
  onExportTensorRt,
  onCancelTensorRtExport,
  onSetModelTensorRtFp16,
  onSetModelRuntime,
  onDeleteTensorRtEngine,
}: ModelsPopupProps) => {
  const models = modelsState?.models ?? [];
  const trt = modelsState?.tensorrt ?? null;
  const downloadableModels = models.filter(needsDownload);
  const exportableModels = models.filter(needsExport);
  const totalCount = models.length;
  const isChecking = Boolean(modelsState?.checking);
  const isDownloading = Boolean(modelsState?.downloading);
  const isExporting = Boolean(trt?.exporting);
  const showPrecisionColumn = Boolean(trt?.cudaAvailable);
  const combinedError = [modelsState?.errorMessage, trt?.errorMessage, requestError]
    .filter(Boolean)
    .join("\n");

  const [isLogOpen, setIsLogOpen] = useState(isExporting);
  const [prevIsExporting, setPrevIsExporting] = useState(isExporting);
  const [logHeight, setLogHeight] = useState(DEFAULT_LOG_HEIGHT);
  const [isResizingLog, setIsResizingLog] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const resizeCleanupRef = useRef<(() => void) | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const tableAreaRef = useRef<HTMLDivElement | null>(null);
  const logContainerRef = useRef<HTMLDivElement | null>(null);
  const isAutoScrollPinnedRef = useRef(true);

  if (isExporting !== prevIsExporting) {
    setPrevIsExporting(isExporting);
    if (isExporting) {
      setIsLogOpen(true);
    }
  }

  const {
    lines: exportLogLines,
    isConnected: isLogConnected,
    clear: clearExportLogs,
  } = useExportLogs(isOpen && isLogOpen);

  useEffect(() => {
    if (!isLogOpen) return;
    isAutoScrollPinnedRef.current = true;
    const el = logContainerRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [isLogOpen]);

  useEffect(() => {
    if (!isLogOpen || !isAutoScrollPinnedRef.current) return;
    const el = logContainerRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [exportLogLines, isLogOpen]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      resizeCleanupRef.current?.();
    };
  }, []);

  const handleLogResizeStart = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    resizeCleanupRef.current?.();

    const startY = event.clientY;
    const startHeight = logHeight;

    let maxAllowedHeight = MAX_LOG_HEIGHT;
    const dialogEl = dialogRef.current;
    const tableEl = tableAreaRef.current;
    if (dialogEl && dialogEl.parentElement && tableEl) {
      const parentStyle = window.getComputedStyle(dialogEl.parentElement);
      const padY =
        (Number.parseFloat(parentStyle.paddingTop) || 0) +
        (Number.parseFloat(parentStyle.paddingBottom) || 0);
      const maxDialogHeight = dialogEl.parentElement.clientHeight - padY;
      const freeDialogRoom = Math.max(0, maxDialogHeight - dialogEl.getBoundingClientRect().height);
      const freeTableRoom = Math.max(
        0,
        tableEl.getBoundingClientRect().height - MIN_MODELS_TABLE_HEIGHT,
      );
      maxAllowedHeight = Math.max(
        MIN_LOG_HEIGHT,
        Math.min(MAX_LOG_HEIGHT, Math.floor(startHeight + freeDialogRoom + freeTableRoom)),
      );
    }

    setIsResizingLog(true);

    const handlePointerMove = (moveEvent: PointerEvent) => {
      const deltaY = startY - moveEvent.clientY;
      const nextHeight = Math.min(
        maxAllowedHeight,
        Math.max(MIN_LOG_HEIGHT, Math.round(startHeight + deltaY)),
      );
      setLogHeight(nextHeight);
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", cleanup);
      window.removeEventListener("pointercancel", cleanup);
      resizeCleanupRef.current = null;
      setIsResizingLog(false);
    };

    resizeCleanupRef.current = cleanup;
    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", cleanup);
    window.addEventListener("pointercancel", cleanup);
  };

  const handleLogScroll = () => {
    const el = logContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    isAutoScrollPinnedRef.current = distanceFromBottom <= 24;
  };

  const handleCopyLogs = async () => {
    if (exportLogLines.length === 0) return;
    try {
      await navigator.clipboard.writeText(exportLogLines.join("\n"));
      setCopiedLogs(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedLogs(false);
        copyTimerRef.current = null;
      }, 1500);
    } catch {
      // Clipboard API unavailable
    }
  };

  const handleClearLogs = () => {
    clearExportLogs();
    isAutoScrollPinnedRef.current = true;
  };

  const exportBlockedReason = isAnalysing
    ? "Stop video analysis before exporting to TensorRT"
    : undefined;
  const canExport = Boolean(trt?.cudaAvailable && trt.tensorrtInstalled && !isAnalysing && !isBusy);

  return (
    <Flex
      display={isOpen ? "flex" : "none"}
      position="absolute"
      inset={0}
      zIndex={3}
      alignItems="center"
      justifyContent="center"
      padding={3}
      background="blackAlpha.600"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <Flex
        ref={dialogRef}
        role="dialog"
        aria-label="Models"
        direction="column"
        gap={2.5}
        width="1160px"
        maxWidth="100%"
        maxHeight="100%"
        padding={3.5}
        borderRadius="lg"
        background="bg.panel"
        boxShadow="lg"
        textAlign="left"
        overflow="hidden"
      >
        <Flex align="center" justify="space-between" gap={3} wrap="wrap" flexShrink={0}>
          <HStack gap={2.5} wrap="wrap">
            <Heading size="md">Models</Heading>
            {modelsState?.manifestTag && (
              <Badge size="sm" variant="subtle" colorPalette="blue">
                {modelsState.manifestTag}
              </Badge>
            )}
          </HStack>

          <HStack gap={1.5} wrap="wrap">
            <Button
              size="xs"
              variant="outline"
              disabled={isBusy || isAnalysing}
              onClick={onCheckModels}
            >
              {isChecking ? "Verifying..." : "Re-verify"}
            </Button>
            {isDownloading && !isExporting ? (
              <Button size="xs" colorPalette="red" variant="solid" onClick={onCancelDownload}>
                Cancel Download
              </Button>
            ) : (
              <Button
                size="xs"
                colorPalette="blue"
                variant="solid"
                disabled={isBusy || isAnalysing || downloadableModels.length === 0}
                title={isAnalysing ? "Stop video analysis before downloading models" : undefined}
                onClick={onEnsureModels}
              >
                Download Missing ({downloadableModels.length})
              </Button>
            )}
            <CloseButton size="sm" aria-label="Close models" onClick={onClose} />
          </HStack>
        </Flex>

        {totalCount > 0 && trt && (
          <Flex
            align="center"
            justify="space-between"
            gap={3}
            wrap="wrap"
            px={2.5}
            py={1.5}
            rounded="md"
            bg="bg.subtle"
            borderWidth="1px"
            borderColor="border"
            flexShrink={0}
          >
            <HStack gap={2} wrap="wrap">
              <Text fontSize="xs" fontWeight="semibold">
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
              {trt.cudaAvailable && !trt.tensorrtInstalled && (
                <Text fontSize="xs" color="fg.muted">
                  Install via Desktop Launcher or uv sync --extra tensorrt
                </Text>
              )}
              {trt.cudaAvailable && trt.tensorrtInstalled && isAnalysing && (
                <Text fontSize="xs" color="fg.muted">
                  Stop video analysis to export or switch runtime
                </Text>
              )}
            </HStack>

            <HStack gap={2} wrap="wrap">
              {trt.cudaAvailable && trt.tensorrtInstalled && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => setIsLogOpen((prev) => !prev)}
                >
                  {isLogOpen ? "Hide Log" : "Show Log"}
                </Button>
              )}
              {isExporting ? (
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
                    onClick={() => onExportTensorRt(exportableModels.map((m) => m.type))}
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

        {combinedError && (
          <Box
            px={3}
            py={2}
            rounded="md"
            bg="red.subtle"
            borderWidth="1px"
            borderColor="red.emphasized"
            color="red.fg"
            fontSize="xs"
            whiteSpace="pre-wrap"
            flexShrink={0}
          >
            {combinedError}
          </Box>
        )}

        {totalCount === 0 ? (
          <Text fontSize="sm" color="fg.muted" py={2}>
            {isChecking ? "Inspecting models..." : "Loading model status..."}
          </Text>
        ) : (
          <Table.ScrollArea
            ref={tableAreaRef}
            flex={1}
            minH={`${MIN_MODELS_TABLE_HEIGHT}px`}
            borderWidth="1px"
            borderColor="border"
            rounded="md"
          >
            <Table.Root size="sm" variant="line" stickyHeader>
              <Table.Header>
                <Table.Row bg="bg.subtle">
                  <Table.ColumnHeader>Model</Table.ColumnHeader>
                  <Table.ColumnHeader>Active File</Table.ColumnHeader>
                  <Table.ColumnHeader textAlign="end">Size</Table.ColumnHeader>
                  <Table.ColumnHeader>ONNX</Table.ColumnHeader>
                  <Table.ColumnHeader>TensorRT</Table.ColumnHeader>
                  {showPrecisionColumn && <Table.ColumnHeader>Precision</Table.ColumnHeader>}
                  <Table.ColumnHeader>Runtime</Table.ColumnHeader>
                  <Table.ColumnHeader textAlign="end">Action</Table.ColumnHeader>
                </Table.Row>
              </Table.Header>
              <Table.Body>
                {models.map((item) => {
                  const meta = STATUS_META[item.status];
                  const trtMeta = TRT_STATUS_META[item.tensorrt.status];
                  const isItemDownloading = item.status === "downloading";
                  const trtReady = item.tensorrt.status === "ready";
                  const canSwitchToTrt =
                    !item.isCustom && Boolean(trt?.tensorrtInstalled) && trtReady;
                  const activeFileName =
                    item.activeRuntime === "tensorrt" && item.tensorrt.engineFile
                      ? item.tensorrt.engineFile
                      : item.fileName;
                  const activeFilePath =
                    item.activeRuntime === "tensorrt" && item.tensorrt.enginePath
                      ? item.tensorrt.enginePath
                      : item.resolvedPath;
                  const showExportButton =
                    !item.isCustom && Boolean(trt?.cudaAvailable && trt.tensorrtInstalled);
                  const modelNeedsRebuild = needsExport(item);
                  const hasEngineFile = item.tensorrt.enginePath !== null;
                  const rowError = item.errorMessage ?? item.tensorrt.errorMessage;

                  return (
                    <Table.Row key={item.type}>
                      <Table.Cell py={1.5}>
                        <Text fontSize="xs" fontWeight="medium" whiteSpace="nowrap">
                          {MODEL_LABELS[item.type] ?? item.type}
                        </Text>
                        {rowError && (
                          <Text
                            fontSize="xs"
                            color="red.fg"
                            mt={0.5}
                            truncate
                            maxW="180px"
                            title={rowError}
                          >
                            {rowError}
                          </Text>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5}>
                        <Text
                          fontSize="xs"
                          fontFamily="mono"
                          color={item.activeRuntime === "tensorrt" ? "teal.fg" : undefined}
                          truncate
                          maxW="260px"
                          title={activeFilePath}
                        >
                          {activeFileName}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={1.5} textAlign="end">
                        <Text
                          fontSize="xs"
                          color="fg.muted"
                          fontVariantNumeric="tabular-nums"
                          whiteSpace="nowrap"
                        >
                          {isItemDownloading &&
                          item.downloadedBytes !== null &&
                          item.expectedSize !== null
                            ? `${formatBytes(item.downloadedBytes)} / ${formatBytes(item.expectedSize)}`
                            : formatBytes(item.expectedSize)}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={1.5} minW="88px">
                        {isItemDownloading ? (
                          <HStack gap={1.5}>
                            <Progress.Root
                              value={item.percent ?? 0}
                              size="xs"
                              colorPalette="blue"
                              flex={1}
                              minW="48px"
                            >
                              <Progress.Track>
                                <Progress.Range />
                              </Progress.Track>
                            </Progress.Root>
                            <Text
                              fontSize="xs"
                              color="blue.fg"
                              fontVariantNumeric="tabular-nums"
                              minW="32px"
                              textAlign="end"
                            >
                              {Math.round(item.percent ?? 0)}%
                            </Text>
                          </HStack>
                        ) : (
                          <Badge size="sm" variant="subtle" colorPalette={meta.colorPalette}>
                            {meta.label}
                          </Badge>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5} minW="112px">
                        {item.isCustom ? (
                          <Text fontSize="xs" color="fg.muted">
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
                              {trtReady &&
                              item.tensorrt.builtBatchSize !== null &&
                              item.tensorrt.builtFp16 !== null
                                ? `${item.tensorrt.builtFp16 ? "FP16" : "FP32"} b${item.tensorrt.builtBatchSize}`
                                : trtMeta.label}
                            </Badge>
                            {item.tensorrt.engineSize !== null && (
                              <Text
                                fontSize="xs"
                                color="fg.muted"
                                fontVariantNumeric="tabular-nums"
                                whiteSpace="nowrap"
                              >
                                {formatBytes(item.tensorrt.engineSize)}
                              </Text>
                            )}
                          </HStack>
                        )}
                      </Table.Cell>
                      {showPrecisionColumn && (
                        <Table.Cell py={1.5}>
                          {item.isCustom ? (
                            <Text fontSize="xs" color="fg.muted">
                              —
                            </Text>
                          ) : (
                            <HStack
                              gap={0.5}
                              bg="bg.subtle"
                              p="2px"
                              rounded="md"
                              borderWidth="1px"
                              borderColor="border"
                              w="fit-content"
                            >
                              <Button
                                size="xs"
                                h="20px"
                                px={1.5}
                                variant={!item.tensorrt.fp16 ? "solid" : "ghost"}
                                colorPalette={!item.tensorrt.fp16 ? "blue" : "gray"}
                                disabled={isBusy || isAnalysing}
                                onClick={() => onSetModelTensorRtFp16(item.type, false)}
                              >
                                FP32
                              </Button>
                              <Button
                                size="xs"
                                h="20px"
                                px={1.5}
                                variant={item.tensorrt.fp16 ? "solid" : "ghost"}
                                colorPalette={item.tensorrt.fp16 ? "blue" : "gray"}
                                disabled={isBusy || isAnalysing}
                                onClick={() => onSetModelTensorRtFp16(item.type, true)}
                              >
                                FP16
                              </Button>
                            </HStack>
                          )}
                        </Table.Cell>
                      )}
                      <Table.Cell py={1.5}>
                        {item.isCustom ? (
                          <Badge size="sm" variant="subtle" colorPalette="purple">
                            Custom
                          </Badge>
                        ) : (
                          <HStack
                            gap={0.5}
                            bg="bg.subtle"
                            p="2px"
                            rounded="md"
                            borderWidth="1px"
                            borderColor="border"
                            w="fit-content"
                          >
                            <Button
                              size="xs"
                              h="20px"
                              px={1.5}
                              variant={item.activeRuntime === "onnx" ? "solid" : "ghost"}
                              colorPalette={item.activeRuntime === "onnx" ? "blue" : "gray"}
                              disabled={isBusy || isAnalysing}
                              title={
                                isAnalysing
                                  ? "Stop video analysis before switching runtime"
                                  : "Use ONNX model for next video analysis"
                              }
                              onClick={() => onSetModelRuntime(item.type, "onnx")}
                            >
                              ONNX
                            </Button>
                            <Button
                              size="xs"
                              h="20px"
                              px={1.5}
                              variant={item.activeRuntime === "tensorrt" ? "solid" : "ghost"}
                              colorPalette={item.activeRuntime === "tensorrt" ? "teal" : "gray"}
                              disabled={isBusy || isAnalysing || !canSwitchToTrt}
                              title={
                                isAnalysing
                                  ? "Stop video analysis before switching runtime"
                                  : !trt?.tensorrtInstalled
                                    ? "TensorRT runtime is not installed"
                                    : !trtReady
                                      ? "Export a valid TensorRT engine for this model first"
                                      : "Use TensorRT engine for next video analysis"
                              }
                              onClick={() => onSetModelRuntime(item.type, "tensorrt")}
                            >
                              TRT
                            </Button>
                          </HStack>
                        )}
                      </Table.Cell>
                      <Table.Cell py={1.5} textAlign="end">
                        <HStack gap={1} justify="flex-end">
                          {showExportButton && (
                            <Button
                              size="xs"
                              variant={modelNeedsRebuild ? "outline" : "ghost"}
                              colorPalette="teal"
                              disabled={!canExport}
                              title={
                                exportBlockedReason ??
                                `Export ${item.fileName} to TensorRT (${item.tensorrt.fp16 ? "FP16" : "FP32"}, batch ${item.tensorrt.batchSize})`
                              }
                              onClick={() => onExportTensorRt([item.type])}
                            >
                              {hasEngineFile ? "Rebuild" : "Export"}
                            </Button>
                          )}
                          {hasEngineFile && !item.isCustom && (
                            <Button
                              size="xs"
                              variant="ghost"
                              color="fg.muted"
                              _hover={{ color: "red.fg" }}
                              disabled={isBusy || isAnalysing}
                              title={
                                isAnalysing
                                  ? "Stop video analysis before deleting TensorRT engines"
                                  : "Delete TensorRT engine"
                              }
                              onClick={() => onDeleteTensorRtEngine(item.type)}
                            >
                              ×
                            </Button>
                          )}
                          {!showExportButton && !hasEngineFile && (
                            <Text fontSize="xs" color="fg.muted">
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

        {isLogOpen && trt?.cudaAvailable && trt.tensorrtInstalled && (
          <Flex
            direction="column"
            flexShrink={0}
            borderWidth="1px"
            borderColor={isResizingLog ? "blue.emphasized" : "border"}
            rounded="md"
            overflow="hidden"
          >
            <Flex
              role="separator"
              aria-orientation="horizontal"
              aria-label="Resize export terminal"
              align="center"
              justify="center"
              h="8px"
              cursor="ns-resize"
              bg={isResizingLog ? "blue.subtle" : "bg.subtle"}
              _hover={{ bg: "bg.emphasized" }}
              borderBottomWidth="1px"
              borderColor="border"
              userSelect="none"
              title="Drag to resize export terminal"
              onPointerDown={handleLogResizeStart}
            >
              <Box w="36px" h="2px" rounded="full" bg="fg.muted" opacity={0.5} />
            </Flex>
            <Flex
              align="center"
              justify="space-between"
              gap={2}
              px={2.5}
              py={1}
              bg="bg.subtle"
              borderBottomWidth="1px"
              borderColor="border"
            >
              <HStack gap={2}>
                <Text fontSize="xs" fontWeight="semibold">
                  Export Terminal
                </Text>
                {isExporting && (
                  <Badge size="xs" variant="subtle" colorPalette="teal">
                    Live
                  </Badge>
                )}
                {exportLogLines.length > 0 && (
                  <Text fontSize="xs" color="fg.muted" fontVariantNumeric="tabular-nums">
                    {exportLogLines.length} {exportLogLines.length === 1 ? "line" : "lines"}
                  </Text>
                )}
              </HStack>
              <HStack gap={1}>
                <Button
                  size="xs"
                  h="20px"
                  px={1.5}
                  variant="ghost"
                  disabled={exportLogLines.length === 0}
                  onClick={() => {
                    void handleCopyLogs();
                  }}
                >
                  {copiedLogs ? "Copied" : "Copy"}
                </Button>
                <Button
                  size="xs"
                  h="20px"
                  px={1.5}
                  variant="ghost"
                  disabled={exportLogLines.length === 0}
                  onClick={handleClearLogs}
                >
                  Clear
                </Button>
                <CloseButton
                  size="2xs"
                  aria-label="Close export terminal"
                  title="Close export terminal"
                  onClick={() => setIsLogOpen(false)}
                />
              </HStack>
            </Flex>
            <Box
              ref={logContainerRef}
              onScroll={handleLogScroll}
              h={`${logHeight}px`}
              overflowY="auto"
              bg="#0f1117"
              color="#e2e8f0"
              fontFamily="mono"
              fontSize="11px"
              lineHeight="1.45"
              p={2.5}
            >
              {exportLogLines.length === 0 ? (
                <Text color="#94a3b8" fontFamily="mono" fontSize="11px">
                  {isLogConnected
                    ? "No TensorRT export output yet."
                    : "Connecting to export log stream..."}
                </Text>
              ) : (
                <Box
                  as="pre"
                  m={0}
                  fontFamily="inherit"
                  fontSize="inherit"
                  lineHeight="inherit"
                  whiteSpace="pre-wrap"
                  wordBreak="break-word"
                >
                  {exportLogLines.join("\n")}
                </Box>
              )}
            </Box>
          </Flex>
        )}
      </Flex>
    </Flex>
  );
};
