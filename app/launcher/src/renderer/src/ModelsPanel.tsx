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
import type { ModelItemState, ModelsState, ModelStatus } from "@shared/ipc";

const MIN_PANEL_HEIGHT = 140;
const DEFAULT_PANEL_HEIGHT = 310;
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
  onClose: () => void;
  onCheckModels: () => void;
  onEnsureModels: (modelKeys?: string[]) => void;
  onCancelDownload: () => void;
  onOpenModelsDir: () => void;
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

export function ModelsPanel({
  modelsState,
  disabled,
  onClose,
  onCheckModels,
  onEnsureModels,
  onCancelDownload,
  onOpenModelsDir,
}: ModelsPanelProps) {
  const downloadableModels = modelsState.models.filter(needsDownload);
  const readyCount = modelsState.models.filter(
    (m) => m.status === "valid" || m.status === "custom-ok",
  ).length;
  const totalCount = modelsState.models.length;
  const isBusy = disabled || modelsState.checking || modelsState.downloading;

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
              maxW="420px"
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

      {modelsState.errorMessage && (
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
        >
          {modelsState.errorMessage}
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
                <Table.ColumnHeader color="gray.400">File</Table.ColumnHeader>
                <Table.ColumnHeader color="gray.400" textAlign="end">
                  Size
                </Table.ColumnHeader>
                <Table.ColumnHeader color="gray.400">Status</Table.ColumnHeader>
                <Table.ColumnHeader color="gray.400" textAlign="end">
                  Action
                </Table.ColumnHeader>
              </Table.Row>
            </Table.Header>
            <Table.Body>
              {modelsState.models.map((item) => {
                const meta = STATUS_META[item.status];
                const canDownload = needsDownload(item);
                const isDownloading = item.status === "downloading";

                return (
                  <Table.Row key={item.key} bg="#0f1117" _hover={{ bg: "#161922" }}>
                    <Table.Cell py={1.5}>
                      <Text fontSize="xs" fontWeight="medium" color="gray.100">
                        {item.label}
                      </Text>
                      {item.errorMessage && (
                        <Text fontSize="11px" color="red.300" mt={0.5} truncate maxW="320px" title={item.errorMessage}>
                          {item.errorMessage}
                        </Text>
                      )}
                    </Table.Cell>
                    <Table.Cell py={1.5}>
                      <Text
                        fontSize="xs"
                        color="gray.300"
                        fontFamily="'Cascadia Code', Consolas, monospace"
                        title={item.resolvedPath}
                      >
                        {item.fileName}
                      </Text>
                    </Table.Cell>
                    <Table.Cell py={1.5} textAlign="end">
                      <Text fontSize="xs" color="gray.400" fontVariantNumeric="tabular-nums">
                        {isDownloading && item.downloadedBytes !== null && item.expectedSize !== null
                          ? `${formatBytes(item.downloadedBytes)} / ${formatBytes(item.expectedSize)}`
                          : formatBytes(item.expectedSize)}
                      </Text>
                    </Table.Cell>
                    <Table.Cell py={1.5} minW="160px">
                      {isDownloading ? (
                        <HStack gap={2}>
                          <Progress.Root
                            value={item.percent ?? 0}
                            size="xs"
                            colorPalette="blue"
                            flex={1}
                            minW="90px"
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
                    <Table.Cell py={1.5} textAlign="end">
                      {canDownload ? (
                        <Button
                          size="xs"
                          variant="outline"
                          colorPalette="blue"
                          disabled={isBusy}
                          onClick={() => onEnsureModels([item.key])}
                        >
                          {item.status === "error" ? "Retry" : "Download"}
                        </Button>
                      ) : (
                        <Text fontSize="xs" color="gray.600">
                          —
                        </Text>
                      )}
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
