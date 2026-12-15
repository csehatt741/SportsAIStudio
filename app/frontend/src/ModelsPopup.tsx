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
import type { ModelItemState, ModelsState, ModelStatus } from "./types";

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
}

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
}: ModelsPopupProps) => {
  const models = modelsState?.models ?? [];
  const downloadableModels = models.filter(needsDownload);
  const readyCount = models.filter(
    (m) => m.status === "valid" || m.status === "custom-ok",
  ).length;
  const totalCount = models.length;
  const isChecking = Boolean(modelsState?.checking);
  const isDownloading = Boolean(modelsState?.downloading);
  const combinedError = [modelsState?.errorMessage, requestError].filter(Boolean).join("\n");

  return (
    <Flex
      display={isOpen ? "flex" : "none"}
      position="absolute"
      inset={0}
      zIndex={3}
      alignItems="center"
      justifyContent="center"
      padding={4}
      background="blackAlpha.600"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <Flex
        role="dialog"
        aria-label="Models"
        direction="column"
        gap={3}
        width="780px"
        maxWidth="100%"
        maxHeight="100%"
        padding={4}
        borderRadius="lg"
        background="bg.panel"
        boxShadow="lg"
        textAlign="left"
      >
        <Flex align="center" justify="space-between" gap={3} wrap="wrap">
          <HStack gap={2.5} wrap="wrap">
            <Heading size="md">Models</Heading>
            {modelsState?.manifestTag && (
              <Badge size="sm" variant="subtle" colorPalette="blue">
                {modelsState.manifestTag}
              </Badge>
            )}
            {totalCount > 0 && (
              <Text fontSize="xs" color="fg.muted">
                {readyCount}/{totalCount} ready
              </Text>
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
            {isDownloading ? (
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
                onClick={() => onEnsureModels()}
              >
                Download Missing ({downloadableModels.length})
              </Button>
            )}
            <CloseButton size="sm" aria-label="Close models" onClick={onClose} />
          </HStack>
        </Flex>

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
            flex={1}
            minH={0}
            maxH="360px"
            borderWidth="1px"
            borderColor="border"
            rounded="md"
          >
            <Table.Root size="sm" variant="line" stickyHeader>
              <Table.Header>
                <Table.Row>
                  <Table.ColumnHeader>Model</Table.ColumnHeader>
                  <Table.ColumnHeader>File</Table.ColumnHeader>
                  <Table.ColumnHeader textAlign="end">Size</Table.ColumnHeader>
                  <Table.ColumnHeader>Status</Table.ColumnHeader>
                </Table.Row>
              </Table.Header>
              <Table.Body>
                {models.map((item) => {
                  const meta = STATUS_META[item.status];
                  const isItemDownloading = item.status === "downloading";

                  return (
                    <Table.Row key={item.key}>
                      <Table.Cell py={2}>
                        <Text fontSize="xs" fontWeight="medium">
                          {MODEL_LABELS[item.key] ?? item.key}
                        </Text>
                        {item.errorMessage && (
                          <Text
                            fontSize="xs"
                            color="red.fg"
                            mt={0.5}
                            truncate
                            maxW="240px"
                            title={item.errorMessage}
                          >
                            {item.errorMessage}
                          </Text>
                        )}
                      </Table.Cell>
                      <Table.Cell py={2}>
                        <Text fontSize="xs" fontFamily="mono" title={item.resolvedPath}>
                          {item.fileName}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={2} textAlign="end">
                        <Text fontSize="xs" color="fg.muted" fontVariantNumeric="tabular-nums">
                          {isItemDownloading &&
                          item.downloadedBytes !== null &&
                          item.expectedSize !== null
                            ? `${formatBytes(item.downloadedBytes)} / ${formatBytes(item.expectedSize)}`
                            : formatBytes(item.expectedSize)}
                        </Text>
                      </Table.Cell>
                      <Table.Cell py={2} minW="140px">
                        {isItemDownloading ? (
                          <HStack gap={2}>
                            <Progress.Root
                              value={item.percent ?? 0}
                              size="xs"
                              colorPalette="blue"
                              flex={1}
                              minW="70px"
                            >
                              <Progress.Track>
                                <Progress.Range />
                              </Progress.Track>
                            </Progress.Root>
                            <Text
                              fontSize="xs"
                              color="blue.fg"
                              fontVariantNumeric="tabular-nums"
                              minW="36px"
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
                    </Table.Row>
                  );
                })}
              </Table.Body>
            </Table.Root>
          </Table.ScrollArea>
        )}
      </Flex>
    </Flex>
  );
};
