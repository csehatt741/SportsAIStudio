import { useEffect, useRef, useState } from "react";
import { Badge, Box, Button, Flex, HStack, Progress, Text } from "@chakra-ui/react";
import type { BackendStatus, LauncherState } from "@shared/ipc";
import { formatBytes, ModelsPanel } from "./ModelsPanel";
import { TerminalView, type TerminalViewHandle } from "./TerminalView";

const STATUS_META: Record<BackendStatus, { label: string; dotColor: string }> = {
  stopped: { label: "Stopped", dotColor: "#6b7280" },
  updating: { label: "Updating", dotColor: "#eab308" },
  starting: { label: "Starting", dotColor: "#eab308" },
  running: { label: "Running", dotColor: "#22c55e" },
  error: { label: "Error", dotColor: "#ef4444" },
};

export function App() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [showModelsPanel, setShowModelsPanel] = useState(false);
  const terminalRef = useRef<TerminalViewHandle | null>(null);

  useEffect(() => {
    const unsubscribe = window.launcher.onStateChange((nextState) => {
      setState(nextState);
    });

    void window.launcher.getState().then(setState);
    return unsubscribe;
  }, []);

  const runAction = async (name: string, fn: () => Promise<void>) => {
    setBusyAction(name);
    try {
      await fn();
    } finally {
      setBusyAction(null);
    }
  };

  const status: BackendStatus = state?.status ?? "stopped";
  const isRunning = status === "running";
  const isStarting = status === "starting";
  const isUpdating = status === "updating";
  const isModelsDownloading = state?.models.downloading ?? false;
  const isTensorRtExporting = state?.models.tensorrt.exporting ?? false;
  const isTensorRtInstalling = state?.models.tensorrt.installingRuntime ?? false;
  const isActionDisabled =
    busyAction !== null || isUpdating || isModelsDownloading || isTensorRtExporting || isTensorRtInstalling;

  const modelsList = state?.models.models ?? [];
  const totalModels = modelsList.length;
  const readyModels = modelsList.filter((m) => m.status === "valid" || m.status === "custom-ok").length;
  const downloadableModels = modelsList.filter(
    (m) => !m.isCustom && (m.status === "missing" || m.status === "invalid" || m.status === "error"),
  );
  const hasModelError = modelsList.some((m) => m.status === "error" || m.status === "custom-missing");
  const missingDownloadBytes = downloadableModels.reduce((sum, m) => sum + (m.expectedSize ?? 0), 0);

  const modelsDotColor =
    totalModels === 0
      ? "#6b7280"
      : hasModelError
        ? "#ef4444"
        : isModelsDownloading || state?.models.checking || downloadableModels.length > 0
          ? "#eab308"
          : "#22c55e";

  const statusMeta = STATUS_META[status];

  return (
    <Flex direction="column" w="100%" h="100vh" overflow="hidden" bg="#0f1117" color="gray.100">
      <Flex
        as="header"
        align="center"
        justify="space-between"
        gap={3}
        px={3.5}
        py={2.5}
        bg="#161922"
        borderBottomWidth="1px"
        borderColor="#262b38"
        wrap="wrap"
      >
        <HStack gap={2.5} wrap="wrap">
          <Text fontSize="15px" fontWeight="semibold" color="gray.50">
            SportsAI Studio
          </Text>
          <Badge
            display="inline-flex"
            alignItems="center"
            gap={1.5}
            px={2.5}
            py={0.5}
            rounded="full"
            bg="#1f2430"
            borderWidth="1px"
            borderColor="#30374a"
            color="gray.200"
            fontSize="12px"
            fontWeight="medium"
          >
            <Box w="8px" h="8px" rounded="full" bg={statusMeta.dotColor} />
            {statusMeta.label}
          </Badge>
          <HStack gap={1.5} fontSize="12px" color="gray.400">
            <Text>Launcher v{state?.launcherVersion ?? "..."}</Text>
            <Text color="gray.600">•</Text>
            <Text>
              {state?.devBackendMode
                ? "Dev Backend"
                : state?.appVersion
                  ? `App v${state.appVersion}`
                  : "App not installed"}
            </Text>
          </HStack>
        </HStack>

        <HStack gap={1.5} wrap="wrap">
          {isRunning || isStarting ? (
            <Button
              size="xs"
              colorPalette="red"
              variant="solid"
              disabled={isActionDisabled}
              onClick={() => void runAction("stop", () => window.launcher.stopBackend())}
            >
              Stop
            </Button>
          ) : (
            <Button
              size="xs"
              colorPalette="blue"
              variant="solid"
              disabled={isActionDisabled || (!state?.devBackendMode && !state?.appVersion)}
              onClick={() => void runAction("start", () => window.launcher.startBackend())}
            >
              Start
            </Button>
          )}

          <Button
            size="xs"
            variant="outline"
            disabled={isActionDisabled || (!isRunning && !isStarting)}
            onClick={() => void runAction("restart", () => window.launcher.restartBackend())}
          >
            Restart
          </Button>

          <Button
            size="xs"
            colorPalette="green"
            variant="solid"
            disabled={!isRunning || !state?.appUrl}
            onClick={() => void window.launcher.openBrowser()}
          >
            Open in Browser
          </Button>

          <Button
            size="xs"
            variant={showModelsPanel ? "subtle" : "outline"}
            colorPalette={showModelsPanel ? "blue" : "gray"}
            onClick={() => {
              const nextOpen = !showModelsPanel;
              setShowModelsPanel(nextOpen);
              if (nextOpen && !state?.models.downloading && !state?.models.checking) {
                void window.launcher.checkModels(false);
              }
            }}
          >
            <Box w="7px" h="7px" rounded="full" bg={modelsDotColor} />
            Models{totalModels > 0 ? ` (${readyModels}/${totalModels})` : ""}
          </Button>

          <Button
            size="xs"
            variant="outline"
            disabled={isActionDisabled}
            onClick={() => void runAction("check", () => window.launcher.checkUpdates())}
          >
            Check Updates
          </Button>

          {state?.previousAppVersion && !state.devBackendMode && (
            <Button
              size="xs"
              variant="outline"
              disabled={isActionDisabled}
              title={`Roll back to App v${state.previousAppVersion}`}
              onClick={() => void runAction("rollback", () => window.launcher.rollbackApp())}
            >
              Rollback (v{state.previousAppVersion})
            </Button>
          )}

          <Button size="xs" variant="ghost" color="gray.400" onClick={() => void window.launcher.openConfig()}>
            Config
          </Button>

          <Button size="xs" variant="ghost" color="gray.400" onClick={() => void window.launcher.openDataDir()}>
            Data
          </Button>
        </HStack>
      </Flex>

      {state?.availableLauncherUpdate && (
        <Flex
          align="center"
          justify="space-between"
          gap={3}
          px={3.5}
          py={2}
          bg="#3b0764"
          color="purple.100"
          borderBottomWidth="1px"
          borderColor="#262b38"
          fontSize="12.5px"
        >
          <Text>
            Launcher update available:{" "}
            <Text as="span" fontWeight="bold">
              v{state.availableLauncherUpdate.version}
            </Text>
          </Text>
          {state.availableLauncherUpdate.downloaded ? (
            <Button
              size="xs"
              colorPalette="blue"
              onClick={() => void window.launcher.installLauncherUpdate()}
            >
              Restart &amp; Install Launcher
            </Button>
          ) : (
            <Button
              size="xs"
              colorPalette="blue"
              disabled={isActionDisabled}
              onClick={() =>
                void runAction("download-launcher", () => window.launcher.downloadLauncherUpdate())
              }
            >
              Download Update
            </Button>
          )}
        </Flex>
      )}

      {state?.availableAppUpdate && !state.devBackendMode && (
        <Flex
          align="center"
          justify="space-between"
          gap={3}
          px={3.5}
          py={2}
          bg="#172554"
          color="blue.100"
          borderBottomWidth="1px"
          borderColor="#262b38"
          fontSize="12.5px"
        >
          <Text>
            {state.appVersion ? "App update available:" : "Ready to install:"}{" "}
            <Text as="span" fontWeight="bold">
              v{state.availableAppUpdate.version}
            </Text>
          </Text>
          <Button
            size="xs"
            colorPalette="blue"
            disabled={isActionDisabled}
            onClick={() => void runAction("update-app", () => window.launcher.applyAppUpdate())}
          >
            {state.appVersion
              ? `Update App to v${state.availableAppUpdate.version}`
              : `Install App v${state.availableAppUpdate.version}`}
          </Button>
        </Flex>
      )}

      {!showModelsPanel && !isModelsDownloading && downloadableModels.length > 0 && (
        <Flex
          align="center"
          justify="space-between"
          gap={3}
          px={3.5}
          py={2}
          bg="#2b2111"
          color="orange.100"
          borderBottomWidth="1px"
          borderColor="#262b38"
          fontSize="12.5px"
        >
          <Text>
            {downloadableModels.length} of {totalModels} models need to be downloaded (
            {formatBytes(missingDownloadBytes)}).
          </Text>
          <HStack gap={1.5}>
            <Button size="xs" variant="outline" onClick={() => setShowModelsPanel(true)}>
              View Details
            </Button>
            <Button
              size="xs"
              colorPalette="blue"
              disabled={isActionDisabled}
              onClick={() => void runAction("ensure-models", () => window.launcher.ensureModels())}
            >
              Download Models
            </Button>
          </HStack>
        </Flex>
      )}

      {state?.progress && state.progress.stage !== "ready" && (
        <Flex
          align="center"
          justify="space-between"
          gap={3}
          px={3.5}
          py={2}
          bg={state.progress.stage === "error" ? "#450a0a" : "#1e293b"}
          color={state.progress.stage === "error" ? "red.200" : "gray.200"}
          borderBottomWidth="1px"
          borderColor="#262b38"
          fontSize="12.5px"
        >
          <Text truncate>{state.progress.message}</Text>
          <HStack gap={2.5} flexShrink={0}>
            {state.progress.percent !== null && (
              <Progress.Root
                value={state.progress.percent}
                size="xs"
                colorPalette="blue"
                w="220px"
              >
                <Progress.Track bg="#0f172a">
                  <Progress.Range />
                </Progress.Track>
              </Progress.Root>
            )}
            {state.progress.target === "models" && isModelsDownloading && (
              <Button
                size="xs"
                colorPalette="red"
                variant="solid"
                onClick={() => void window.launcher.cancelModelsDownload()}
              >
                Cancel
              </Button>
            )}
            {state.progress.target === "tensorrt" && isTensorRtExporting && (
              <Button
                size="xs"
                colorPalette="red"
                variant="solid"
                onClick={() => void window.launcher.cancelTensorRtExport()}
              >
                Cancel
              </Button>
            )}
          </HStack>
        </Flex>
      )}

      {state?.errorMessage && (
        <Flex
          align="center"
          justify="space-between"
          gap={3}
          px={3.5}
          py={2}
          bg="#450a0a"
          color="red.200"
          borderBottomWidth="1px"
          borderColor="#262b38"
          fontSize="12.5px"
          whiteSpace="pre-wrap"
        >
          <Text>{state.errorMessage}</Text>
        </Flex>
      )}

      {showModelsPanel && state && (
        <ModelsPanel
          modelsState={state.models}
          disabled={isActionDisabled}
          backendActive={isRunning || isStarting}
          onClose={() => setShowModelsPanel(false)}
          onCheckModels={() => void window.launcher.checkModels(true)}
          onEnsureModels={(keys) => void window.launcher.ensureModels(keys)}
          onCancelDownload={() => void window.launcher.cancelModelsDownload()}
          onOpenModelsDir={() => void window.launcher.openModelsDir()}
          onInstallTensorRt={() => void window.launcher.installTensorRt()}
          onExportTensorRt={(keys) => void window.launcher.exportModelsTensorRt(keys)}
          onCancelTensorRtExport={() => void window.launcher.cancelTensorRtExport()}
          onSetTensorRtFp16={(fp16) => void window.launcher.setTensorRtFp16(fp16)}
          onSetModelRuntime={(key, runtime) => void window.launcher.setModelRuntime(key, runtime)}
          onDeleteTensorRtEngine={(key) => void window.launcher.deleteTensorRtEngine(key)}
          onRestartBackend={() => void runAction("restart", () => window.launcher.restartBackend())}
        />
      )}

      <Flex as="main" direction="column" flex={1} minH={0} bg="#0b0d12">
        <Flex
          align="center"
          justify="space-between"
          px={3}
          py={1.5}
          bg="#12151e"
          borderBottomWidth="1px"
          borderColor="#1f2430"
        >
          <Text
            fontSize="11.5px"
            color="gray.400"
            fontFamily="'Cascadia Code', Consolas, monospace"
          >
            Backend Terminal {state?.appUrl ? `— ${state.appUrl}` : ""}
          </Text>
          <HStack gap={1.5}>
            <Button
              size="xs"
              variant="ghost"
              color="gray.400"
              title="Copy selected text, or all terminal output if nothing is selected"
              onClick={() => {
                void terminalRef.current?.copySelectionOrAll().then((ok) => {
                  if (!ok) return;
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                });
              }}
            >
              {copied ? "Copied" : "Copy"}
            </Button>
            <Button
              size="xs"
              variant="ghost"
              color="gray.400"
              onClick={() => terminalRef.current?.clear()}
            >
              Clear
            </Button>
          </HStack>
        </Flex>
        <Box flex={1} minH={0} p={1.5} display="flex">
          <TerminalView ref={terminalRef} />
        </Box>
      </Flex>
    </Flex>
  );
}
