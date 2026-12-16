import { useCallback, useEffect, useRef, useState } from "react";
import { Badge, Box, Button, Flex, HStack, Progress, Text } from "@chakra-ui/react";
import type { BackendStatus, LauncherState } from "@shared/ipc";
import { SettingsDialog } from "./SettingsDialog";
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
  const [settingsOpen, setSettingsOpen] = useState(false);
  const terminalRef = useRef<TerminalViewHandle | null>(null);

  const handleCloseSettings = useCallback(() => setSettingsOpen(false), []);
  const handleRefreshCacheSize = useCallback(() => {
    void window.launcher.refreshUvCacheInfo();
  }, []);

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
  const isTensorRtInstalling = state?.tensorrt.installingRuntime ?? false;
  const isUvCacheBusy = state?.uvCache.busy ?? false;
  const isActionDisabled = busyAction !== null || isUpdating || isTensorRtInstalling || isUvCacheBusy;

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

          <Button size="xs" variant="ghost" color="gray.400" onClick={() => setSettingsOpen(true)}>
            Settings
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

      {state?.tensorrt.probed &&
        state.tensorrt.cudaAvailable &&
        !state.tensorrt.tensorrtInstalled &&
        state.tensorrt.canInstallRuntime && (
          <Flex
            align="center"
            justify="space-between"
            gap={3}
            px={3.5}
            py={2}
            bg="#0f292a"
            color="teal.100"
            borderBottomWidth="1px"
            borderColor="#262b38"
            fontSize="12.5px"
          >
            <Text>
              Optional TensorRT runtime available for{" "}
              <Text as="span" fontWeight="bold">
                {state.tensorrt.gpuName ?? "your NVIDIA GPU"}
              </Text>
              .
            </Text>
            <Button
              size="xs"
              colorPalette="teal"
              disabled={isActionDisabled}
              onClick={() =>
                void runAction("install-tensorrt", () => window.launcher.installTensorRt())
              }
            >
              {isTensorRtInstalling ? "Installing..." : "Install TensorRT"}
            </Button>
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
          {state.progress.percent !== null && (
            <HStack gap={2.5} flexShrink={0}>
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
            </HStack>
          )}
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

      {state && (
        <SettingsDialog
          open={settingsOpen}
          onClose={handleCloseSettings}
          state={state}
          disableCacheActions={isUpdating || isTensorRtInstalling}
          onToggleGlobalUvCache={(enabled) => {
            void window.launcher.updateSettings({ useGlobalUvCache: enabled });
          }}
          onRefreshCacheSize={handleRefreshCacheSize}
          onPruneCache={() => void runAction("prune-uv-cache", () => window.launcher.pruneUvCache())}
          onClearCache={() => void runAction("clear-uv-cache", () => window.launcher.clearUvCache())}
        />
      )}
    </Flex>
  );
}
