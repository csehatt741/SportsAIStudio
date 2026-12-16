import { useEffect } from "react";
import { Box, Button, Flex, HStack, Switch, Text, VStack } from "@chakra-ui/react";
import type { LauncherState } from "@shared/ipc";

interface SettingsDialogProps {
  open: boolean;
  onClose: () => void;
  state: LauncherState;
  disableCacheActions: boolean;
  onToggleGlobalUvCache: (enabled: boolean) => void;
  onRefreshCacheSize: () => void;
  onPruneCache: () => void;
  onClearCache: () => void;
}

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unitIdx = 0;
  while (value >= 1024 && unitIdx < units.length - 1) {
    value /= 1024;
    unitIdx += 1;
  }
  const decimals = value >= 100 || unitIdx === 0 ? 0 : value >= 10 ? 1 : 2;
  return `${value.toFixed(decimals)} ${units[unitIdx]}`;
}

export function SettingsDialog({
  open,
  onClose,
  state,
  disableCacheActions,
  onToggleGlobalUvCache,
  onRefreshCacheSize,
  onPruneCache,
  onClearCache,
}: SettingsDialogProps) {
  useEffect(() => {
    if (!open) return;
    onRefreshCacheSize();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose, onRefreshCacheSize]);

  if (!open) return null;

  const { uvCache, settings, devBackendMode } = state;
  const cacheButtonsDisabled = disableCacheActions || uvCache.busy;

  return (
    <Flex
      position="fixed"
      inset={0}
      zIndex={1000}
      align="center"
      justify="center"
      bg="blackAlpha.700"
      p={4}
      onClick={onClose}
    >
      <Box
        w="100%"
        maxW="520px"
        bg="#161922"
        borderWidth="1px"
        borderColor="#2d3446"
        rounded="lg"
        shadow="2xl"
        overflow="hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <Flex
          align="center"
          justify="space-between"
          px={4}
          py={3}
          bg="#12151e"
          borderBottomWidth="1px"
          borderColor="#262b38"
        >
          <Text fontSize="14px" fontWeight="semibold" color="gray.50">
            Launcher Settings
          </Text>
          <Button size="xs" variant="ghost" color="gray.400" onClick={onClose}>
            Close
          </Button>
        </Flex>

        <VStack align="stretch" gap={4} p={4}>
          <Box
            p={3.5}
            bg="#1b202c"
            borderWidth="1px"
            borderColor="#262b38"
            rounded="md"
          >
            <Text fontSize="11px" fontWeight="semibold" textTransform="uppercase" letterSpacing="0.06em" color="gray.400" mb={2.5}>
              Advanced — uv Package Cache
            </Text>

            <Flex align="flex-start" justify="space-between" gap={4}>
              <Box>
                <Text fontSize="13px" fontWeight="medium" color="gray.100">
                  Use global uv package cache
                </Text>
                <Text fontSize="12px" color="gray.400" mt={0.5} lineHeight="1.45">
                  Reuse your system-wide uv cache instead of the isolated app-local cache during app
                  updates and TensorRT installation. Recommended only for developers with an existing
                  uv cache.
                </Text>
                {devBackendMode && (
                  <Text fontSize="11.5px" color="blue.300" mt={1}>
                    Dev Backend mode always uses your global uv cache.
                  </Text>
                )}
              </Box>
              <Switch.Root
                checked={settings.useGlobalUvCache}
                disabled={disableCacheActions}
                onCheckedChange={(details) => onToggleGlobalUvCache(details.checked)}
                colorPalette="blue"
                size="sm"
                flexShrink={0}
                mt={0.5}
              >
                <Switch.HiddenInput />
                <Switch.Control>
                  <Switch.Thumb />
                </Switch.Control>
              </Switch.Root>
            </Flex>
          </Box>

          <Box
            p={3.5}
            bg="#1b202c"
            borderWidth="1px"
            borderColor="#262b38"
            rounded="md"
          >
            <Flex align="center" justify="space-between" mb={2}>
              <Text fontSize="11px" fontWeight="semibold" textTransform="uppercase" letterSpacing="0.06em" color="gray.400">
                App-Local uv Cache
              </Text>
              <HStack gap={2}>
                <Text fontSize="12.5px" fontWeight="semibold" color="gray.100">
                  {uvCache.calculating ? "Calculating..." : formatBytes(uvCache.sizeBytes)}
                </Text>
                <Button
                  size="2xs"
                  variant="ghost"
                  color="gray.400"
                  disabled={uvCache.calculating || uvCache.busy}
                  onClick={onRefreshCacheSize}
                >
                  Refresh
                </Button>
              </HStack>
            </Flex>

            <Text
              fontSize="11.5px"
              color="gray.400"
              fontFamily="'Cascadia Code', Consolas, monospace"
              wordBreak="break-all"
              mb={3}
            >
              {uvCache.path}
            </Text>

            <HStack gap={2}>
              <Button
                size="xs"
                variant="outline"
                disabled={cacheButtonsDisabled}
                onClick={onPruneCache}
                title="Remove unreachable or unused entries from the app-local uv cache"
              >
                {uvCache.busy ? "Working..." : "Prune Cache"}
              </Button>
              <Button
                size="xs"
                colorPalette="red"
                variant="outline"
                disabled={cacheButtonsDisabled}
                onClick={onClearCache}
                title="Remove all cached packages from the app-local uv cache"
              >
                Clear Cache
              </Button>
            </HStack>
            <Text fontSize="11.5px" color="gray.500" mt={2} lineHeight="1.4">
              Prune removes unused entries while keeping active wheels. Clear deletes the entire
              app-local cache; wheels will be re-downloaded on the next app update.
            </Text>
          </Box>
        </VStack>
      </Box>
    </Flex>
  );
}
