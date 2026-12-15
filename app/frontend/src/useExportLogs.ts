import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "./api";

const MAX_LOG_LINES = 2000;

function parseLogLine(rawData: string): string {
  try {
    const parsed: unknown = JSON.parse(rawData);
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      "line" in parsed &&
      typeof (parsed as { line: unknown }).line === "string"
    ) {
      return (parsed as { line: string }).line;
    }
  } catch {
    // Fall back to raw SSE payload
  }
  return rawData;
}

export function useExportLogs(enabled: boolean) {
  const [lines, setLines] = useState<string[]>([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    if (!enabled) return;

    let pendingReset = false;
    let pendingLines: string[] = [];
    let rafId: number | null = null;

    const flush = () => {
      rafId = null;
      const shouldReset = pendingReset;
      const batch = pendingLines;
      pendingReset = false;
      pendingLines = [];

      setLines((prev) => {
        const base = shouldReset ? [] : prev;
        if (batch.length === 0) return base;
        const combined = base.length === 0 ? batch : [...base, ...batch];
        return combined.length > MAX_LOG_LINES
          ? combined.slice(combined.length - MAX_LOG_LINES)
          : combined;
      });
    };

    const scheduleFlush = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    const source = new EventSource(apiUrl("/models/export/logs/stream"));

    source.onopen = () => {
      setConnected(true);
    };

    source.onerror = () => {
      setConnected(false);
    };

    const handleReset = () => {
      pendingReset = true;
      pendingLines = [];
      scheduleFlush();
    };

    const handleLog = (event: MessageEvent<string>) => {
      pendingLines.push(parseLogLine(event.data));
      scheduleFlush();
    };

    source.addEventListener("reset", handleReset);
    source.addEventListener("log", handleLog);

    return () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
      source.removeEventListener("reset", handleReset);
      source.removeEventListener("log", handleLog);
      source.close();
      setConnected(false);
    };
  }, [enabled]);

  const clear = useCallback(() => {
    setLines([]);
  }, []);

  return {
    lines,
    isConnected: enabled && connected,
    clear,
  };
}
