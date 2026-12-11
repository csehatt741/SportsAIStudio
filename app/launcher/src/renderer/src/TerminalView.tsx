import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import { Terminal } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";

export interface TerminalViewHandle {
  clear: () => void;
  copySelectionOrAll: () => Promise<boolean>;
}

export const TerminalView = forwardRef<TerminalViewHandle>(function TerminalView(_props, ref) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const terminalRef = useRef<Terminal | null>(null);

  useImperativeHandle(ref, () => ({
    clear: () => {
      terminalRef.current?.clear();
    },
    copySelectionOrAll: async () => {
      const term = terminalRef.current;
      if (!term) return false;

      let text = term.getSelection();
      if (!text) {
        term.selectAll();
        text = term.getSelection();
        term.clearSelection();
      }
      if (!text) return false;

      await navigator.clipboard.writeText(text);
      return true;
    },
  }));

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const term = new Terminal({
      cursorBlink: false,
      convertEol: false,
      fontFamily: "'Cascadia Code', 'Consolas', 'Courier New', monospace",
      fontSize: 13,
      lineHeight: 1.2,
      scrollback: 5000,
      theme: {
        background: "#0b0d12",
        foreground: "#e5e7eb",
        cursor: "#60a5fa",
        selectionBackground: "#2563eb55",
      },
    });

    const fitAddon = new FitAddon();
    term.loadAddon(fitAddon);
    term.open(container);
    terminalRef.current = term;

    const syncSize = () => {
      try {
        fitAddon.fit();
        window.launcher.resizeTerminal(term.cols, term.rows);
      } catch {
        // Ignore fit errors when window is minimized
      }
    };

    syncSize();

    const resizeObserver = new ResizeObserver(() => {
      syncSize();
    });
    resizeObserver.observe(container);

    const disposeInput = term.onData((data) => {
      window.launcher.sendTerminalInput(data);
    });

    term.attachCustomKeyEventHandler((event) => {
      if (event.type !== "keydown") return true;

      const isCopyShortcut =
        event.ctrlKey &&
        event.key.toLowerCase() === "c" &&
        (event.shiftKey || term.hasSelection());

      if (isCopyShortcut) {
        const selection = term.getSelection();
        if (selection) {
          void navigator.clipboard.writeText(selection);
        }
        return false;
      }

      return true;
    });

    const handleContextMenu = (event: MouseEvent) => {
      if (!term.hasSelection()) return;
      event.preventDefault();
      const selection = term.getSelection();
      if (selection) {
        void navigator.clipboard.writeText(selection);
        term.clearSelection();
      }
    };
    container.addEventListener("contextmenu", handleContextMenu);

    const unsubscribeOutput = window.launcher.onTerminalData((chunk) => {
      term.write(chunk);
    });

    return () => {
      container.removeEventListener("contextmenu", handleContextMenu);
      unsubscribeOutput();
      disposeInput.dispose();
      resizeObserver.disconnect();
      term.dispose();
      terminalRef.current = null;
    };
  }, []);

  return <div ref={containerRef} className="terminal-canvas" />;
});
