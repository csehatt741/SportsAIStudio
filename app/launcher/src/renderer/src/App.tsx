import { useEffect, useRef, useState } from "react";
import type { BackendStatus, LauncherState } from "@shared/ipc";
import { TerminalView, type TerminalViewHandle } from "./TerminalView";

const STATUS_LABELS: Record<BackendStatus, string> = {
  stopped: "Stopped",
  updating: "Updating",
  starting: "Starting",
  running: "Running",
  error: "Error",
};

export function App() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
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
  const isActionDisabled = busyAction !== null || isUpdating;

  return (
    <div className="launcher-shell">
      <header className="topbar">
        <div className="topbar-left">
          <span className="brand">SportsAI Studio</span>
          <span className={`status-pill status-${status}`}>
            <span className="status-dot" />
            {STATUS_LABELS[status]}
          </span>
          <div className="version-meta">
            <span>Launcher v{state?.launcherVersion ?? "..."}</span>
            <span className="sep">•</span>
            <span>
              {state?.devBackendMode
                ? "Dev Backend"
                : state?.appVersion
                  ? `App v${state.appVersion}`
                  : "App not installed"}
            </span>
          </div>
        </div>

        <div className="topbar-actions">
          {isRunning || isStarting ? (
            <button
              className="btn btn-danger"
              disabled={isActionDisabled}
              onClick={() => void runAction("stop", () => window.launcher.stopBackend())}
            >
              Stop
            </button>
          ) : (
            <button
              className="btn btn-primary"
              disabled={isActionDisabled || (!state?.devBackendMode && !state?.appVersion)}
              onClick={() => void runAction("start", () => window.launcher.startBackend())}
            >
              Start
            </button>
          )}

          <button
            className="btn"
            disabled={isActionDisabled || (!isRunning && !isStarting)}
            onClick={() => void runAction("restart", () => window.launcher.restartBackend())}
          >
            Restart
          </button>

          <button
            className="btn btn-accent"
            disabled={!isRunning || !state?.appUrl}
            onClick={() => void window.launcher.openBrowser()}
          >
            Open in Browser
          </button>

          <button
            className="btn"
            disabled={isActionDisabled}
            onClick={() => void runAction("check", () => window.launcher.checkUpdates())}
          >
            Check Updates
          </button>

          {state?.previousAppVersion && !state.devBackendMode && (
            <button
              className="btn"
              disabled={isActionDisabled}
              title={`Roll back to App v${state.previousAppVersion}`}
              onClick={() => void runAction("rollback", () => window.launcher.rollbackApp())}
            >
              Rollback (v{state.previousAppVersion})
            </button>
          )}

          <button className="btn btn-ghost" onClick={() => void window.launcher.openConfig()}>
            Config
          </button>

          <button className="btn btn-ghost" onClick={() => void window.launcher.openDataDir()}>
            Data
          </button>
        </div>
      </header>

      {state?.availableLauncherUpdate && (
        <div className="banner banner-launcher">
          <span>
            Launcher update available: <strong>v{state.availableLauncherUpdate.version}</strong>
          </span>
          {state.availableLauncherUpdate.downloaded ? (
            <button
              className="btn btn-primary btn-sm"
              onClick={() => void window.launcher.installLauncherUpdate()}
            >
              Restart &amp; Install Launcher
            </button>
          ) : (
            <button
              className="btn btn-primary btn-sm"
              disabled={isActionDisabled}
              onClick={() =>
                void runAction("download-launcher", () => window.launcher.downloadLauncherUpdate())
              }
            >
              Download Update
            </button>
          )}
        </div>
      )}

      {state?.availableAppUpdate && !state.devBackendMode && (
        <div className="banner banner-app">
          <span>
            {state.appVersion ? "App update available:" : "Ready to install:"}{" "}
            <strong>v{state.availableAppUpdate.version}</strong>
          </span>
          <button
            className="btn btn-primary btn-sm"
            disabled={isActionDisabled}
            onClick={() => void runAction("update-app", () => window.launcher.applyAppUpdate())}
          >
            {state.appVersion
              ? `Update App to v${state.availableAppUpdate.version}`
              : `Install App v${state.availableAppUpdate.version}`}
          </button>
        </div>
      )}

      {state?.progress && state.progress.stage !== "ready" && (
        <div className={`banner ${state.progress.stage === "error" ? "banner-error" : "banner-progress"}`}>
          <span>{state.progress.message}</span>
          {state.progress.percent !== null && (
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${state.progress.percent}%` }} />
            </div>
          )}
        </div>
      )}

      {state?.errorMessage && (
        <div className="banner banner-error">
          <span>{state.errorMessage}</span>
        </div>
      )}

      <main className="terminal-panel">
        <div className="terminal-header">
          <span className="terminal-title">
            Backend Terminal {state?.appUrl ? `— ${state.appUrl}` : ""}
          </span>
          <div className="topbar-actions">
            <button
              className="btn btn-ghost btn-sm"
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
            </button>
            <button className="btn btn-ghost btn-sm" onClick={() => terminalRef.current?.clear()}>
              Clear
            </button>
          </div>
        </div>
        <div className="terminal-body">
          <TerminalView ref={terminalRef} />
        </div>
      </main>
    </div>
  );
}
