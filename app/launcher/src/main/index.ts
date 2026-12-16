import path from "node:path";
import { app, BrowserWindow, ipcMain, shell } from "electron";
import {
  IPC,
  type AppUpdateInfo,
  type BackendStatus,
  type LauncherSettingsState,
  type LauncherState,
  type LauncherUpdateInfo,
  type TensorRtEnvironmentState,
  type UpdateProgress,
  type UvCacheInfo,
} from "@shared/ipc";
import { AppUpdater, isAppVersionInstalled, readCurrentAppPointer } from "./appUpdater";
import { BackendHost } from "./backendHost";
import { readLauncherSettings, updateLauncherSettings } from "./launcherSettings";
import { LauncherUpdater } from "./launcherUpdater";
import {
  ensureDefaultAppEnv,
  ensureLauncherDirectories,
  getLauncherPaths,
  isDevBackendMode,
} from "./paths";
import { createInitialTensorRtState, TensorRtManager } from "./tensorRtManager";
import { createInitialUvCacheInfo, UvCacheManager } from "./uvCache";

const MAX_TERMINAL_BUFFER_CHARS = 120_000;

let mainWindow: BrowserWindow | null = null;
let terminalBuffer = "";
let isQuitting = false;

const paths = getLauncherPaths();
const devBackendMode = isDevBackendMode();

let state: LauncherState = {
  status: "stopped",
  errorMessage: null,
  launcherVersion: app.getVersion(),
  appVersion: null,
  previousAppVersion: null,
  devBackendMode,
  appUrl: null,
  availableAppUpdate: null,
  availableLauncherUpdate: null,
  progress: null,
  tensorrt: createInitialTensorRtState(),
  settings: {
    useGlobalUvCache: readLauncherSettings(paths).useGlobalUvCache,
  },
  uvCache: createInitialUvCacheInfo(paths),
};

function broadcastState(): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(IPC.EVENT_STATE, state);
  }
}

function updateState(patch: Partial<LauncherState>): void {
  state = { ...state, ...patch };
  broadcastState();
}

function refreshInstalledVersions(): void {
  const pointer = readCurrentAppPointer(paths);
  updateState({
    appVersion: isAppVersionInstalled(paths, pointer.version) ? pointer.version : null,
    previousAppVersion: isAppVersionInstalled(paths, pointer.previous) ? pointer.previous : null,
  });
}

function emitTerminalData(chunk: string): void {
  terminalBuffer += chunk;
  if (terminalBuffer.length > MAX_TERMINAL_BUFFER_CHARS) {
    terminalBuffer = terminalBuffer.slice(-MAX_TERMINAL_BUFFER_CHARS);
  }
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(IPC.EVENT_TERMINAL_DATA, chunk);
  }
}

const backendHost = new BackendHost(paths, {
  onStatusChange: (status: BackendStatus, errorMessage: string | null, appUrl: string | null) => {
    updateState({ status, errorMessage, appUrl });
  },
  onTerminalData: emitTerminalData,
});

const appUpdater = new AppUpdater(
  paths,
  app.getVersion(),
  emitTerminalData,
  (progress: UpdateProgress | null) => updateState({ progress }),
);

const launcherUpdater = new LauncherUpdater(
  (availableLauncherUpdate: LauncherUpdateInfo | null) => updateState({ availableLauncherUpdate }),
  (progress: UpdateProgress | null) => updateState({ progress }),
  emitTerminalData,
);

const tensorRtManager = new TensorRtManager(
  paths,
  devBackendMode,
  (tensorrt: TensorRtEnvironmentState) => updateState({ tensorrt }),
  (progress: UpdateProgress | null) => updateState({ progress }),
  emitTerminalData,
);

const uvCacheManager = new UvCacheManager(
  paths,
  (uvCache: UvCacheInfo) => updateState({ uvCache }),
  emitTerminalData,
);

function isBackendActive(): boolean {
  const status = backendHost.getStatus();
  return status === "running" || status === "starting";
}

async function startBackend(openBrowserOnReady: boolean): Promise<void> {
  if (tensorRtManager.getEnvState().installingRuntime) {
    throw new Error("Cannot start the backend while TensorRT runtime installation is in progress.");
  }

  updateState({ errorMessage: null });
  await backendHost.start(openBrowserOnReady);
}

async function checkAllUpdates(): Promise<void> {
  try {
    const [appUpdate, launcherUpdate] = await Promise.allSettled([
      devBackendMode ? Promise.resolve<AppUpdateInfo | null>(null) : appUpdater.checkForUpdate(),
      launcherUpdater.checkForUpdate(),
    ]);

    updateState({
      availableAppUpdate: appUpdate.status === "fulfilled" ? appUpdate.value : state.availableAppUpdate,
      availableLauncherUpdate:
        launcherUpdate.status === "fulfilled" ? launcherUpdate.value : state.availableLauncherUpdate,
    });

    if (appUpdate.status === "rejected") {
      emitTerminalData(`\r\n\x1b[33m[App Updater] Check failed: ${String(appUpdate.reason)}\x1b[0m\r\n`);
    }
    if (launcherUpdate.status === "rejected") {
      emitTerminalData(`\r\n\x1b[33m[Launcher Updater] Check failed: ${String(launcherUpdate.reason)}\x1b[0m\r\n`);
    }
  } catch (err) {
    emitTerminalData(`\r\n\x1b[33m[Updater] Check failed: ${String(err)}\x1b[0m\r\n`);
  }
}

async function applyAppUpdateAndRestart(): Promise<void> {
  const wasRunning = isBackendActive();
  if (wasRunning) {
    await backendHost.stop();
  }

  updateState({ status: "updating", errorMessage: null });
  try {
    await appUpdater.installLatest();
    refreshInstalledVersions();
    void uvCacheManager.refreshSize();
    void tensorRtManager.probeEnvironment(true);
    updateState({ availableAppUpdate: null, status: "stopped", progress: null });
    await startBackend(true);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    updateState({
      status: "error",
      errorMessage: message,
      progress: {
        target: "app",
        stage: "error",
        percent: null,
        message,
      },
    });
    emitTerminalData(`\r\n\x1b[31m==> Update failed: ${message}\x1b[0m\r\n`);
  }
}

function registerIpcHandlers(): void {
  ipcMain.handle(IPC.GET_STATE, () => {
    // Replay buffered terminal history on initial renderer mount
    if (terminalBuffer && mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send(IPC.EVENT_TERMINAL_DATA, terminalBuffer);
    }
    return state;
  });

  ipcMain.handle(IPC.START_BACKEND, async () => {
    try {
      await startBackend(true);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ status: "error", errorMessage: message });
    }
  });

  ipcMain.handle(IPC.STOP_BACKEND, async () => {
    await backendHost.stop();
  });

  ipcMain.handle(IPC.RESTART_BACKEND, async () => {
    await backendHost.stop();
    try {
      await startBackend(false);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ status: "error", errorMessage: message });
    }
  });

  ipcMain.handle(IPC.OPEN_BROWSER, async () => {
    const url = backendHost.getAppUrl();
    if (url) {
      await shell.openExternal(url);
    }
  });

  ipcMain.handle(IPC.OPEN_CONFIG, async () => {
    await shell.openPath(backendHost.getActiveEnvFile());
  });

  ipcMain.handle(IPC.OPEN_DATA_DIR, async () => {
    await shell.openPath(paths.dataDir);
  });

  ipcMain.handle(IPC.CHECK_UPDATES, async () => {
    await checkAllUpdates();
  });

  ipcMain.handle(IPC.APPLY_APP_UPDATE, async () => {
    await applyAppUpdateAndRestart();
  });

  ipcMain.handle(IPC.ROLLBACK_APP, async () => {
    await backendHost.stop();
    try {
      appUpdater.rollback();
      refreshInstalledVersions();
      void tensorRtManager.probeEnvironment(true);
      await startBackend(true);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ status: "error", errorMessage: message });
    }
  });

  ipcMain.handle(IPC.DOWNLOAD_LAUNCHER_UPDATE, async () => {
    await launcherUpdater.downloadUpdate();
  });

  ipcMain.handle(IPC.INSTALL_LAUNCHER_UPDATE, async () => {
    await backendHost.stop();
    launcherUpdater.quitAndInstall();
  });

  ipcMain.handle(IPC.INSTALL_TENSORRT, async () => {
    const wasRunning = isBackendActive();
    if (wasRunning) {
      await backendHost.stop();
    }

    updateState({ errorMessage: null });
    try {
      await tensorRtManager.installRuntime();
      void uvCacheManager.refreshSize();
      if (state.progress?.target === "tensorrt" && state.progress.stage === "ready") {
        updateState({ progress: null });
      }
    } catch {
      return;
    }

    if (wasRunning) {
      try {
        await startBackend(false);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        updateState({ status: "error", errorMessage: message });
      }
    }
  });

  ipcMain.handle(IPC.UPDATE_SETTINGS, (_event, patch: Partial<LauncherSettingsState>) => {
    const updated = updateLauncherSettings(paths, (current) => ({
      ...current,
      useGlobalUvCache:
        typeof patch?.useGlobalUvCache === "boolean"
          ? patch.useGlobalUvCache
          : current.useGlobalUvCache,
    }));
    updateState({
      settings: {
        useGlobalUvCache: updated.useGlobalUvCache,
      },
    });
  });

  ipcMain.handle(IPC.REFRESH_UV_CACHE_INFO, async () => {
    await uvCacheManager.refreshSize();
  });

  ipcMain.handle(IPC.PRUNE_UV_CACHE, async () => {
    if (state.status === "updating" || tensorRtManager.getEnvState().installingRuntime) {
      throw new Error("Cannot prune uv cache while an installation or update is in progress.");
    }
    try {
      await uvCacheManager.pruneCache();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ errorMessage: message });
    }
  });

  ipcMain.handle(IPC.CLEAR_UV_CACHE, async () => {
    if (state.status === "updating" || tensorRtManager.getEnvState().installingRuntime) {
      throw new Error("Cannot clear uv cache while an installation or update is in progress.");
    }
    try {
      await uvCacheManager.clearCache();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ errorMessage: message });
    }
  });

  ipcMain.on(IPC.TERMINAL_RESIZE, (_event, cols: number, rows: number) => {
    backendHost.resize(cols, rows);
  });

  ipcMain.on(IPC.TERMINAL_INPUT, (_event, data: string) => {
    backendHost.writeInput(data);
  });
}

function createWindow(): void {
  mainWindow = new BrowserWindow({
    width: 1120,
    height: 760,
    minWidth: 800,
    minHeight: 520,
    title: "SportsAI Studio Launcher",
    backgroundColor: "#0f1117",
    webPreferences: {
      preload: path.join(__dirname, "../preload/index.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.setMenuBarVisibility(false);

  if (process.env.ELECTRON_RENDERER_URL) {
    void mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL);
  } else {
    void mainWindow.loadFile(path.join(__dirname, "../renderer/index.html"));
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

async function bootstrapOnStartup(): Promise<void> {
  ensureLauncherDirectories(paths);
  ensureDefaultAppEnv(paths);
  refreshInstalledVersions();
  updateState({
    settings: {
      useGlobalUvCache: readLauncherSettings(paths).useGlobalUvCache,
    },
  });
  void uvCacheManager.refreshSize();

  await checkAllUpdates();

  if (devBackendMode || state.appVersion) {
    void tensorRtManager.probeEnvironment(false);
    try {
      await startBackend(true);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateState({ status: "error", errorMessage: message });
    }
  } else if (state.availableAppUpdate) {
    emitTerminalData(
      `\r\n\x1b[36mSportsAI Studio App is not installed yet. Click "Install App v${state.availableAppUpdate.version}" above to install.\x1b[0m\r\n`,
    );
  } else {
    emitTerminalData(
      "\r\n\x1b[33mNo installed app version found and no app-v* release was detected on GitHub.\x1b[0m\r\n",
    );
  }
}

app.whenReady().then(() => {
  registerIpcHandlers();
  createWindow();
  void bootstrapOnStartup();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", (event) => {
  if (isQuitting) return;
  if (isBackendActive()) {
    event.preventDefault();
    isQuitting = true;
    void backendHost.stop().finally(() => {
      app.quit();
    });
  }
});

app.on("window-all-closed", () => {
  app.quit();
});
