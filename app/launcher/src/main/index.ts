import fs from "node:fs";
import path from "node:path";
import { app, BrowserWindow, ipcMain, shell } from "electron";
import {
  IPC,
  type AppUpdateInfo,
  type BackendStatus,
  type LauncherState,
  type LauncherUpdateInfo,
  type ModelRuntime,
  type ModelsState,
  type TensorRtEnvironmentState,
  type UpdateProgress,
} from "@shared/ipc";
import { AppUpdater, isAppVersionInstalled, readCurrentAppPointer } from "./appUpdater";
import { BackendHost } from "./backendHost";
import { LauncherUpdater } from "./launcherUpdater";
import { createInitialModelsState, ModelManager } from "./modelManager";
import {
  ensureDefaultAppEnv,
  ensureLauncherDirectories,
  getLauncherPaths,
  isDevBackendMode,
} from "./paths";
import { TensorRtManager } from "./tensorRtManager";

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
  models: createInitialModelsState(),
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
    if (status === "stopped" || status === "error") {
      modelManager.markBackendStopped();
    }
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
  (envState: TensorRtEnvironmentState) => {
    modelManager.syncTensorRtEnv(envState);
  },
  (progress: UpdateProgress | null) => updateState({ progress }),
  emitTerminalData,
);

const modelManager = new ModelManager(
  paths,
  devBackendMode,
  () => backendHost.getActiveEnvFile(),
  tensorRtManager,
  (models: ModelsState) => updateState({ models }),
  (progress: UpdateProgress | null) => updateState({ progress }),
  emitTerminalData,
);

function isBackendActive(): boolean {
  const status = backendHost.getStatus();
  return status === "running" || status === "starting";
}

async function ensureModelsAndStartBackend(openBrowserOnReady: boolean): Promise<void> {
  if (tensorRtManager.getEnvState().exporting || tensorRtManager.getEnvState().installingRuntime) {
    throw new Error("Cannot start the backend while a TensorRT operation is in progress.");
  }

  updateState({ errorMessage: null });
  await tensorRtManager.probeEnvironment(false);
  const ready = await modelManager.ensureModels();
  if (!ready) {
    // Download was cancelled by user
    updateState({ status: "stopped", errorMessage: null });
    return;
  }

  if (state.progress?.target === "models") {
    updateState({ progress: null });
  }

  const resolvedModelEnv = modelManager.getResolvedModelEnv();
  modelManager.markBackendStarted(resolvedModelEnv);
  await backendHost.start(openBrowserOnReady, resolvedModelEnv);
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
    await tensorRtManager.probeEnvironment(true);
    updateState({ availableAppUpdate: null, status: "stopped", progress: null });
    await ensureModelsAndStartBackend(true);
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
      await ensureModelsAndStartBackend(true);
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
      await ensureModelsAndStartBackend(false);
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
      await tensorRtManager.probeEnvironment(true);
      await ensureModelsAndStartBackend(true);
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

  ipcMain.handle(IPC.CHECK_MODELS, async (_event, force?: boolean) => {
    try {
      await tensorRtManager.probeEnvironment(Boolean(force));
      await modelManager.inspectModels({ force: Boolean(force) });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      emitTerminalData(`\r\n\x1b[31m[Models] Verification failed: ${message}\x1b[0m\r\n`);
    }
  });

  ipcMain.handle(IPC.ENSURE_MODELS, async (_event, modelKeys?: string[]) => {
    try {
      const ok = await modelManager.ensureModels(modelKeys);
      if (ok && state.progress?.target === "models") {
        updateState({ progress: null });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      emitTerminalData(`\r\n\x1b[31m[Models] ${message}\x1b[0m\r\n`);
    }
  });

  ipcMain.handle(IPC.CANCEL_MODELS_DOWNLOAD, async () => {
    await modelManager.cancelDownload();
  });

  ipcMain.handle(IPC.OPEN_MODELS_DIR, async () => {
    const dir = modelManager.getResolvedModelsDir();
    fs.mkdirSync(dir, { recursive: true });
    await shell.openPath(dir);
  });

  ipcMain.handle(IPC.PROBE_TENSORRT, async (_event, force?: boolean) => {
    await tensorRtManager.probeEnvironment(Boolean(force));
    await modelManager.inspectModels();
  });

  ipcMain.handle(IPC.INSTALL_TENSORRT, async () => {
    if (isBackendActive()) {
      const message = "Stop the backend before installing the TensorRT runtime.";
      emitTerminalData(`\r\n\x1b[33m[TensorRT] ${message}\x1b[0m\r\n`);
      return;
    }

    try {
      await tensorRtManager.installRuntime();
      await modelManager.inspectModels();
      if (state.progress?.target === "tensorrt" && state.progress.stage === "ready") {
        updateState({ progress: null });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      emitTerminalData(`\r\n\x1b[31m[TensorRT] ${message}\x1b[0m\r\n`);
    }
  });

  ipcMain.handle(IPC.EXPORT_MODELS_TENSORRT, async (_event, modelKeys?: string[]) => {
    if (isBackendActive()) {
      const message = "Stop the backend before exporting models to TensorRT.";
      emitTerminalData(`\r\n\x1b[33m[TensorRT] ${message}\x1b[0m\r\n`);
      return;
    }

    try {
      await modelManager.exportModelsToTensorRt(modelKeys);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      emitTerminalData(`\r\n\x1b[31m[TensorRT] ${message}\x1b[0m\r\n`);
    }
  });

  ipcMain.handle(IPC.CANCEL_TENSORRT_EXPORT, async () => {
    await tensorRtManager.cancelExport();
    await modelManager.inspectModels();
  });

  ipcMain.handle(IPC.SET_TENSORRT_FP16, async (_event, fp16: boolean) => {
    tensorRtManager.setFp16(Boolean(fp16));
    await modelManager.inspectModels();
  });

  ipcMain.handle(IPC.SET_MODEL_RUNTIME, async (_event, modelKey: string, runtime: ModelRuntime) => {
    if (runtime !== "onnx" && runtime !== "tensorrt") return;
    await modelManager.setModelRuntime(modelKey, runtime);
  });

  ipcMain.handle(IPC.DELETE_TENSORRT_ENGINE, async (_event, modelKey: string) => {
    if (isBackendActive()) {
      const message = "Stop the backend before deleting TensorRT engines.";
      emitTerminalData(`\r\n\x1b[33m[TensorRT] ${message}\x1b[0m\r\n`);
      return;
    }
    await modelManager.deleteTensorRtEngine(modelKey);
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

  await checkAllUpdates();

  if (devBackendMode || state.appVersion) {
    try {
      await ensureModelsAndStartBackend(true);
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
  void modelManager.cancelDownload();
  void tensorRtManager.cancelExport();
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
