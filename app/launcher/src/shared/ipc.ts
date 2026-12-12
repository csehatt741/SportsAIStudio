export type BackendStatus = "stopped" | "updating" | "starting" | "running" | "error";

export interface AppUpdateInfo {
  version: string;
  tag: string;
  releaseUrl: string;
  publishedAt: string | null;
  notes: string;
}

export interface LauncherUpdateInfo {
  version: string;
  tag: string;
  releaseUrl: string;
  notes: string;
  downloaded: boolean;
}

export interface UpdateProgress {
  target: "app" | "launcher" | "models";
  stage: "checking" | "downloading" | "verifying" | "installing" | "ready" | "error";
  percent: number | null;
  message: string;
}

export type ModelStatus =
  | "valid"
  | "missing"
  | "invalid"
  | "downloading"
  | "verifying"
  | "custom-ok"
  | "custom-missing"
  | "error";

export interface ModelItemState {
  key: string;
  label: string;
  fileName: string;
  resolvedPath: string;
  expectedSize: number | null;
  downloadedBytes: number | null;
  percent: number | null;
  isCustom: boolean;
  status: ModelStatus;
  errorMessage: string | null;
}

export interface ModelsState {
  manifestVersion: string | null;
  manifestTag: string | null;
  modelsDir: string | null;
  checking: boolean;
  downloading: boolean;
  models: ModelItemState[];
  errorMessage: string | null;
}

export interface LauncherState {
  status: BackendStatus;
  errorMessage: string | null;
  launcherVersion: string;
  appVersion: string | null;
  previousAppVersion: string | null;
  devBackendMode: boolean;
  appUrl: string | null;
  availableAppUpdate: AppUpdateInfo | null;
  availableLauncherUpdate: LauncherUpdateInfo | null;
  progress: UpdateProgress | null;
  models: ModelsState;
}

export const IPC = {
  GET_STATE: "launcher:get-state",
  START_BACKEND: "launcher:start-backend",
  STOP_BACKEND: "launcher:stop-backend",
  RESTART_BACKEND: "launcher:restart-backend",
  OPEN_BROWSER: "launcher:open-browser",
  OPEN_CONFIG: "launcher:open-config",
  OPEN_DATA_DIR: "launcher:open-data-dir",
  CHECK_UPDATES: "launcher:check-updates",
  APPLY_APP_UPDATE: "launcher:apply-app-update",
  ROLLBACK_APP: "launcher:rollback-app",
  DOWNLOAD_LAUNCHER_UPDATE: "launcher:download-launcher-update",
  INSTALL_LAUNCHER_UPDATE: "launcher:install-launcher-update",
  CHECK_MODELS: "launcher:check-models",
  ENSURE_MODELS: "launcher:ensure-models",
  CANCEL_MODELS_DOWNLOAD: "launcher:cancel-models-download",
  OPEN_MODELS_DIR: "launcher:open-models-dir",
  TERMINAL_RESIZE: "launcher:terminal-resize",
  TERMINAL_INPUT: "launcher:terminal-input",
  EVENT_STATE: "launcher:event-state",
  EVENT_TERMINAL_DATA: "launcher:event-terminal-data",
} as const;

export interface LauncherBridgeApi {
  getState: () => Promise<LauncherState>;
  startBackend: () => Promise<void>;
  stopBackend: () => Promise<void>;
  restartBackend: () => Promise<void>;
  openBrowser: () => Promise<void>;
  openConfig: () => Promise<void>;
  openDataDir: () => Promise<void>;
  checkUpdates: () => Promise<void>;
  applyAppUpdate: () => Promise<void>;
  rollbackApp: () => Promise<void>;
  downloadLauncherUpdate: () => Promise<void>;
  installLauncherUpdate: () => Promise<void>;
  checkModels: (force?: boolean) => Promise<void>;
  ensureModels: (modelKeys?: string[]) => Promise<void>;
  cancelModelsDownload: () => Promise<void>;
  openModelsDir: () => Promise<void>;
  resizeTerminal: (cols: number, rows: number) => void;
  sendTerminalInput: (data: string) => void;
  onStateChange: (callback: (state: LauncherState) => void) => () => void;
  onTerminalData: (callback: (chunk: string) => void) => () => void;
}
