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
  target: "app" | "launcher" | "tensorrt";
  stage: "checking" | "downloading" | "verifying" | "installing" | "ready" | "error";
  percent: number | null;
  message: string;
}

export interface TensorRtEnvironmentState {
  probed: boolean;
  probing: boolean;
  cudaAvailable: boolean;
  gpuName: string | null;
  tensorrtInstalled: boolean;
  tensorrtVersion: string | null;
  canInstallRuntime: boolean;
  installingRuntime: boolean;
  errorMessage: string | null;
}

export interface LauncherSettingsState {
  useGlobalUvCache: boolean;
}

export interface UvCacheInfo {
  path: string;
  sizeBytes: number | null;
  calculating: boolean;
  busy: boolean;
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
  tensorrt: TensorRtEnvironmentState;
  settings: LauncherSettingsState;
  uvCache: UvCacheInfo;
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
  INSTALL_TENSORRT: "launcher:install-tensorrt",
  UPDATE_SETTINGS: "launcher:update-settings",
  REFRESH_UV_CACHE_INFO: "launcher:refresh-uv-cache-info",
  PRUNE_UV_CACHE: "launcher:prune-uv-cache",
  CLEAR_UV_CACHE: "launcher:clear-uv-cache",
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
  installTensorRt: () => Promise<void>;
  updateSettings: (patch: Partial<LauncherSettingsState>) => Promise<void>;
  refreshUvCacheInfo: () => Promise<void>;
  pruneUvCache: () => Promise<void>;
  clearUvCache: () => Promise<void>;
  resizeTerminal: (cols: number, rows: number) => void;
  sendTerminalInput: (data: string) => void;
  onStateChange: (callback: (state: LauncherState) => void) => () => void;
  onTerminalData: (callback: (chunk: string) => void) => () => void;
}
