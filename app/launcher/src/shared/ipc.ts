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
  target: "app" | "launcher" | "models" | "tensorrt";
  stage: "checking" | "downloading" | "verifying" | "installing" | "exporting" | "ready" | "error";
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

export type ModelRuntime = "onnx" | "tensorrt";
export type ActiveModelRuntime = "onnx" | "tensorrt" | "custom";

export type TensorRtEngineStatus = "none" | "queued" | "exporting" | "ready" | "stale" | "error";

export interface ModelTensorRtState {
  status: TensorRtEngineStatus;
  engineFile: string | null;
  enginePath: string | null;
  engineSize: number | null;
  batchSize: number;
  builtBatchSize: number | null;
  fp16: boolean | null;
  staleReason: string | null;
  errorMessage: string | null;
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
  exporting: boolean;
  fp16: boolean;
  restartRequired: boolean;
  errorMessage: string | null;
}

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
  preferredRuntime: ModelRuntime;
  activeRuntime: ActiveModelRuntime;
  tensorrt: ModelTensorRtState;
}

export interface ModelsState {
  manifestVersion: string | null;
  manifestTag: string | null;
  modelsDir: string | null;
  checking: boolean;
  downloading: boolean;
  models: ModelItemState[];
  tensorrt: TensorRtEnvironmentState;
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
  PROBE_TENSORRT: "launcher:probe-tensorrt",
  INSTALL_TENSORRT: "launcher:install-tensorrt",
  EXPORT_MODELS_TENSORRT: "launcher:export-models-tensorrt",
  CANCEL_TENSORRT_EXPORT: "launcher:cancel-tensorrt-export",
  SET_TENSORRT_FP16: "launcher:set-tensorrt-fp16",
  SET_MODEL_RUNTIME: "launcher:set-model-runtime",
  DELETE_TENSORRT_ENGINE: "launcher:delete-tensorrt-engine",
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
  probeTensorRt: (force?: boolean) => Promise<void>;
  installTensorRt: () => Promise<void>;
  exportModelsTensorRt: (modelKeys?: string[]) => Promise<void>;
  cancelTensorRtExport: () => Promise<void>;
  setTensorRtFp16: (fp16: boolean) => Promise<void>;
  setModelRuntime: (modelKey: string, runtime: ModelRuntime) => Promise<void>;
  deleteTensorRtEngine: (modelKey: string) => Promise<void>;
  resizeTerminal: (cols: number, rows: number) => void;
  sendTerminalInput: (data: string) => void;
  onStateChange: (callback: (state: LauncherState) => void) => () => void;
  onTerminalData: (callback: (chunk: string) => void) => () => void;
}
