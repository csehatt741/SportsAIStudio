import { contextBridge, ipcRenderer } from "electron";
import { IPC, type LauncherBridgeApi, type LauncherState, type ModelRuntime } from "@shared/ipc";

const launcherApi: LauncherBridgeApi = {
  getState: () => ipcRenderer.invoke(IPC.GET_STATE),
  startBackend: () => ipcRenderer.invoke(IPC.START_BACKEND),
  stopBackend: () => ipcRenderer.invoke(IPC.STOP_BACKEND),
  restartBackend: () => ipcRenderer.invoke(IPC.RESTART_BACKEND),
  openBrowser: () => ipcRenderer.invoke(IPC.OPEN_BROWSER),
  openConfig: () => ipcRenderer.invoke(IPC.OPEN_CONFIG),
  openDataDir: () => ipcRenderer.invoke(IPC.OPEN_DATA_DIR),
  checkUpdates: () => ipcRenderer.invoke(IPC.CHECK_UPDATES),
  applyAppUpdate: () => ipcRenderer.invoke(IPC.APPLY_APP_UPDATE),
  rollbackApp: () => ipcRenderer.invoke(IPC.ROLLBACK_APP),
  downloadLauncherUpdate: () => ipcRenderer.invoke(IPC.DOWNLOAD_LAUNCHER_UPDATE),
  installLauncherUpdate: () => ipcRenderer.invoke(IPC.INSTALL_LAUNCHER_UPDATE),
  checkModels: (force?: boolean) => ipcRenderer.invoke(IPC.CHECK_MODELS, force),
  ensureModels: (modelKeys?: string[]) => ipcRenderer.invoke(IPC.ENSURE_MODELS, modelKeys),
  cancelModelsDownload: () => ipcRenderer.invoke(IPC.CANCEL_MODELS_DOWNLOAD),
  openModelsDir: () => ipcRenderer.invoke(IPC.OPEN_MODELS_DIR),
  probeTensorRt: (force?: boolean) => ipcRenderer.invoke(IPC.PROBE_TENSORRT, force),
  installTensorRt: () => ipcRenderer.invoke(IPC.INSTALL_TENSORRT),
  exportModelsTensorRt: (modelKeys?: string[]) => ipcRenderer.invoke(IPC.EXPORT_MODELS_TENSORRT, modelKeys),
  cancelTensorRtExport: () => ipcRenderer.invoke(IPC.CANCEL_TENSORRT_EXPORT),
  setTensorRtFp16: (fp16: boolean) => ipcRenderer.invoke(IPC.SET_TENSORRT_FP16, fp16),
  setModelRuntime: (modelKey: string, runtime: ModelRuntime) =>
    ipcRenderer.invoke(IPC.SET_MODEL_RUNTIME, modelKey, runtime),
  deleteTensorRtEngine: (modelKey: string) => ipcRenderer.invoke(IPC.DELETE_TENSORRT_ENGINE, modelKey),
  resizeTerminal: (cols: number, rows: number) => ipcRenderer.send(IPC.TERMINAL_RESIZE, cols, rows),
  sendTerminalInput: (data: string) => ipcRenderer.send(IPC.TERMINAL_INPUT, data),
  onStateChange: (callback: (state: LauncherState) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, nextState: LauncherState) => callback(nextState);
    ipcRenderer.on(IPC.EVENT_STATE, listener);
    return () => ipcRenderer.removeListener(IPC.EVENT_STATE, listener);
  },
  onTerminalData: (callback: (chunk: string) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, chunk: string) => callback(chunk);
    ipcRenderer.on(IPC.EVENT_TERMINAL_DATA, listener);
    return () => ipcRenderer.removeListener(IPC.EVENT_TERMINAL_DATA, listener);
  },
};

contextBridge.exposeInMainWorld("launcher", launcherApi);
