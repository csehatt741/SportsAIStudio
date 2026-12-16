import { contextBridge, ipcRenderer } from "electron";
import {
  IPC,
  type LauncherBridgeApi,
  type LauncherSettingsState,
  type LauncherState,
} from "@shared/ipc";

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
  installTensorRt: () => ipcRenderer.invoke(IPC.INSTALL_TENSORRT),
  updateSettings: (patch: Partial<LauncherSettingsState>) =>
    ipcRenderer.invoke(IPC.UPDATE_SETTINGS, patch),
  refreshUvCacheInfo: () => ipcRenderer.invoke(IPC.REFRESH_UV_CACHE_INFO),
  pruneUvCache: () => ipcRenderer.invoke(IPC.PRUNE_UV_CACHE),
  clearUvCache: () => ipcRenderer.invoke(IPC.CLEAR_UV_CACHE),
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
