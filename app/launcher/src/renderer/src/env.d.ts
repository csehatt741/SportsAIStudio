/// <reference types="vite/client" />

import type { LauncherBridgeApi } from "@shared/ipc";

declare global {
  interface Window {
    launcher: LauncherBridgeApi;
  }
}

export {};
