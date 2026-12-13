import fs from "node:fs";
import path from "node:path";
import type { ModelRuntime } from "@shared/ipc";
import type { LauncherPaths } from "./paths";

export interface LauncherSettings {
  tensorRtRuntimeEnabled: boolean;
  tensorRtFp16: boolean;
  modelRuntimes: Record<string, ModelRuntime>;
}

const DEFAULT_SETTINGS: LauncherSettings = {
  tensorRtRuntimeEnabled: false,
  tensorRtFp16: true,
  modelRuntimes: {},
};

export function readLauncherSettings(paths: LauncherPaths): LauncherSettings {
  if (!fs.existsSync(paths.launcherSettingsFile)) {
    return {
      ...DEFAULT_SETTINGS,
      modelRuntimes: {},
    };
  }

  try {
    const parsed = JSON.parse(fs.readFileSync(paths.launcherSettingsFile, "utf-8")) as Partial<LauncherSettings>;
    const modelRuntimes: Record<string, ModelRuntime> = {};
    if (parsed.modelRuntimes && typeof parsed.modelRuntimes === "object") {
      for (const [key, value] of Object.entries(parsed.modelRuntimes)) {
        if (value === "onnx" || value === "tensorrt") {
          modelRuntimes[key] = value;
        }
      }
    }

    return {
      tensorRtRuntimeEnabled: Boolean(parsed.tensorRtRuntimeEnabled),
      tensorRtFp16: typeof parsed.tensorRtFp16 === "boolean" ? parsed.tensorRtFp16 : true,
      modelRuntimes,
    };
  } catch {
    return {
      ...DEFAULT_SETTINGS,
      modelRuntimes: {},
    };
  }
}

export function writeLauncherSettings(paths: LauncherPaths, settings: LauncherSettings): void {
  fs.mkdirSync(path.dirname(paths.launcherSettingsFile), { recursive: true });
  const tmpFile = `${paths.launcherSettingsFile}.tmp`;
  fs.writeFileSync(tmpFile, `${JSON.stringify(settings, null, 2)}\n`, "utf-8");
  fs.renameSync(tmpFile, paths.launcherSettingsFile);
}

export function updateLauncherSettings(
  paths: LauncherPaths,
  updater: (current: LauncherSettings) => LauncherSettings,
): LauncherSettings {
  const next = updater(readLauncherSettings(paths));
  writeLauncherSettings(paths, next);
  return next;
}
