import fs from "node:fs";
import path from "node:path";
import type { LauncherPaths } from "./paths";

export interface LauncherSettings {
  tensorRtRuntimeEnabled: boolean;
  useGlobalUvCache: boolean;
}

const DEFAULT_SETTINGS: LauncherSettings = {
  tensorRtRuntimeEnabled: false,
  useGlobalUvCache: false,
};

export function readLauncherSettings(paths: LauncherPaths): LauncherSettings {
  if (!fs.existsSync(paths.launcherSettingsFile)) {
    return { ...DEFAULT_SETTINGS };
  }

  try {
    const parsed = JSON.parse(fs.readFileSync(paths.launcherSettingsFile, "utf-8")) as Partial<LauncherSettings>;
    return {
      tensorRtRuntimeEnabled: Boolean(parsed.tensorRtRuntimeEnabled),
      useGlobalUvCache: Boolean(parsed.useGlobalUvCache),
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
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
