import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { app } from "electron";

export interface LauncherPaths {
  rootDir: string;
  uvCacheDir: string;
  uvPythonDir: string;
  appDir: string;
  appReleasesDir: string;
  appCurrentFile: string;
  appStagingDir: string;
  dataDir: string;
  modelsDir: string;
  videosDir: string;
  detectionsDir: string;
  configDir: string;
  appEnvFile: string;
  launcherSettingsFile: string;
  logsDir: string;
}

export function getLauncherPaths(): LauncherPaths {
  const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
  const rootDir = path.join(localAppData, "SportsAIStudio");
  const appDir = path.join(rootDir, "app");
  const dataDir = path.join(rootDir, "data");
  const configDir = path.join(rootDir, "config");

  return {
    rootDir,
    uvCacheDir: path.join(rootDir, "uv-cache"),
    uvPythonDir: path.join(rootDir, "uv-python"),
    appDir,
    appReleasesDir: path.join(appDir, "releases"),
    appCurrentFile: path.join(appDir, "current.json"),
    appStagingDir: path.join(appDir, "staging"),
    dataDir,
    modelsDir: path.join(dataDir, "models"),
    videosDir: path.join(dataDir, "videos"),
    detectionsDir: path.join(dataDir, "detections"),
    configDir,
    appEnvFile: path.join(configDir, "app.env"),
    launcherSettingsFile: path.join(configDir, "launcher-settings.json"),
    logsDir: path.join(rootDir, "logs"),
  };
}

export function ensureLauncherDirectories(paths: LauncherPaths): void {
  const dirs = [
    paths.rootDir,
    paths.uvCacheDir,
    paths.uvPythonDir,
    paths.appDir,
    paths.appReleasesDir,
    paths.dataDir,
    paths.modelsDir,
    paths.videosDir,
    paths.detectionsDir,
    paths.configDir,
    paths.logsDir,
  ];

  for (const dir of dirs) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

export function ensureDefaultAppEnv(paths: LauncherPaths): void {
  if (fs.existsSync(paths.appEnvFile)) {
    return;
  }

  const normalize = (p: string) => p.replace(/\\/g, "/");
  const content = [
    "# SportsAI Studio runtime configuration (auto-generated on first launch)",
    "",
    "# Data paths",
    `MODEL_PATH=${normalize(paths.modelsDir)}`,
    `VIDEO_PATH=${normalize(paths.videosDir)}`,
    `VIDEO_DETECTIONS_PATH=${normalize(paths.detectionsDir)}`,
    "",
    "# Optional: YouTube cookies file",
    "# COOKIE_FILE=",
    "",
    "# Optional: Ollama agent host (uncomment to enable the AI agent)",
    "# AGENT_OLLAMA_HOST=http://localhost:11434",
    "",
  ].join("\n");

  fs.writeFileSync(paths.appEnvFile, content, "utf-8");
}

export function resolveUvExecutable(): string {
  const candidates: string[] = [];

  if (app.isPackaged) {
    candidates.push(path.join(process.resourcesPath, "bin", "uv.exe"));
  } else {
    candidates.push(path.join(app.getAppPath(), "resources", "bin", "uv.exe"));
  }

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // Fallback to uv on PATH in development
  return "uv";
}

export function getDevWorkspaceRoot(): string {
  // app/launcher -> repo root
  return path.resolve(app.getAppPath(), "..", "..");
}

export function isDevBackendMode(): boolean {
  return (
    process.env.LAUNCHER_DEV_BACKEND === "1" ||
    process.argv.includes("--dev-backend")
  );
}
