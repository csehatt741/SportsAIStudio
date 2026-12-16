import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import type { UvCacheInfo } from "@shared/ipc";
import { resolveUvExecutable, type LauncherPaths } from "./paths";

export function buildUvEnv(
  paths: LauncherPaths,
  options: { devBackendMode?: boolean; useGlobalUvCache?: boolean } = {},
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    FORCE_COLOR: "1",
  };

  if (options.devBackendMode) {
    return env;
  }

  env.UV_PYTHON_INSTALL_DIR = paths.uvPythonDir;
  if (!options.useGlobalUvCache) {
    env.UV_CACHE_DIR = paths.uvCacheDir;
  }

  return env;
}

async function computeDirectorySizeBytes(dirPath: string): Promise<number> {
  let total = 0;

  let entries: fs.Dirent[];
  try {
    entries = await fs.promises.readdir(dirPath, { withFileTypes: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "ENOENT" || code === "ENOTDIR" || code === "EACCES" || code === "EPERM") {
      return 0;
    }
    throw err;
  }

  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      total += await computeDirectorySizeBytes(fullPath);
    } else if (entry.isFile()) {
      try {
        const stat = await fs.promises.lstat(fullPath);
        total += stat.size;
      } catch {
        // Ignore transiently removed or inaccessible files
      }
    }
  }

  return total;
}

export function createInitialUvCacheInfo(paths: LauncherPaths): UvCacheInfo {
  return {
    path: paths.uvCacheDir,
    sizeBytes: null,
    calculating: false,
    busy: false,
  };
}

export class UvCacheManager {
  private info: UvCacheInfo;
  private refreshPromise: Promise<UvCacheInfo> | null = null;

  constructor(
    private readonly paths: LauncherPaths,
    private readonly onInfoChange: (info: UvCacheInfo) => void,
    private readonly onTerminalOutput: (chunk: string) => void,
  ) {
    this.info = createInitialUvCacheInfo(paths);
  }

  getInfo(): UvCacheInfo {
    return this.info;
  }

  isBusy(): boolean {
    return this.info.busy;
  }

  async refreshSize(): Promise<UvCacheInfo> {
    if (this.refreshPromise) {
      return this.refreshPromise;
    }

    const run = (async () => {
      this.setInfo({ ...this.info, calculating: true });
      try {
        const sizeBytes = await computeDirectorySizeBytes(this.paths.uvCacheDir);
        this.setInfo({ ...this.info, sizeBytes, calculating: false });
      } catch {
        this.setInfo({ ...this.info, calculating: false });
      }
      return this.info;
    })();

    this.refreshPromise = run;
    try {
      return await run;
    } finally {
      this.refreshPromise = null;
    }
  }

  async pruneCache(): Promise<UvCacheInfo> {
    return this.runCacheCommand("prune", ["cache", "prune"]);
  }

  async clearCache(): Promise<UvCacheInfo> {
    return this.runCacheCommand("clear", ["cache", "clean"]);
  }

  private async runCacheCommand(action: "prune" | "clear", args: string[]): Promise<UvCacheInfo> {
    if (this.info.busy) {
      return this.info;
    }

    const label = action === "prune" ? "Pruning" : "Clearing";
    this.setInfo({ ...this.info, busy: true });
    this.onTerminalOutput(`\r\n\x1b[36m==> ${label} app-local uv package cache (${this.paths.uvCacheDir})...\x1b[0m\r\n`);

    const uvExe = resolveUvExecutable();
    const uvEnv = buildUvEnv(this.paths, { devBackendMode: false, useGlobalUvCache: false });

    try {
      await this.spawnAndStream(uvExe, args, uvEnv);
      this.onTerminalOutput(
        `\x1b[32m==> App-local uv package cache ${action === "prune" ? "pruned" : "cleared"}.\x1b[0m\r\n`,
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.onTerminalOutput(`\x1b[31m==> Failed to ${action} uv cache: ${message}\x1b[0m\r\n`);
      throw err;
    } finally {
      this.setInfo({ ...this.info, busy: false });
      await this.refreshSize();
    }

    return this.info;
  }

  private spawnAndStream(command: string, args: string[], env: NodeJS.ProcessEnv): Promise<void> {
    return new Promise((resolve, reject) => {
      const child = spawn(command, args, {
        env,
        windowsHide: true,
      });

      child.stdout.on("data", (data: Buffer) => {
        this.onTerminalOutput(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.stderr.on("data", (data: Buffer) => {
        this.onTerminalOutput(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.on("error", (err) => {
        reject(new Error(`Failed to execute '${command}': ${err.message}`));
      });

      child.on("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          reject(new Error(`uv exited with code ${code ?? "unknown"} (${args.join(" ")})`));
        }
      });
    });
  }

  private setInfo(next: UvCacheInfo): void {
    this.info = next;
    this.onInfoChange(next);
  }
}
