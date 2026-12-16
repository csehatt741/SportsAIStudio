import fs from "node:fs";
import path from "node:path";
import { execFile, spawn } from "node:child_process";
import type { TensorRtEnvironmentState, UpdateProgress } from "@shared/ipc";
import {
  getAppPythonPath,
  getTensorRtRequirementsPath,
  isAppVersionInstalled,
  readCurrentAppPointer,
} from "./appUpdater";
import { readLauncherSettings, updateLauncherSettings } from "./launcherSettings";
import { getDevWorkspaceRoot, resolveUvExecutable, type LauncherPaths } from "./paths";
import { buildUvEnv } from "./uvCache";

const PROBE_SCRIPT = [
  "import json",
  "cuda = False",
  "gpu = None",
  "trt_installed = False",
  "trt_version = None",
  "try:",
  "  import torch",
  "  cuda = bool(torch.cuda.is_available())",
  "  if cuda:",
  "    gpu = torch.cuda.get_device_name(0)",
  "except Exception:",
  "  pass",
  "try:",
  "  import tensorrt as trt",
  "  trt_installed = True",
  "  trt_version = getattr(trt, '__version__', None)",
  "except Exception:",
  "  pass",
  "print(json.dumps({'cudaAvailable': cuda, 'gpuName': gpu, 'tensorrtInstalled': trt_installed, 'tensorrtVersion': trt_version}))",
].join("\n");

export function createInitialTensorRtState(): TensorRtEnvironmentState {
  return {
    probed: false,
    probing: false,
    cudaAvailable: false,
    gpuName: null,
    tensorrtInstalled: false,
    tensorrtVersion: null,
    canInstallRuntime: false,
    installingRuntime: false,
    errorMessage: null,
  };
}

export class TensorRtManager {
  private envState: TensorRtEnvironmentState = createInitialTensorRtState();
  private probePromise: Promise<TensorRtEnvironmentState> | null = null;

  constructor(
    private readonly paths: LauncherPaths,
    private readonly devBackendMode: boolean,
    private readonly onEnvChange: (envState: TensorRtEnvironmentState) => void,
    private readonly onProgress: (progress: UpdateProgress | null) => void,
    private readonly onTerminalOutput: (chunk: string) => void,
  ) {}

  getEnvState(): TensorRtEnvironmentState {
    return this.envState;
  }

  isBusy(): boolean {
    return this.envState.probing || this.envState.installingRuntime;
  }

  resolveActivePythonPath(): string | null {
    if (this.devBackendMode) {
      const candidate = path.join(getDevWorkspaceRoot(), ".venv", "Scripts", "python.exe");
      return fs.existsSync(candidate) ? candidate : null;
    }

    const pointer = readCurrentAppPointer(this.paths);
    if (!pointer.version || !isAppVersionInstalled(this.paths, pointer.version)) {
      return null;
    }

    const candidate = getAppPythonPath(this.paths, pointer.version);
    return fs.existsSync(candidate) ? candidate : null;
  }

  resolveTensorRtRequirementsPath(): string | null {
    if (this.devBackendMode) {
      return null;
    }

    const pointer = readCurrentAppPointer(this.paths);
    if (!pointer.version || !isAppVersionInstalled(this.paths, pointer.version)) {
      return null;
    }

    const candidate = getTensorRtRequirementsPath(this.paths, pointer.version);
    return fs.existsSync(candidate) ? candidate : null;
  }

  async probeEnvironment(force = false): Promise<TensorRtEnvironmentState> {
    if (this.probePromise) {
      return this.probePromise;
    }
    if (this.envState.probed && !force) {
      return this.envState;
    }

    const run = this.runProbe();
    this.probePromise = run;
    try {
      return await run;
    } finally {
      this.probePromise = null;
    }
  }

  private async runProbe(): Promise<TensorRtEnvironmentState> {
    const pythonExe = this.resolveActivePythonPath();
    const canInstallRuntime = this.devBackendMode || this.resolveTensorRtRequirementsPath() !== null;

    if (!pythonExe) {
      this.setEnvState({
        ...this.envState,
        probed: true,
        probing: false,
        cudaAvailable: false,
        gpuName: null,
        tensorrtInstalled: false,
        tensorrtVersion: null,
        canInstallRuntime,
        errorMessage: null,
      });
      return this.envState;
    }

    this.setEnvState({ ...this.envState, probing: true, errorMessage: null });

    try {
      const stdout = await new Promise<string>((resolve, reject) => {
        execFile(
          pythonExe,
          ["-c", PROBE_SCRIPT],
          {
            windowsHide: true,
            timeout: 20_000,
            env: { ...process.env, PYTHONUTF8: "1" },
          },
          (err, out, stderr) => {
            if (err) {
              reject(new Error(stderr?.trim() || err.message));
            } else {
              resolve(out);
            }
          },
        );
      });

      const lastLine = stdout
        .trim()
        .split(/\r?\n/)
        .filter((l) => l.trim().startsWith("{"))
        .pop();
      if (!lastLine) {
        throw new Error("Unexpected probe output from Python environment.");
      }

      const parsed = JSON.parse(lastLine) as {
        cudaAvailable?: boolean;
        gpuName?: string | null;
        tensorrtInstalled?: boolean;
        tensorrtVersion?: string | null;
      };

      this.setEnvState({
        ...this.envState,
        probed: true,
        probing: false,
        cudaAvailable: Boolean(parsed.cudaAvailable),
        gpuName: typeof parsed.gpuName === "string" ? parsed.gpuName : null,
        tensorrtInstalled: Boolean(parsed.tensorrtInstalled),
        tensorrtVersion: typeof parsed.tensorrtVersion === "string" ? parsed.tensorrtVersion : null,
        canInstallRuntime,
        errorMessage: null,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setEnvState({
        ...this.envState,
        probed: true,
        probing: false,
        cudaAvailable: false,
        gpuName: null,
        tensorrtInstalled: false,
        tensorrtVersion: null,
        canInstallRuntime,
        errorMessage: `TensorRT probe failed: ${message}`,
      });
    }

    return this.envState;
  }

  async installRuntime(): Promise<TensorRtEnvironmentState> {
    if (this.envState.installingRuntime) {
      return this.envState;
    }

    const pythonExe = this.resolveActivePythonPath();
    if (!pythonExe) {
      throw new Error("No active Python environment found. Install the SportsAI Studio App first.");
    }

    const uvExe = resolveUvExecutable();
    const settings = readLauncherSettings(this.paths);
    const uvEnv = buildUvEnv(this.paths, {
      devBackendMode: this.devBackendMode,
      useGlobalUvCache: settings.useGlobalUvCache,
    });

    let args: string[];
    let cwd: string | undefined;

    if (this.devBackendMode) {
      args = ["sync", "--locked", "--all-packages", "--extra", "tensorrt"];
      cwd = getDevWorkspaceRoot();
    } else {
      const trtReqPath = this.resolveTensorRtRequirementsPath();
      if (!trtReqPath) {
        throw new Error(
          "This installed App version does not include TensorRT requirements (requirements-tensorrt.txt). Update the App first.",
        );
      }
      args = ["pip", "install", "--python", pythonExe, "--index-strategy", "unsafe-best-match", "-r", trtReqPath];
    }

    this.setEnvState({ ...this.envState, installingRuntime: true, errorMessage: null });
    this.onProgress({
      target: "tensorrt",
      stage: "installing",
      percent: null,
      message: "Installing TensorRT runtime via uv (cached wheels reused)...",
    });
    this.log("\r\n\x1b[36m==> Installing TensorRT runtime...\x1b[0m\r\n");

    try {
      await this.spawnAndStream(uvExe, args, { env: uvEnv, cwd });

      updateLauncherSettings(this.paths, (current) => ({
        ...current,
        tensorRtRuntimeEnabled: true,
      }));

      this.setEnvState({ ...this.envState, installingRuntime: false });
      const probed = await this.probeEnvironment(true);

      this.onProgress({
        target: "tensorrt",
        stage: "ready",
        percent: 100,
        message: probed.tensorrtVersion
          ? `TensorRT ${probed.tensorrtVersion} installed.`
          : "TensorRT runtime installed.",
      });
      this.log(
        `\x1b[32m==> TensorRT runtime ready${probed.tensorrtVersion ? ` (v${probed.tensorrtVersion})` : ""}.\x1b[0m\r\n`,
      );
      return probed;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setEnvState({ ...this.envState, installingRuntime: false, errorMessage: message });
      this.onProgress({
        target: "tensorrt",
        stage: "error",
        percent: null,
        message,
      });
      this.log(`\r\n\x1b[31m==> TensorRT installation failed: ${message}\x1b[0m\r\n`);
      throw err;
    }
  }

  private spawnAndStream(
    command: string,
    args: string[],
    options: { env?: NodeJS.ProcessEnv; cwd?: string },
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const child = spawn(command, args, {
        env: options.env,
        cwd: options.cwd,
        windowsHide: true,
      });

      child.stdout.on("data", (data: Buffer) => {
        this.log(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.stderr.on("data", (data: Buffer) => {
        this.log(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.on("error", (err) => {
        reject(new Error(`Failed to execute '${command}': ${err.message}`));
      });

      child.on("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          reject(new Error(`Process exited with code ${code ?? "unknown"}`));
        }
      });
    });
  }

  private setEnvState(next: TensorRtEnvironmentState): void {
    this.envState = next;
    this.onEnvChange(next);
  }

  private log(text: string): void {
    this.onTerminalOutput(text);
  }
}
