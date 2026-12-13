import fs from "node:fs";
import path from "node:path";
import { execFile, spawn, type ChildProcess } from "node:child_process";
import type { ModelTensorRtState, TensorRtEnvironmentState, UpdateProgress } from "@shared/ipc";
import {
  getAppPythonPath,
  getTensorRtRequirementsPath,
  isAppVersionInstalled,
  readCurrentAppPointer,
} from "./appUpdater";
import { readLauncherSettings, updateLauncherSettings } from "./launcherSettings";
import { getDevWorkspaceRoot, resolveUvExecutable, type LauncherPaths } from "./paths";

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

export interface TensorRtEngineMeta {
  modelKey: string;
  engineFile: string;
  sourceOnnxFile: string;
  sourceOnnxSha256: string;
  batchSize: number;
  optBatchSize: number;
  fp16: boolean;
  tensorrtVersion: string | null;
  gpuName: string | null;
  exportedAt: string;
}

export interface ExportTarget {
  key: string;
  label: string;
  onnxPath: string;
  onnxFile: string;
  onnxSha256: string;
  batchSize: number;
}

export interface DiscoveredEngine {
  engineFile: string;
  enginePath: string;
  size: number;
  meta: TensorRtEngineMeta | null;
}

function killProcessTreeWindows(pid: number): Promise<void> {
  return new Promise((resolve) => {
    execFile("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true }, () => {
      resolve();
    });
  });
}

export function createInitialTensorRtState(fp16 = true): TensorRtEnvironmentState {
  return {
    probed: false,
    probing: false,
    cudaAvailable: false,
    gpuName: null,
    tensorrtInstalled: false,
    tensorrtVersion: null,
    canInstallRuntime: false,
    installingRuntime: false,
    exporting: false,
    fp16,
    restartRequired: false,
    errorMessage: null,
  };
}

export function getEngineMetaPath(enginePath: string): string {
  return `${enginePath}.meta.json`;
}

export function buildExpectedEngineFileName(onnxFile: string, batchSize: number, fp16: boolean): string {
  const stem = path.parse(onnxFile).name;
  const precision = fp16 ? "fp16" : "fp32";
  return `${stem}_b${batchSize}_${precision}.engine`;
}

export function readEngineMeta(enginePath: string): TensorRtEngineMeta | null {
  const metaPath = getEngineMetaPath(enginePath);
  if (!fs.existsSync(metaPath)) {
    return null;
  }
  try {
    return JSON.parse(fs.readFileSync(metaPath, "utf-8")) as TensorRtEngineMeta;
  } catch {
    return null;
  }
}

export function writeEngineMeta(enginePath: string, meta: TensorRtEngineMeta): void {
  const metaPath = getEngineMetaPath(enginePath);
  const tmpPath = `${metaPath}.tmp`;
  fs.writeFileSync(tmpPath, `${JSON.stringify(meta, null, 2)}\n`, "utf-8");
  fs.renameSync(tmpPath, metaPath);
}

export function discoverEngineForModel(
  modelsDir: string,
  modelKey: string,
  onnxFile: string,
  preferredBatchSize: number,
  preferredFp16: boolean,
): DiscoveredEngine | null {
  if (!fs.existsSync(modelsDir)) {
    return null;
  }

  const stem = path.parse(onnxFile).name;
  const expectedFile = buildExpectedEngineFileName(onnxFile, preferredBatchSize, preferredFp16);

  let entries: string[];
  try {
    entries = fs.readdirSync(modelsDir);
  } catch {
    return null;
  }

  const candidates: DiscoveredEngine[] = [];
  for (const name of entries) {
    if (!name.endsWith(".engine")) {
      continue;
    }
    if (!name.startsWith(`${stem}_`)) {
      continue;
    }
    const fullPath = path.join(modelsDir, name);
    let stat: fs.Stats;
    try {
      stat = fs.statSync(fullPath);
      if (!stat.isFile()) continue;
    } catch {
      continue;
    }
    const meta = readEngineMeta(fullPath);
    if (meta && meta.modelKey !== modelKey) {
      continue;
    }
    candidates.push({
      engineFile: name,
      enginePath: fullPath,
      size: stat.size,
      meta,
    });
  }

  if (candidates.length === 0) {
    return null;
  }

  // Prefer the exact expected filename for current batch size & precision, otherwise newest exported
  const exact = candidates.find((c) => c.engineFile === expectedFile);
  if (exact) {
    return exact;
  }

  candidates.sort((a, b) => {
    const aTime = a.meta?.exportedAt ? Date.parse(a.meta.exportedAt) : 0;
    const bTime = b.meta?.exportedAt ? Date.parse(b.meta.exportedAt) : 0;
    return bTime - aTime;
  });
  return candidates[0];
}

export function deleteEnginesForModel(modelsDir: string, modelKey: string, onnxFile: string): boolean {
  if (!fs.existsSync(modelsDir)) {
    return false;
  }

  const stem = path.parse(onnxFile).name;
  let removed = false;
  for (const name of fs.readdirSync(modelsDir)) {
    if (!name.endsWith(".engine") || !name.startsWith(`${stem}_`)) {
      continue;
    }
    const fullPath = path.join(modelsDir, name);
    const meta = readEngineMeta(fullPath);
    if (meta && meta.modelKey !== modelKey) {
      continue;
    }
    fs.rmSync(fullPath, { force: true });
    fs.rmSync(getEngineMetaPath(fullPath), { force: true });
    fs.rmSync(`${fullPath}.part`, { force: true });
    removed = true;
  }
  return removed;
}

export class TensorRtManager {
  private envState: TensorRtEnvironmentState;
  private activeChild: ChildProcess | null = null;
  private activePartPath: string | null = null;
  private cancelled = false;
  private probePromise: Promise<TensorRtEnvironmentState> | null = null;

  constructor(
    private readonly paths: LauncherPaths,
    private readonly devBackendMode: boolean,
    private readonly onEnvChange: (envState: TensorRtEnvironmentState) => void,
    private readonly onProgress: (progress: UpdateProgress | null) => void,
    private readonly onTerminalOutput: (chunk: string) => void,
  ) {
    const settings = readLauncherSettings(this.paths);
    this.envState = createInitialTensorRtState(settings.tensorRtFp16);
  }

  getEnvState(): TensorRtEnvironmentState {
    return this.envState;
  }

  isBusy(): boolean {
    return this.envState.probing || this.envState.installingRuntime || this.envState.exporting;
  }

  setFp16(fp16: boolean): void {
    updateLauncherSettings(this.paths, (current) => ({
      ...current,
      tensorRtFp16: fp16,
    }));
    this.setEnvState({ ...this.envState, fp16 });
  }

  setRestartRequired(restartRequired: boolean): void {
    if (this.envState.restartRequired !== restartRequired) {
      this.setEnvState({ ...this.envState, restartRequired });
    }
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
    if (this.envState.installingRuntime || this.envState.exporting) {
      return this.envState;
    }

    const pythonExe = this.resolveActivePythonPath();
    if (!pythonExe) {
      throw new Error("No active Python environment found. Install the SportsAI Studio App first.");
    }

    const uvExe = resolveUvExecutable();
    const uvEnv: NodeJS.ProcessEnv = {
      ...process.env,
      UV_CACHE_DIR: this.paths.uvCacheDir,
      UV_PYTHON_INSTALL_DIR: this.paths.uvPythonDir,
      FORCE_COLOR: "1",
    };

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

  async exportModels(
    targets: ExportTarget[],
    callbacks: {
      onItemPatch: (key: string, patch: Partial<ModelTensorRtState>) => void;
    },
  ): Promise<{ completed: number; cancelled: boolean; errors: string[] }> {
    if (this.envState.exporting || this.envState.installingRuntime) {
      throw new Error("A TensorRT operation is already in progress.");
    }

    if (targets.length === 0) {
      return { completed: 0, cancelled: false, errors: [] };
    }

    const env = await this.probeEnvironment(!this.envState.probed);
    if (!env.cudaAvailable) {
      throw new Error("No NVIDIA CUDA GPU detected. TensorRT export requires an NVIDIA GPU.");
    }
    if (!env.tensorrtInstalled) {
      throw new Error("TensorRT runtime is not installed yet. Click 'Install TensorRT' first.");
    }

    const pythonExe = this.resolveActivePythonPath();
    if (!pythonExe) {
      throw new Error("Active Python environment not found.");
    }

    const fp16 = this.envState.fp16;
    const precisionLabel = fp16 ? "FP16" : "FP32";

    this.cancelled = false;
    this.setEnvState({ ...this.envState, exporting: true, errorMessage: null });

    for (const target of targets) {
      callbacks.onItemPatch(target.key, {
        status: "queued",
        errorMessage: null,
      });
    }

    this.log(
      `\r\n\x1b[36m==> Exporting ${targets.length} model(s) to TensorRT (${precisionLabel})...\x1b[0m\r\n`,
    );

    const errors: string[] = [];
    let completed = 0;

    try {
      for (let index = 0; index < targets.length; index++) {
        if (this.cancelled) {
          break;
        }

        const target = targets[index];
        const outputFile = buildExpectedEngineFileName(target.onnxFile, target.batchSize, fp16);
        const outputPath = path.join(path.dirname(target.onnxPath), outputFile);
        this.activePartPath = `${outputPath}.part`;

        const overallPercent = Math.round((index / targets.length) * 100);
        callbacks.onItemPatch(target.key, {
          status: "exporting",
          errorMessage: null,
        });
        this.onProgress({
          target: "tensorrt",
          stage: "exporting",
          percent: overallPercent,
          message: `Exporting ${target.label} (${index + 1}/${targets.length}) — ${precisionLabel}, batch ${target.batchSize}...`,
        });
        this.log(
          `\r\n\x1b[36m  -> [${index + 1}/${targets.length}] Exporting ${target.onnxFile} -> ${outputFile} (batch=${target.batchSize}, ${precisionLabel})...\x1b[0m\r\n`,
        );

        const args = [
          "-m",
          "sportsai_app.inference.tensorrt_export",
          "--model",
          target.onnxPath,
          "--batch-size",
          String(target.batchSize),
          "--output",
          outputPath,
          "--json-result",
        ];
        if (fp16) {
          args.push("--fp16");
        }

        try {
          const capturedStdout = await this.spawnAndStream(pythonExe, args, {
            env: {
              ...process.env,
              PYTHONUTF8: "1",
              FORCE_COLOR: "1",
            },
          });

          if (this.cancelled) {
            break;
          }

          let trtVersion = this.envState.tensorrtVersion;
          let finalSize = 0;

          const resultLine = capturedStdout
            .split(/\r?\n/)
            .find((line) => line.startsWith("TENSORRT_EXPORT_RESULT="));
          if (resultLine) {
            try {
              const payload = JSON.parse(resultLine.slice("TENSORRT_EXPORT_RESULT=".length)) as {
                size?: number;
                tensorrt_version?: string | null;
              };
              if (typeof payload.size === "number") finalSize = payload.size;
              if (typeof payload.tensorrt_version === "string") trtVersion = payload.tensorrt_version;
            } catch {
              // Fall back to fs.stat below
            }
          }

          if (finalSize === 0 && fs.existsSync(outputPath)) {
            finalSize = fs.statSync(outputPath).size;
          }

          // Remove any older differently-named engine files for this model so only the newly built one remains
          const modelsDir = path.dirname(target.onnxPath);
          const stem = path.parse(target.onnxFile).name;
          for (const entry of fs.readdirSync(modelsDir)) {
            if (entry.endsWith(".engine") && entry.startsWith(`${stem}_`) && entry !== outputFile) {
              const oldPath = path.join(modelsDir, entry);
              const oldMeta = readEngineMeta(oldPath);
              if (!oldMeta || oldMeta.modelKey === target.key) {
                fs.rmSync(oldPath, { force: true });
                fs.rmSync(getEngineMetaPath(oldPath), { force: true });
              }
            }
          }

          writeEngineMeta(outputPath, {
            modelKey: target.key,
            engineFile: outputFile,
            sourceOnnxFile: target.onnxFile,
            sourceOnnxSha256: target.onnxSha256.toLowerCase(),
            batchSize: target.batchSize,
            optBatchSize: target.batchSize,
            fp16,
            tensorrtVersion: trtVersion,
            gpuName: this.envState.gpuName,
            exportedAt: new Date().toISOString(),
          });

          completed++;
          callbacks.onItemPatch(target.key, {
            status: "ready",
            engineFile: outputFile,
            enginePath: outputPath,
            engineSize: finalSize,
            builtBatchSize: target.batchSize,
            fp16,
            staleReason: null,
            errorMessage: null,
          });
          this.log(`\x1b[32m  v Exported ${outputPath}\x1b[0m\r\n`);
        } catch (err) {
          if (this.cancelled) {
            break;
          }
          const msg = err instanceof Error ? err.message : String(err);
          errors.push(`${target.label}: ${msg}`);
          callbacks.onItemPatch(target.key, {
            status: "error",
            errorMessage: msg,
          });
          this.log(`\x1b[31m  x ${target.onnxFile}: ${msg}\x1b[0m\r\n`);
        } finally {
          this.activePartPath = null;
        }
      }
    } finally {
      this.activeChild = null;
      this.activePartPath = null;
      this.setEnvState({
        ...this.envState,
        exporting: false,
        errorMessage: errors.length > 0 ? errors.join("\n") : null,
      });
    }

    if (this.cancelled) {
      this.log("\r\n\x1b[33m==> TensorRT export cancelled.\x1b[0m\r\n");
      this.onProgress(null);
      return { completed, cancelled: true, errors };
    }

    if (errors.length > 0) {
      const combined = `TensorRT export finished with errors:\n${errors.map((e) => `  - ${e}`).join("\n")}`;
      this.onProgress({
        target: "tensorrt",
        stage: "error",
        percent: null,
        message: combined,
      });
      return { completed, cancelled: false, errors };
    }

    this.onProgress({
      target: "tensorrt",
      stage: "ready",
      percent: 100,
      message: `Exported ${completed} TensorRT engine(s).`,
    });
    this.log(`\x1b[32m==> Exported ${completed} TensorRT engine(s) successfully.\x1b[0m\r\n`);
    return { completed, cancelled: false, errors: [] };
  }

  async cancelExport(): Promise<void> {
    if (!this.envState.exporting && !this.activeChild) {
      return;
    }

    this.cancelled = true;
    const child = this.activeChild;
    const partPath = this.activePartPath;

    if (child && child.pid) {
      if (process.platform === "win32") {
        await killProcessTreeWindows(child.pid);
      } else {
        child.kill("SIGTERM");
      }
    }

    if (partPath && fs.existsSync(partPath)) {
      fs.rmSync(partPath, { force: true });
    }
  }

  private spawnAndStream(
    command: string,
    args: string[],
    options: { env?: NodeJS.ProcessEnv; cwd?: string },
  ): Promise<string> {
    return new Promise((resolve, reject) => {
      const child = spawn(command, args, {
        env: options.env,
        cwd: options.cwd,
        windowsHide: true,
      });

      this.activeChild = child;
      let stdoutText = "";

      child.stdout.on("data", (data: Buffer) => {
        const text = data.toString("utf-8");
        stdoutText += text;
        const visible = text
          .split(/\r?\n/)
          .filter((line) => !line.startsWith("TENSORRT_EXPORT_RESULT="))
          .join("\r\n");
        if (visible) {
          this.log(visible);
        }
      });

      child.stderr.on("data", (data: Buffer) => {
        this.log(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.on("error", (err) => {
        if (this.activeChild === child) {
          this.activeChild = null;
        }
        reject(new Error(`Failed to execute '${command}': ${err.message}`));
      });

      child.on("close", (code) => {
        if (this.activeChild === child) {
          this.activeChild = null;
        }
        if (code === 0) {
          resolve(stdoutText);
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
