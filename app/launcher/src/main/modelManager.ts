import crypto from "node:crypto";
import { once } from "node:events";
import fs from "node:fs";
import path from "node:path";
import type { ModelItemState, ModelsState, UpdateProgress } from "@shared/ipc";
import { getAppReleaseDir, isAppVersionInstalled, readCurrentAppPointer } from "./appUpdater";
import { MODEL_ENV_VARS, resolveModelConfigFromEnv, type ModelKey } from "./envConfig";
import { fetchReleaseByTag, type GitHubRelease } from "./githubReleases";
import { getDevWorkspaceRoot, type LauncherPaths } from "./paths";

const PROGRESS_THROTTLE_MS = 100;

const MODEL_LABELS: Record<string, string> = {
  sceneClass: "Scene Classification",
  eventClass: "Event Classification",
  personDetection: "Person Detection",
  personTrack: "Person Tracking (ReID)",
  personClass: "Person Classification",
  jerseyNumRegionDetection: "Jersey Number Detection",
  jerseyNumClass: "Jersey Number Classification",
};

interface ManifestModelEntry {
  file: string;
  size: number;
  sha256: string;
  thresholds?: Record<string, number | number[]>;
}

interface ModelsManifest {
  version: string;
  tag: string;
  repository: string;
  base_url?: string;
  models: Record<string, ManifestModelEntry>;
}

export function createInitialModelsState(): ModelsState {
  return {
    manifestVersion: null,
    manifestTag: null,
    modelsDir: null,
    checking: false,
    downloading: false,
    models: [],
    errorMessage: null,
  };
}

async function computeFileSha256(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash("sha256");
    const stream = fs.createReadStream(filePath, { highWaterMark: 4 * 1024 * 1024 });
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("end", () => resolve(hash.digest("hex")));
    stream.on("error", reject);
  });
}

async function isModelFileValid(filePath: string, expectedSize: number, expectedSha256: string): Promise<"valid" | "missing" | "invalid"> {
  let stat: fs.Stats;
  try {
    stat = await fs.promises.stat(filePath);
  } catch {
    return "missing";
  }

  if (!stat.isFile() || stat.size !== expectedSize) {
    return "invalid";
  }

  const actualSha = await computeFileSha256(filePath);
  return actualSha.toLowerCase() === expectedSha256.toLowerCase() ? "valid" : "invalid";
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && (err.name === "AbortError" || err.message === "Download cancelled");
}

interface VerifiedFileCacheEntry {
  resolvedPath: string;
  size: number;
  mtimeMs: number;
  sha256: string;
}

export class ModelManager {
  private state: ModelsState = createInitialModelsState();
  private activeAbortController: AbortController | null = null;
  private ensurePromise: Promise<boolean> | null = null;
  private verifiedCache = new Map<string, VerifiedFileCacheEntry>();

  constructor(
    private readonly paths: LauncherPaths,
    private readonly devBackendMode: boolean,
    private readonly getActiveEnvFile: () => string,
    private readonly onStateChange: (modelsState: ModelsState) => void,
    private readonly onProgress: (progress: UpdateProgress | null) => void,
    private readonly onTerminalOutput: (chunk: string) => void,
  ) {}

  getState(): ModelsState {
    return this.state;
  }

  isBusy(): boolean {
    return this.state.checking || this.state.downloading;
  }

  areAllModelsReady(): boolean {
    return (
      this.state.models.length > 0 &&
      this.state.models.every((m) => m.status === "valid" || m.status === "custom-ok")
    );
  }

  getResolvedModelsDir(): string {
    if (this.state.modelsDir) {
      return this.state.modelsDir;
    }
    const { modelsDir } = this.resolveEnvConfig();
    return modelsDir;
  }

  getResolvedModelEnv(): Record<string, string> {
    const env: Record<string, string> = {};
    for (const model of this.state.models) {
      const envVarName = MODEL_ENV_VARS[model.key as ModelKey];
      if (envVarName && model.resolvedPath) {
        env[envVarName] = model.resolvedPath;
      }
    }
    return env;
  }

  async inspectModels(options?: { force?: boolean }): Promise<ModelsState> {
    if (this.state.downloading) {
      return this.state;
    }

    const force = options?.force ?? false;
    if (force) {
      this.verifiedCache.clear();
    }

    const loaded = this.loadManifest();
    if (!loaded) {
      this.verifiedCache.clear();
      this.setState({
        ...createInitialModelsState(),
        modelsDir: this.resolveEnvConfig().modelsDir,
      });
      return this.state;
    }

    const { manifest } = loaded;
    const { modelsDir, modelOverrides } = this.resolveEnvConfig();

    const pendingToHash: Array<{
      index: number;
      item: ModelItemState;
      entry: ManifestModelEntry;
      stat: fs.Stats;
    }> = [];

    const resolvedItems: ModelItemState[] = [];

    for (const [key, entry] of Object.entries(manifest.models)) {
      const overridePath = modelOverrides[key as ModelKey];
      const resolvedPath = overridePath ?? path.join(modelsDir, entry.file);
      const fileName = path.basename(resolvedPath);
      const isCustom = fileName !== entry.file;

      const baseItem: ModelItemState = {
        key,
        label: MODEL_LABELS[key] ?? key,
        fileName,
        resolvedPath,
        expectedSize: isCustom ? null : entry.size,
        downloadedBytes: null,
        percent: null,
        isCustom,
        status: "verifying",
        errorMessage: null,
      };

      if (isCustom) {
        this.verifiedCache.delete(key);
        let exists = false;
        try {
          exists = (await fs.promises.stat(resolvedPath)).isFile();
        } catch {
          exists = false;
        }
        resolvedItems.push({
          ...baseItem,
          status: exists ? "custom-ok" : "custom-missing",
          errorMessage: exists ? null : `Custom model not found: ${resolvedPath}`,
        });
        continue;
      }

      let stat: fs.Stats | null = null;
      try {
        stat = await fs.promises.stat(resolvedPath);
      } catch {
        stat = null;
      }

      if (!stat || !stat.isFile()) {
        this.verifiedCache.delete(key);
        resolvedItems.push({
          ...baseItem,
          status: "missing",
        });
        continue;
      }

      if (stat.size !== entry.size) {
        this.verifiedCache.delete(key);
        resolvedItems.push({
          ...baseItem,
          status: "invalid",
          errorMessage: "Existing file size or SHA-256 checksum does not match manifest.",
        });
        continue;
      }

      const cached = this.verifiedCache.get(key);
      if (
        !force &&
        cached &&
        cached.resolvedPath === resolvedPath &&
        cached.size === stat.size &&
        cached.mtimeMs === stat.mtimeMs &&
        cached.sha256 === entry.sha256.toLowerCase()
      ) {
        resolvedItems.push({
          ...baseItem,
          status: "valid",
        });
        continue;
      }

      const index = resolvedItems.length;
      resolvedItems.push(baseItem);
      pendingToHash.push({ index, item: baseItem, entry, stat });
    }

    if (pendingToHash.length > 0) {
      this.setState({
        manifestVersion: manifest.version,
        manifestTag: manifest.tag,
        modelsDir,
        checking: true,
        downloading: false,
        models: resolvedItems,
        errorMessage: null,
      });

      for (const { index, item, entry, stat } of pendingToHash) {
        const validity = await isModelFileValid(item.resolvedPath, entry.size, entry.sha256);
        if (validity === "valid") {
          this.verifiedCache.set(item.key, {
            resolvedPath: item.resolvedPath,
            size: stat.size,
            mtimeMs: stat.mtimeMs,
            sha256: entry.sha256.toLowerCase(),
          });
        } else {
          this.verifiedCache.delete(item.key);
        }

        resolvedItems[index] = {
          ...item,
          status: validity,
          errorMessage:
            validity === "invalid" ? "Existing file size or SHA-256 checksum does not match manifest." : null,
        };
      }
    }

    const customMissing = resolvedItems.filter((m) => m.status === "custom-missing");
    const errorMessage =
      customMissing.length > 0
        ? customMissing.map((m) => m.errorMessage).filter(Boolean).join("; ")
        : null;

    this.setState({
      manifestVersion: manifest.version,
      manifestTag: manifest.tag,
      modelsDir,
      checking: false,
      downloading: false,
      models: resolvedItems,
      errorMessage,
    });

    return this.state;
  }

  async ensureModels(modelKeys?: string[]): Promise<boolean> {
    if (this.ensurePromise) {
      return this.ensurePromise;
    }

    const run = this.runEnsureModels(modelKeys);
    this.ensurePromise = run;
    try {
      return await run;
    } finally {
      this.ensurePromise = null;
    }
  }

  async cancelDownload(): Promise<void> {
    if (this.activeAbortController) {
      this.activeAbortController.abort(new Error("Download cancelled"));
    }
  }

  private async runEnsureModels(modelKeys?: string[]): Promise<boolean> {
    const inspected = await this.inspectModels();
    const loaded = this.loadManifest();
    if (!loaded) {
      throw new Error("Model manifest (sportsai_model/models.json) not found in the active Python environment.");
    }

    const { manifest } = loaded;
    const requestedSet = modelKeys && modelKeys.length > 0 ? new Set(modelKeys) : null;

    const targetModels = inspected.models.filter((m) => (requestedSet ? requestedSet.has(m.key) : true));

    const customMissing = targetModels.filter((m) => m.status === "custom-missing");
    if (customMissing.length > 0) {
      const msg = customMissing.map((m) => m.errorMessage ?? `Custom model not found: ${m.resolvedPath}`).join("\n");
      this.setState({
        ...this.state,
        errorMessage: msg,
      });
      throw new Error(`Model setup failed:\n${msg}`);
    }

    const toDownload = targetModels.filter(
      (m) => !m.isCustom && (m.status === "missing" || m.status === "invalid" || m.status === "error"),
    );

    if (toDownload.length === 0) {
      return true;
    }

    const abortController = new AbortController();
    this.activeAbortController = abortController;

    this.setState({
      ...this.state,
      downloading: true,
      errorMessage: null,
    });

    const totalBytes = toDownload.reduce((sum, m) => sum + (m.expectedSize ?? 0), 0);
    let completedBytes = 0;

    this.onProgress({
      target: "models",
      stage: "checking",
      percent: 0,
      message: `Fetching release ${manifest.tag} from GitHub...`,
    });
    this.log(`\r\n\x1b[36m==> Checking models (${manifest.tag}): ${toDownload.length} file(s) to download\x1b[0m\r\n`);

    let release: GitHubRelease;
    try {
      release = await fetchReleaseByTag(manifest.tag, manifest.repository, abortController.signal);
    } catch (err) {
      this.activeAbortController = null;
      if (isAbortError(err)) {
        this.handleCancelled();
        return false;
      }
      const message = `Failed to fetch model release '${manifest.tag}': ${err instanceof Error ? err.message : String(err)}`;
      this.handleFatalError(message);
      throw new Error(message);
    }

    const errors: string[] = [];

    for (let index = 0; index < toDownload.length; index++) {
      const item = toDownload[index];
      const entry = manifest.models[item.key];
      const asset = release.assets.find((a) => a.name === entry.file);

      if (!asset) {
        const msg = `Asset '${entry.file}' not found in release '${release.tag_name}'`;
        errors.push(msg);
        this.patchModelItem(item.key, { status: "error", errorMessage: msg, percent: null, downloadedBytes: null });
        this.log(`\x1b[31m  x ${entry.file}: ${msg}\x1b[0m\r\n`);
        continue;
      }

      this.patchModelItem(item.key, {
        status: "downloading",
        downloadedBytes: 0,
        percent: 0,
        errorMessage: null,
      });
      this.log(`\x1b[36m  -> Downloading ${entry.file} (${index + 1}/${toDownload.length})...\x1b[0m\r\n`);

      try {
        await this.downloadAndVerifyModel(
          asset.browser_download_url,
          item.resolvedPath,
          entry,
          abortController.signal,
          (received) => {
            const itemPercent = entry.size > 0 ? Math.min(100, Math.round((received / entry.size) * 100)) : 0;
            const overallPercent =
              totalBytes > 0 ? Math.min(100, Math.round(((completedBytes + received) / totalBytes) * 100)) : itemPercent;

            this.patchModelItem(item.key, {
              status: "downloading",
              downloadedBytes: received,
              percent: itemPercent,
            });
            this.onProgress({
              target: "models",
              stage: "downloading",
              percent: overallPercent,
              message: `Downloading ${entry.file} (${index + 1}/${toDownload.length}) — ${itemPercent}%`,
            });
          },
          () => {
            this.patchModelItem(item.key, { status: "verifying", percent: 100 });
            const overallPercent =
              totalBytes > 0 ? Math.min(100, Math.round(((completedBytes + entry.size) / totalBytes) * 100)) : 100;
            this.onProgress({
              target: "models",
              stage: "verifying",
              percent: overallPercent,
              message: `Verifying ${entry.file} (${index + 1}/${toDownload.length})...`,
            });
          },
        );

        completedBytes += entry.size;
        try {
          const stat = await fs.promises.stat(item.resolvedPath);
          this.verifiedCache.set(item.key, {
            resolvedPath: item.resolvedPath,
            size: stat.size,
            mtimeMs: stat.mtimeMs,
            sha256: entry.sha256.toLowerCase(),
          });
        } catch {
          // Ignore stat error; next inspect will re-verify
        }
        this.patchModelItem(item.key, {
          status: "valid",
          downloadedBytes: entry.size,
          percent: 100,
          errorMessage: null,
        });
        this.log(`\x1b[32m  v Downloaded ${item.resolvedPath}\x1b[0m\r\n`);
      } catch (err) {
        if (isAbortError(err)) {
          this.activeAbortController = null;
          this.handleCancelled();
          return false;
        }
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`Downloading ${entry.file} failed: ${msg}`);
        this.patchModelItem(item.key, {
          status: "error",
          errorMessage: msg,
          percent: null,
          downloadedBytes: null,
        });
        this.log(`\x1b[31m  x ${entry.file}: ${msg}\x1b[0m\r\n`);
      }
    }

    this.activeAbortController = null;

    if (errors.length > 0) {
      const combined = `Model setup failed:\n${errors.map((e) => `  - ${e}`).join("\n")}`;
      this.handleFatalError(combined);
      throw new Error(combined);
    }

    this.setState({
      ...this.state,
      downloading: false,
      errorMessage: null,
    });
    this.onProgress({
      target: "models",
      stage: "ready",
      percent: 100,
      message: "All models are ready.",
    });
    this.log("\x1b[32m==> All models verified and ready.\x1b[0m\r\n");
    return true;
  }

  private async downloadAndVerifyModel(
    url: string,
    targetPath: string,
    expected: ManifestModelEntry,
    signal: AbortSignal,
    onBytes: (received: number) => void,
    onVerifying: () => void,
  ): Promise<void> {
    await fs.promises.mkdir(path.dirname(targetPath), { recursive: true });
    const partPath = `${targetPath}.part`;

    const response = await fetch(url, {
      headers: {
        Accept: "application/octet-stream",
        "User-Agent": "SportsAIStudio-Launcher",
      },
      signal,
    });

    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status} while downloading ${expected.file}`);
    }

    const hash = crypto.createHash("sha256");
    const writer = fs.createWriteStream(partPath);
    let received = 0;
    let lastEmit = 0;

    try {
      const reader = response.body.getReader();
      while (true) {
        if (signal.aborted) {
          await reader.cancel();
          throw new Error("Download cancelled");
        }

        const { done, value } = await reader.read();
        if (done) break;

        const chunk = Buffer.from(value);
        hash.update(chunk);
        received += chunk.length;

        if (!writer.write(chunk)) {
          await once(writer, "drain");
        }

        const now = Date.now();
        if (now - lastEmit >= PROGRESS_THROTTLE_MS || received >= expected.size) {
          lastEmit = now;
          onBytes(received);
        }
      }

      await new Promise<void>((resolve, reject) => {
        writer.once("error", reject);
        writer.end(() => resolve());
      });

      onVerifying();

      if (received !== expected.size) {
        throw new Error(`size mismatch: expected ${expected.size} bytes, got ${received}`);
      }

      const actualSha = hash.digest("hex");
      if (actualSha.toLowerCase() !== expected.sha256.toLowerCase()) {
        throw new Error(`sha256 mismatch: expected ${expected.sha256}, got ${actualSha}`);
      }

      try {
        await fs.promises.rename(partPath, targetPath);
      } catch {
        await fs.promises.rm(targetPath, { force: true });
        await fs.promises.rename(partPath, targetPath);
      }
    } catch (err) {
      writer.destroy();
      await fs.promises.rm(partPath, { force: true }).catch(() => {});
      throw err;
    }
  }

  private resolveManifestPath(): string | null {
    if (this.devBackendMode) {
      const candidate = path.join(
        getDevWorkspaceRoot(),
        ".venv",
        "Lib",
        "site-packages",
        "sportsai_model",
        "models.json",
      );
      return fs.existsSync(candidate) ? candidate : null;
    }

    const pointer = readCurrentAppPointer(this.paths);
    if (!pointer.version || !isAppVersionInstalled(this.paths, pointer.version)) {
      return null;
    }

    const candidate = path.join(
      getAppReleaseDir(this.paths, pointer.version),
      ".venv",
      "Lib",
      "site-packages",
      "sportsai_model",
      "models.json",
    );
    return fs.existsSync(candidate) ? candidate : null;
  }

  private loadManifest(): { manifestPath: string; manifest: ModelsManifest } | null {
    const manifestPath = this.resolveManifestPath();
    if (!manifestPath) {
      return null;
    }
    const parsed = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as ModelsManifest;
    return { manifestPath, manifest: parsed };
  }

  private resolveEnvConfig() {
    const envFilePath = this.getActiveEnvFile();
    if (this.devBackendMode) {
      const backendDir = path.join(getDevWorkspaceRoot(), "app", "backend");
      return resolveModelConfigFromEnv(envFilePath, path.join(backendDir, "models"), backendDir);
    }
    return resolveModelConfigFromEnv(envFilePath, this.paths.modelsDir, this.paths.dataDir);
  }

  private handleCancelled(): void {
    this.log("\x1b[33m==> Model download cancelled.\x1b[0m\r\n");
    this.setState({
      ...this.state,
      downloading: false,
    });
    this.onProgress(null);
    void this.inspectModels();
  }

  private handleFatalError(message: string): void {
    this.setState({
      ...this.state,
      downloading: false,
      errorMessage: message,
    });
    this.onProgress({
      target: "models",
      stage: "error",
      percent: null,
      message,
    });
  }

  private patchModelItem(key: string, patch: Partial<ModelItemState>): void {
    const nextModels = this.state.models.map((item) => (item.key === key ? { ...item, ...patch } : item));
    this.setState({
      ...this.state,
      models: nextModels,
    });
  }

  private setState(next: ModelsState): void {
    this.state = next;
    this.onStateChange(next);
  }

  private log(text: string): void {
    this.onTerminalOutput(text);
  }
}
