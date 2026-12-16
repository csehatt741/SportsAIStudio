import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import type { AppUpdateInfo, UpdateProgress } from "@shared/ipc";
import { fetchLatestReleaseByPrefix, type GitHubRelease, type TaggedRelease } from "./githubReleases";
import { readLauncherSettings } from "./launcherSettings";
import { resolveUvExecutable, type LauncherPaths } from "./paths";
import { compareSemVer, isNewerVersion } from "./semver";
import { buildUvEnv } from "./uvCache";

export interface AppManifestAsset {
  file: string;
  size: number;
  sha256: string;
}

export interface AppManifest {
  schema_version: number;
  version: string;
  python_version: string;
  min_launcher_version: string;
  wheel: AppManifestAsset;
  requirements: AppManifestAsset;
  tensorrt_requirements?: AppManifestAsset;
}

export interface CurrentAppPointer {
  version: string | null;
  previous: string | null;
}

export function readCurrentAppPointer(paths: LauncherPaths): CurrentAppPointer {
  if (!fs.existsSync(paths.appCurrentFile)) {
    return { version: null, previous: null };
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(paths.appCurrentFile, "utf-8")) as Partial<CurrentAppPointer>;
    return {
      version: typeof parsed.version === "string" ? parsed.version : null,
      previous: typeof parsed.previous === "string" ? parsed.previous : null,
    };
  } catch {
    return { version: null, previous: null };
  }
}

export function writeCurrentAppPointer(paths: LauncherPaths, pointer: CurrentAppPointer): void {
  const tmpFile = `${paths.appCurrentFile}.tmp`;
  fs.writeFileSync(tmpFile, `${JSON.stringify(pointer, null, 2)}\n`, "utf-8");
  fs.renameSync(tmpFile, paths.appCurrentFile);
}

export function getAppReleaseDir(paths: LauncherPaths, version: string): string {
  return path.join(paths.appReleasesDir, `app-v${version}`);
}

export function getAppExecutablePath(paths: LauncherPaths, version: string): string {
  return path.join(getAppReleaseDir(paths, version), ".venv", "Scripts", "sportsai-app.exe");
}

export function getAppPythonPath(paths: LauncherPaths, version: string): string {
  return path.join(getAppReleaseDir(paths, version), ".venv", "Scripts", "python.exe");
}

export function getTensorRtRequirementsPath(paths: LauncherPaths, version: string): string {
  return path.join(getAppReleaseDir(paths, version), "requirements-tensorrt.txt");
}

export function isAppVersionInstalled(paths: LauncherPaths, version: string | null): boolean {
  if (!version) return false;
  return fs.existsSync(getAppExecutablePath(paths, version));
}

export class AppUpdater {
  private latestRelease: TaggedRelease | null = null;

  constructor(
    private readonly paths: LauncherPaths,
    private readonly launcherVersion: string,
    private readonly onTerminalOutput: (chunk: string) => void,
    private readonly onProgress: (progress: UpdateProgress | null) => void,
  ) {}

  async checkForUpdate(): Promise<AppUpdateInfo | null> {
    const latest = await fetchLatestReleaseByPrefix("app-v");
    this.latestRelease = latest;
    if (!latest) return null;

    const current = readCurrentAppPointer(this.paths);
    const installedVersion = isAppVersionInstalled(this.paths, current.version) ? current.version : null;

    if (!isNewerVersion(latest.version, installedVersion)) {
      return null;
    }

    return {
      version: latest.version,
      tag: latest.tag,
      releaseUrl: latest.release.html_url,
      publishedAt: latest.release.published_at,
      notes: latest.release.body ?? "",
    };
  }

  async installLatest(): Promise<string> {
    const tagged = this.latestRelease ?? (await fetchLatestReleaseByPrefix("app-v"));
    if (!tagged) {
      throw new Error("No app-v* release found on GitHub.");
    }

    const release = tagged.release;
    this.log(`\r\n\x1b[36m==> Installing SportsAI Studio App ${tagged.tag}\x1b[0m\r\n`);

    const manifestAsset = this.findAsset(release, "app-manifest.json");
    this.onProgress({
      target: "app",
      stage: "downloading",
      percent: 0,
      message: `Downloading app-manifest.json for ${tagged.tag}...`,
    });

    const manifestResp = await fetch(manifestAsset.browser_download_url, {
      headers: { "User-Agent": "SportsAIStudio-Launcher" },
    });
    if (!manifestResp.ok) {
      throw new Error(`Failed to download app-manifest.json (HTTP ${manifestResp.status})`);
    }
    const manifest = (await manifestResp.json()) as AppManifest;

    if (manifest.version !== tagged.version) {
      throw new Error(`Manifest version '${manifest.version}' does not match release tag '${tagged.tag}'`);
    }
    if (manifest.min_launcher_version && compareSemVer(this.launcherVersion, manifest.min_launcher_version) < 0) {
      throw new Error(
        `App v${manifest.version} requires Launcher v${manifest.min_launcher_version} or newer (current: v${this.launcherVersion}). Please update the launcher first.`,
      );
    }

    const wheelAsset = this.findAsset(release, manifest.wheel.file);
    const reqAsset = this.findAsset(release, manifest.requirements.file);
    const trtReqAsset = manifest.tensorrt_requirements
      ? this.findAsset(release, manifest.tensorrt_requirements.file)
      : null;

    const stagingDir = path.join(this.paths.appStagingDir, tagged.tag);
    fs.rmSync(stagingDir, { recursive: true, force: true });
    fs.mkdirSync(stagingDir, { recursive: true });

    const stagedWheel = path.join(stagingDir, manifest.wheel.file);
    const stagedReqs = path.join(stagingDir, manifest.requirements.file);
    const stagedTrtReqs = manifest.tensorrt_requirements
      ? path.join(stagingDir, manifest.tensorrt_requirements.file)
      : null;
    const stagedManifest = path.join(stagingDir, "app-manifest.json");
    fs.writeFileSync(stagedManifest, `${JSON.stringify(manifest, null, 2)}\n`, "utf-8");

    try {
      await this.downloadAndVerify(wheelAsset.browser_download_url, stagedWheel, manifest.wheel, 5, 25);
      await this.downloadAndVerify(reqAsset.browser_download_url, stagedReqs, manifest.requirements, 25, 33);
      if (trtReqAsset && stagedTrtReqs && manifest.tensorrt_requirements) {
        await this.downloadAndVerify(
          trtReqAsset.browser_download_url,
          stagedTrtReqs,
          manifest.tensorrt_requirements,
          33,
          35,
        );
      }

      const releaseDir = getAppReleaseDir(this.paths, manifest.version);
      const venvDir = path.join(releaseDir, ".venv");
      const venvPython = path.join(venvDir, "Scripts", "python.exe");

      fs.rmSync(releaseDir, { recursive: true, force: true });
      fs.mkdirSync(releaseDir, { recursive: true });

      const uvExe = resolveUvExecutable();
      const settings = readLauncherSettings(this.paths);
      const uvEnv = buildUvEnv(this.paths, {
        devBackendMode: false,
        useGlobalUvCache: settings.useGlobalUvCache,
      });

      this.onProgress({
        target: "app",
        stage: "installing",
        percent: 40,
        message: `Creating Python ${manifest.python_version} environment...`,
      });
      this.log(`\x1b[36m==> Provisioning Python ${manifest.python_version} virtualenv...\x1b[0m\r\n`);
      await this.runUv(uvExe, ["venv", venvDir, "--python", manifest.python_version], uvEnv);

      this.onProgress({
        target: "app",
        stage: "installing",
        percent: 55,
        message: "Installing runtime dependencies (cached wheels reused)...",
      });
      this.log("\x1b[36m==> Installing dependencies with uv...\x1b[0m\r\n");
      await this.runUv(
        uvExe,
        ["pip", "install", "--python", venvPython, "--index-strategy", "unsafe-best-match", "-r", stagedReqs],
        uvEnv,
      );

      this.onProgress({
        target: "app",
        stage: "installing",
        percent: 90,
        message: `Installing ${manifest.wheel.file}...`,
      });
      this.log(`\x1b[36m==> Installing ${manifest.wheel.file}...\x1b[0m\r\n`);
      await this.runUv(uvExe, ["pip", "install", "--python", venvPython, "--no-deps", stagedWheel], uvEnv);

      fs.copyFileSync(stagedManifest, path.join(releaseDir, "app-manifest.json"));
      if (stagedTrtReqs && fs.existsSync(stagedTrtReqs)) {
        const installedTrtReqs = getTensorRtRequirementsPath(this.paths, manifest.version);
        fs.copyFileSync(stagedTrtReqs, installedTrtReqs);

        if (readLauncherSettings(this.paths).tensorRtRuntimeEnabled) {
          this.onProgress({
            target: "app",
            stage: "installing",
            percent: 94,
            message: "Installing TensorRT runtime (cached wheels reused)...",
          });
          this.log("\x1b[36m==> Installing TensorRT runtime with uv...\x1b[0m\r\n");
          await this.runUv(
            uvExe,
            ["pip", "install", "--python", venvPython, "--index-strategy", "unsafe-best-match", "-r", installedTrtReqs],
            uvEnv,
          );
        }
      }

      if (!isAppVersionInstalled(this.paths, manifest.version)) {
        throw new Error(`Expected entrypoint not found after install: ${getAppExecutablePath(this.paths, manifest.version)}`);
      }

      const previousPointer = readCurrentAppPointer(this.paths);
      const nextPointer: CurrentAppPointer = {
        version: manifest.version,
        previous:
          previousPointer.version && previousPointer.version !== manifest.version
            ? previousPointer.version
            : previousPointer.previous,
      };
      writeCurrentAppPointer(this.paths, nextPointer);
      this.pruneOldReleases(nextPointer);

      this.onProgress({
        target: "app",
        stage: "ready",
        percent: 100,
        message: `Installed SportsAI Studio App v${manifest.version}`,
      });
      this.log(`\x1b[32m==> SportsAI Studio App v${manifest.version} installed successfully.\x1b[0m\r\n`);

      return manifest.version;
    } finally {
      fs.rmSync(stagingDir, { recursive: true, force: true });
    }
  }

  rollback(): string {
    const pointer = readCurrentAppPointer(this.paths);
    if (!pointer.previous || !isAppVersionInstalled(this.paths, pointer.previous)) {
      throw new Error("No previous installed app version is available to roll back to.");
    }

    const rolledBack = pointer.previous;
    writeCurrentAppPointer(this.paths, {
      version: rolledBack,
      previous: pointer.version,
    });
    this.log(`\r\n\x1b[33m==> Rolled back app to v${rolledBack}.\x1b[0m\r\n`);
    return rolledBack;
  }

  private findAsset(release: GitHubRelease, name: string) {
    const asset = release.assets.find((a) => a.name === name);
    if (!asset) {
      throw new Error(`Asset '${name}' not found in release '${release.tag_name}'`);
    }
    return asset;
  }

  private async downloadAndVerify(
    url: string,
    targetPath: string,
    expected: AppManifestAsset,
    startPercent: number,
    endPercent: number,
  ): Promise<void> {
    this.log(`Downloading ${expected.file}...\r\n`);
    const partPath = `${targetPath}.part`;
    const response = await fetch(url, {
      headers: { "User-Agent": "SportsAIStudio-Launcher" },
    });
    if (!response.ok || !response.body) {
      throw new Error(`Failed to download ${expected.file} (HTTP ${response.status})`);
    }

    const hash = crypto.createHash("sha256");
    const writer = fs.createWriteStream(partPath);
    let received = 0;

    try {
      const reader = response.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = Buffer.from(value);
        writer.write(chunk);
        hash.update(chunk);
        received += chunk.length;

        const ratio = expected.size > 0 ? Math.min(1, received / expected.size) : 0;
        const percent = Math.round(startPercent + ratio * (endPercent - startPercent));
        this.onProgress({
          target: "app",
          stage: "downloading",
          percent,
          message: `Downloading ${expected.file} (${Math.round(ratio * 100)}%)...`,
        });
      }

      await new Promise<void>((resolve, reject) => {
        writer.end(() => resolve());
        writer.on("error", reject);
      });

      this.onProgress({
        target: "app",
        stage: "verifying",
        percent: endPercent,
        message: `Verifying ${expected.file}...`,
      });

      if (received !== expected.size) {
        throw new Error(`Size mismatch for ${expected.file}: expected ${expected.size}, got ${received}`);
      }
      const actualSha = hash.digest("hex");
      if (actualSha !== expected.sha256.toLowerCase()) {
        throw new Error(`SHA-256 mismatch for ${expected.file}: expected ${expected.sha256}, got ${actualSha}`);
      }

      fs.renameSync(partPath, targetPath);
    } catch (err) {
      writer.destroy();
      fs.rmSync(partPath, { force: true });
      throw err;
    }
  }

  private runUv(uvExe: string, args: string[], env: NodeJS.ProcessEnv): Promise<void> {
    return new Promise((resolve, reject) => {
      const child = spawn(uvExe, args, {
        env,
        windowsHide: true,
      });

      child.stdout.on("data", (data: Buffer) => {
        this.log(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });
      child.stderr.on("data", (data: Buffer) => {
        this.log(data.toString("utf-8").replace(/\r?\n/g, "\r\n"));
      });

      child.on("error", (err) => {
        reject(new Error(`Failed to execute '${uvExe}': ${err.message}`));
      });

      child.on("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          reject(new Error(`uv exited with code ${code} (${args.join(" ")})`));
        }
      });
    });
  }

  private pruneOldReleases(pointer: CurrentAppPointer): void {
    const keep = new Set<string>();
    if (pointer.version) keep.add(`app-v${pointer.version}`);
    if (pointer.previous) keep.add(`app-v${pointer.previous}`);

    if (!fs.existsSync(this.paths.appReleasesDir)) return;
    for (const entry of fs.readdirSync(this.paths.appReleasesDir)) {
      if (!keep.has(entry)) {
        fs.rmSync(path.join(this.paths.appReleasesDir, entry), { recursive: true, force: true });
      }
    }
  }

  private log(text: string): void {
    this.onTerminalOutput(text);
  }
}
